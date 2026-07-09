from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd

from rpfm.errors import RPFMError, SchemaError


NASSER_COLUMNS = (
    "chr",
    "start",
    "end",
    "name",
    "class",
    "activity_base",
    "TargetGene",
    "TargetGenePromoterActivityQuantile",
    "distance",
    "isSelfPromoter",
    "hic_contact_pl_scaled_adj",
    "ABC.Score",
    "CellType",
)


def canonical_symbol_map(
    promoters: pd.DataFrame,
) -> tuple[pd.DataFrame, set[str]]:
    required = {"gene_id", "hgnc_symbol", "promoter_id", "chrom", "tss", "strand"}
    missing = required.difference(promoters.columns)
    if missing:
        raise SchemaError(f"promoter table missing columns: {', '.join(sorted(missing))}")
    values = promoters.dropna(subset=["hgnc_symbol"]).copy()
    values["gene_id"] = values.gene_id.astype(str).str.split(".").str[0]
    counts = values.groupby("hgnc_symbol").gene_id.nunique()
    ambiguous = set(counts[counts != 1].index.astype(str))
    unique = values.loc[~values.hgnc_symbol.astype(str).isin(ambiguous)].copy()
    unique = unique.drop_duplicates("hgnc_symbol", keep="first")
    return unique[
        ["hgnc_symbol", "gene_id", "promoter_id", "chrom", "tss", "strand"]
    ], ambiguous


def expand_variant_overlaps(
    observations: pd.DataFrame,
    variants: pd.DataFrame,
) -> pd.DataFrame:
    required_observations = {"chr", "start", "end"}
    required_variants = {"variant_id_grch38", "b37_chrom", "b37_pos"}
    if missing := required_observations.difference(observations.columns):
        raise SchemaError(f"Nasser observations missing columns: {sorted(missing)}")
    if missing := required_variants.difference(variants.columns):
        raise SchemaError(f"variant mapping missing columns: {sorted(missing)}")
    expanded: list[pd.DataFrame] = []
    normalized_chrom = observations["chr"].astype(str).str.removeprefix("chr")
    for chrom, variant_group in variants.groupby("b37_chrom", sort=False):
        subset = observations.loc[normalized_chrom == str(chrom)].copy()
        if subset.empty:
            continue
        ordered = variant_group.assign(pos0=variant_group.b37_pos.astype(int) - 1).sort_values(
            ["pos0", "variant_id_grch38"]
        )
        positions = ordered.pos0.to_numpy()
        starts = pd.to_numeric(subset.start, errors="raise").astype(int).to_numpy()
        ends = pd.to_numeric(subset.end, errors="raise").astype(int).to_numpy()
        left = np.searchsorted(positions, starts, side="left")
        right = np.searchsorted(positions, ends, side="left")
        for offset in np.flatnonzero(right > left):
            observation = subset.iloc[[offset]].copy()
            matches = ordered.iloc[left[offset] : right[offset]]
            repeated = observation.loc[observation.index.repeat(len(matches))].reset_index(drop=True)
            repeated["variant_id_grch38"] = matches.variant_id_grch38.to_numpy()
            repeated["variant_b37_pos"] = matches.b37_pos.to_numpy()
            expanded.append(repeated)
    if not expanded:
        return pd.DataFrame(columns=[*observations.columns, "variant_id_grch38", "variant_b37_pos"])
    return pd.concat(expanded, ignore_index=True)


def liftover_intervals(
    intervals: pd.DataFrame,
    *,
    chain_path: str | Path,
    liftover_binary: str = "liftOver",
) -> tuple[pd.DataFrame, dict[str, int]]:
    required = {"source_element_key", "chr", "start", "end"}
    if missing := required.difference(intervals.columns):
        raise SchemaError(f"element interval table missing columns: {sorted(missing)}")
    unique = intervals.loc[:, list(required)].drop_duplicates("source_element_key")
    with tempfile.TemporaryDirectory(prefix="rpfm-nasser-liftover-") as directory:
        root = Path(directory)
        source = root / "source.bed"
        mapped = root / "mapped.bed"
        unmapped = root / "unmapped.bed"
        with source.open("w", encoding="utf-8") as handle:
            for row in unique.itertuples(index=False):
                chrom = str(row.chr)
                chrom = chrom if chrom.startswith("chr") else f"chr{chrom}"
                handle.write(
                    f"{chrom}\t{int(row.start)}\t{int(row.end)}\t"
                    f"{row.source_element_key}\t0\t+\n"
                )
        completed = subprocess.run(
            [
                liftover_binary,
                "-minMatch=1.0",
                "-multiple",
                str(source),
                str(chain_path),
                str(mapped),
                str(unmapped),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RPFMError(f"liftOver failed: {completed.stderr.strip()}")
        raw: defaultdict[str, list[tuple[str, int, int, str]]] = defaultdict(list)
        if mapped.exists():
            for line in mapped.read_text(encoding="utf-8").splitlines():
                chrom, start, end, key, _score, strand = line.split("\t")[:6]
                raw[key].append((chrom.removeprefix("chr"), int(start), int(end), strand))
    rows: list[dict[str, object]] = []
    multiple = 0
    non_primary = 0
    cross_chromosome = 0
    primary = {str(value) for value in range(1, 23)} | {"X", "Y"}
    source_chrom = dict(zip(unique.source_element_key, unique.chr.astype(str).str.removeprefix("chr")))
    for key, mappings in raw.items():
        if len(mappings) != 1:
            multiple += 1
            continue
        chrom, start, end, strand = mappings[0]
        if chrom not in primary:
            non_primary += 1
            continue
        if chrom != source_chrom[key]:
            cross_chromosome += 1
            continue
        rows.append(
            {
                "source_element_key": key,
                "element_chrom_grch38": chrom,
                "element_start_grch38": start,
                "element_end_grch38": end,
                "element_liftover_strand": strand,
            }
        )
    return pd.DataFrame(rows), {
        "attempted": len(unique),
        "mapped_unique": len(rows),
        "unmapped": len(unique) - len(raw),
        "multiple": multiple,
        "non_primary": non_primary,
        "cross_chromosome": cross_chromosome,
    }


def to_path_evidence(
    matches: pd.DataFrame,
    lifted: pd.DataFrame,
    gene_map: pd.DataFrame,
    *,
    source_checksum: str,
    evidence_source: str = "contact",
    source_version: str = "Nasser2021_ABC_v0.2.1_Predictions_AvgHiC",
) -> pd.DataFrame:
    if evidence_source not in {"contact", "abc"}:
        raise SchemaError("Nasser evidence_source must be 'contact' or 'abc'")
    values = matches.merge(lifted, on="source_element_key", how="inner", validate="many_to_one")
    values = values.merge(
        gene_map,
        left_on="TargetGene",
        right_on="hgnc_symbol",
        how="inner",
        validate="many_to_one",
    )
    midpoint = (
        values.element_start_grch38.astype(int) + values.element_end_grch38.astype(int)
    ) // 2
    genomic = midpoint - values.tss.astype(int)
    strand_signed = np.where(values.strand.astype(str) == "+", genomic, -genomic)
    is_promoter = values.isSelfPromoter.astype(str).str.lower().eq("true")
    return pd.DataFrame(
        {
            "variant_id_grch38": values.variant_id_grch38.astype(str),
            "element_id": (
                "NASSER2021:"
                + values.element_chrom_grch38.astype(str)
                + ":"
                + values.element_start_grch38.astype(str)
                + "-"
                + values.element_end_grch38.astype(str)
            ),
            "element_type": np.where(is_promoter, "promoter", "enhancer"),
            "gene_id": values.gene_id.astype(str),
            "hgnc_symbol": values.hgnc_symbol.astype(str),
            "context_id": values.CellType.astype(str),
            "evidence_source": evidence_source,
            "contact_raw": pd.to_numeric(values.hic_contact_pl_scaled_adj, errors="coerce"),
            "enhancer_activity_raw": pd.to_numeric(values.activity_base, errors="coerce"),
            "promoter_activity_raw": pd.to_numeric(
                values.TargetGenePromoterActivityQuantile, errors="coerce"
            ),
            "abc_score_baseline": pd.to_numeric(values["ABC.Score"], errors="coerce"),
            "distance_genomic_signed_bp": genomic,
            "distance_strand_signed_bp": strand_signed,
            "distance_abs_bp": np.abs(genomic),
            "promoter_degree_raw": pd.to_numeric(values.promoter_degree_raw, errors="raise"),
            "coverage_binary": True,
            "coverage_score": 1.0,
            "assay_quality": 1.0,
            "mapping_confidence": 1.0,
            "source_build": "GRCh38",
            "source_version": source_version,
            "source_checksum": source_checksum,
        }
    )
