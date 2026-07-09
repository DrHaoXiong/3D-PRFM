from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd


GWAS_REQUEST_COLUMNS = (
    "accession",
    "source_variant_id",
    "chrom",
    "pos",
    "grch37_ref",
    "grch37_alt",
    "grch38_chrom",
    "grch38_pos",
    "grch38_ref",
    "grch38_alt",
    "effect_allele_grch38",
    "other_allele_grch38",
    "effect_allele_frequency",
    "effect_is_alt",
    "z",
    "p_value",
    "is_palindromic",
    "normalized_variant_id",
    "primary_analysis_pass",
    "harmonization_pass",
)


def read_ldetect_blocks(path: str | Path) -> pd.DataFrame:
    """Read the frozen LDetect BED and expose 1-based inclusive coordinates."""

    source = Path(path)
    raw = pd.read_csv(source, sep=r"\s+", dtype={"chr": "string"})
    raw.columns = [str(column).strip() for column in raw.columns]
    if list(raw.columns) != ["chr", "start", "stop"]:
        raise ValueError(f"unexpected LDetect columns: {list(raw.columns)}")
    raw["chrom"] = raw["chr"].str.replace(r"^chr", "", regex=True)
    raw["start_b37"] = pd.to_numeric(raw["start"], errors="raise").astype("int64") + 1
    raw["end_b37"] = pd.to_numeric(raw["stop"], errors="raise").astype("int64")
    raw = raw[raw["chrom"].isin([str(value) for value in range(1, 23)])].copy()
    raw = raw.sort_values(["chrom", "start_b37", "end_b37"], key=_chromosome_sort_key)
    for chrom, group in raw.groupby("chrom", sort=False):
        starts = group["start_b37"].to_numpy()
        ends = group["end_b37"].to_numpy()
        if np.any(starts <= 0) or np.any(ends < starts):
            raise ValueError(f"invalid LDetect interval on chromosome {chrom}")
        if np.any(starts[1:] <= ends[:-1]):
            raise ValueError(f"overlapping LDetect intervals on chromosome {chrom}")
    raw["block_id"] = raw.apply(
        lambda row: f"EUR_LDetect_b37_chr{row.chrom}:{row.start_b37}-{row.end_b37}",
        axis=1,
    )
    return raw[["block_id", "chrom", "start_b37", "end_b37"]].reset_index(drop=True)


def _chromosome_sort_key(values: pd.Series) -> pd.Series:
    if values.name == "chrom":
        return values.astype(int)
    return values


def assign_ldetect_blocks(frame: pd.DataFrame, blocks: pd.DataFrame) -> pd.Series:
    assigned = pd.Series(pd.NA, index=frame.index, dtype="string")
    for chrom, variants in frame.groupby("chrom", sort=False):
        chrom_blocks = blocks[blocks["chrom"] == str(chrom)]
        if chrom_blocks.empty:
            continue
        starts = chrom_blocks["start_b37"].to_numpy(dtype=np.int64)
        ends = chrom_blocks["end_b37"].to_numpy(dtype=np.int64)
        identifiers = chrom_blocks["block_id"].to_numpy(dtype=object)
        positions = variants["pos"].to_numpy(dtype=np.int64)
        indices = np.searchsorted(starts, positions, side="right") - 1
        valid = indices >= 0
        clipped = np.maximum(indices, 0)
        valid &= positions <= ends[clipped]
        values = np.full(len(variants), None, dtype=object)
        values[valid] = identifiers[indices[valid]]
        assigned.loc[variants.index] = pd.array(values, dtype="string")
    return assigned


def build_signal_block_candidates(
    gwas: pd.DataFrame,
    blocks: pd.DataFrame,
    *,
    accession: str,
    max_variants: int = 5_000,
    genome_wide_p: float = 5e-8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one GWAS into independent blocks without variant truncation.

    Only blocks containing at least one genome-wide significant variant enter
    the candidate table. A block over the dense limit is explicitly excluded;
    variants are never selected by association strength to meet the limit.
    """

    if max_variants <= 0:
        raise ValueError("max_variants must be positive")
    missing = set(GWAS_REQUEST_COLUMNS).difference(gwas.columns)
    if missing:
        raise ValueError(f"GWAS table missing columns: {', '.join(sorted(missing))}")
    filtered = gwas[
        gwas["harmonization_pass"].astype(bool)
        & gwas["primary_analysis_pass"].astype(bool)
        & gwas["chrom"].astype("string").isin([str(value) for value in range(1, 23)])
    ].copy()
    filtered["chrom"] = filtered["chrom"].astype("string")
    filtered["ldetect_block_id"] = assign_ldetect_blocks(filtered, blocks)
    filtered = filtered[filtered["ldetect_block_id"].notna()].copy()
    if filtered["normalized_variant_id"].duplicated().any():
        raise ValueError(f"duplicate normalized variants in {accession}")

    block_lookup = blocks.set_index("block_id")
    candidate_rows: list[dict[str, object]] = []
    request_frames: list[pd.DataFrame] = []
    for block_id, group in filtered.groupby("ldetect_block_id", sort=True):
        anchors = group[pd.to_numeric(group["p_value"], errors="coerce") <= genome_wide_p]
        if anchors.empty:
            continue
        source = block_lookup.loc[str(block_id)]
        count = len(group)
        status = "eligible" if count <= max_variants else "excluded_dense_limit"
        split_locus_id = f"{accession}:{block_id}"
        candidate_rows.append(
            {
                "accession": accession,
                "split_locus_id": split_locus_id,
                "ldetect_block_id": str(block_id),
                "chrom": str(source["chrom"]),
                "start_b37": int(source["start_b37"]),
                "end_b37": int(source["end_b37"]),
                "start_b38_observed": int(group["grch38_pos"].min()),
                "end_b38_observed": int(group["grch38_pos"].max()),
                "variant_count": count,
                "anchor_count": len(anchors),
                "minimum_p": float(pd.to_numeric(anchors["p_value"]).min()),
                "status": status,
                "exclusion_reason": None if status == "eligible" else "block_exceeds_5000",
            }
        )
        if status != "eligible":
            continue
        request = group.loc[:, GWAS_REQUEST_COLUMNS].copy()
        request["split_locus_id"] = split_locus_id
        request["ldetect_block_id"] = str(block_id)
        request = request.sort_values(
            ["pos", "grch37_ref", "grch37_alt", "normalized_variant_id"]
        )
        request["request_order"] = np.arange(len(request), dtype=np.int64)
        request_frames.append(request)

    candidates = pd.DataFrame(candidate_rows)
    requests = pd.concat(request_frames, ignore_index=True) if request_frames else pd.DataFrame()
    return candidates, requests


def select_representative_loci(
    candidates: pd.DataFrame,
    *,
    quotas: Mapping[str, int],
) -> pd.DataFrame:
    """Deterministically sample variant-count quantiles within each GWAS."""

    required = {
        "accession",
        "split_locus_id",
        "ldetect_block_id",
        "chrom",
        "variant_count",
        "status",
    }
    missing = required.difference(candidates.columns)
    if missing:
        raise ValueError(f"candidate table missing columns: {', '.join(sorted(missing))}")
    if any(value <= 0 for value in quotas.values()):
        raise ValueError("all representative quotas must be positive")
    eligible = candidates[candidates["status"] == "eligible"].copy()
    selected_rows: list[pd.Series] = []
    used_blocks: set[str] = set()
    for accession, quota in quotas.items():
        pool = eligible[eligible["accession"] == accession].sort_values(
            ["variant_count", "chrom", "split_locus_id"], key=_chromosome_sort_key
        )
        if len(pool) < quota:
            raise ValueError(f"{accession} has {len(pool)} eligible loci; quota is {quota}")
        pool = pool.reset_index(drop=True)
        ranks = (np.arange(len(pool), dtype=float) + 0.5) / len(pool)
        chosen: set[int] = set()
        used_chromosomes: set[str] = set()
        for target in (np.arange(quota, dtype=float) + 0.5) / quota:
            scored: list[tuple[float, str, int]] = []
            for index, row in pool.iterrows():
                if index in chosen:
                    continue
                reuse_block = 0.20 if str(row["ldetect_block_id"]) in used_blocks else 0.0
                reuse_chrom = 0.03 if str(row["chrom"]) in used_chromosomes else 0.0
                score = abs(ranks[index] - target) + reuse_block + reuse_chrom
                scored.append((score, str(row["split_locus_id"]), int(index)))
            _, _, winner = min(scored)
            row = pool.iloc[winner].copy()
            selected_rows.append(row)
            chosen.add(winner)
            used_blocks.add(str(row["ldetect_block_id"]))
            used_chromosomes.add(str(row["chrom"]))
    selected = pd.DataFrame(selected_rows).reset_index(drop=True)
    selected.insert(0, "pilot_order", np.arange(len(selected), dtype=np.int64))
    return selected
