from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from rpfm.contracts import SCHEMA_VERSION
from rpfm.errors import SchemaError


FULCO_LABEL_SHEET = "Supplementary Table 3a"
FULCO_FEATURE_SHEET = "Supplementary Table 6a"
FULCO_JOIN_KEYS = ("chr", "start", "end", "Element name", "Gene")
FULCO_MAIN_FEATURES = (
    "contact_log1p",
    "dhs_log1p",
    "h3k27ac_log1p",
    "distance_log1p",
)
NASSER_DOMAIN_FEATURES = (
    "contact_log1p",
    "enhancer_activity_log1p",
    "promoter_activity_quantile",
    "distance_log1p",
    "contact_coverage",
)


@dataclass(frozen=True)
class FulcoPreparationConfig:
    min_nonhit_power: float = 0.80
    min_assay_completeness: float = 0.80
    source_build: str = "GRCh37"
    target_build: str = "GRCh38"
    cell_type: str = "K562"


@dataclass(frozen=True)
class FulcoPreparationResult:
    audit: pd.DataFrame
    training_pairs: pd.DataFrame
    diagnostics: dict[str, object]


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_boolean(series: pd.Series) -> pd.Series:
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
    }
    result = series.map(lambda value: mapping.get(str(value).strip().lower(), pd.NA))
    if result.isna().any():
        examples = sorted(set(series.loc[result.isna()].astype(str)))[:5]
        raise SchemaError(f"unrecognized boolean values: {examples}")
    return result.astype(bool)


def _parse_gtf_attributes(value: str) -> dict[str, str]:
    return {
        key: entry
        for key, entry in re.findall(r'(\S+)\s+"([^"]+)"', value)
    }


def gencode_gene_map(path: str | Path) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    by_symbol: dict[str, set[str]] = {}
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            attributes = _parse_gtf_attributes(fields[8])
            symbol = attributes.get("gene_name")
            gene_id = attributes.get("gene_id", "").split(".", 1)[0]
            if symbol and gene_id:
                by_symbol.setdefault(symbol, set()).add(gene_id)
    conflicts = {
        symbol: tuple(sorted(gene_ids))
        for symbol, gene_ids in by_symbol.items()
        if len(gene_ids) != 1
    }
    unique = {
        symbol: next(iter(gene_ids))
        for symbol, gene_ids in by_symbol.items()
        if len(gene_ids) == 1
    }
    return unique, conflicts


def hgnc_previous_symbol_map(
    path: str | Path,
    *,
    valid_gene_ids: set[str],
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    frame = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    required = {"symbol", "prev_symbol", "alias_symbol", "ensembl_gene_id"}
    if missing := required.difference(frame.columns):
        raise SchemaError(f"HGNC table missing columns: {sorted(missing)}")
    candidates: dict[str, set[str]] = {}
    for row in frame.itertuples(index=False):
        gene_id = str(getattr(row, "ensembl_gene_id", "")).split(".", 1)[0]
        if not gene_id or gene_id not in valid_gene_ids:
            continue
        for column in ("symbol", "prev_symbol", "alias_symbol"):
            raw = str(getattr(row, column, ""))
            for symbol in (value.strip() for value in raw.split("|")):
                if symbol:
                    candidates.setdefault(symbol, set()).add(gene_id)
    conflicts = {
        symbol: tuple(sorted(gene_ids))
        for symbol, gene_ids in candidates.items()
        if len(gene_ids) != 1
    }
    unique = {
        symbol: next(iter(gene_ids))
        for symbol, gene_ids in candidates.items()
        if len(gene_ids) == 1
    }
    return unique, conflicts


def _liftover_factory(chain_path: str | Path) -> Callable[[str, int, int], tuple[str, int, int] | None]:
    from pyliftover import LiftOver

    temporary_path: str | None = None
    source = str(chain_path)
    if source.endswith(".gz"):
        with gzip.open(source, "rb") as compressed, tempfile.NamedTemporaryFile(
            suffix=".chain", delete=False
        ) as uncompressed:
            while chunk := compressed.read(1024 * 1024):
                uncompressed.write(chunk)
            temporary_path = uncompressed.name
        source = temporary_path
    try:
        converter = LiftOver(source)
    finally:
        if temporary_path is not None:
            Path(temporary_path).unlink(missing_ok=True)

    def convert(chrom: str, start: int, end: int) -> tuple[str, int, int] | None:
        if end <= start:
            return None
        left = converter.convert_coordinate(chrom, start)
        right = converter.convert_coordinate(chrom, end - 1)
        if len(left) != 1 or len(right) != 1:
            return None
        left_chrom, left_pos, left_strand, _ = left[0]
        right_chrom, right_pos, right_strand, _ = right[0]
        if left_chrom != right_chrom or left_strand != "+" or right_strand != "+":
            return None
        lifted_start = int(left_pos)
        lifted_end = int(right_pos) + 1
        if lifted_end <= lifted_start:
            return None
        return str(left_chrom), lifted_start, lifted_end

    return convert


def _reason_codes(row: pd.Series) -> list[str]:
    codes: list[str] = []
    if not bool(row["valid_pair"]):
        codes.append("INVALID_EG_CONNECTION")
    if not bool(row["regulatory_feature_match"]):
        codes.append("MISSING_DECOMPOSED_FEATURES")
    if row["label_state"] == "significant_increase":
        codes.append("SIGNIFICANT_EXPRESSION_INCREASE")
    elif row["label_state"] == "underpowered_nonhit":
        codes.append("UNDERPOWERED_NONHIT")
    if not bool(row["liftover_pass"]):
        codes.append("LIFTOVER_FAILED_OR_AMBIGUOUS")
    if not bool(row["gene_map_pass"]):
        codes.append("GENE_ID_UNRESOLVED_OR_AMBIGUOUS")
    if not bool(row["feature_complete"]):
        codes.append("NONFINITE_MAIN_FEATURE")
    if float(row["assay_completeness"]) < float(row["min_assay_completeness"]):
        codes.append("QUERY_ASSAY_COMPLETENESS_BELOW_THRESHOLD")
    return codes


def _map_nasser_genes(
    frame: pd.DataFrame,
    symbol_map: dict[str, str],
    alias_map: dict[str, str],
) -> pd.DataFrame:
    values = frame.copy()
    symbols = values.TargetGene.astype(str)
    values["gene_id"] = symbols.map(symbol_map)
    missing = values.gene_id.isna()
    values.loc[missing, "gene_id"] = symbols.loc[missing].map(alias_map)
    return values


def _project_elements_to_nasser(
    values: pd.DataFrame, nasser: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int]]:
    required = {
        "chr", "start", "end", "name", "activity_base", "TargetGene",
        "TargetGenePromoterActivityQuantile", "hic_contact", "ABC.Score",
    }
    if missing := required.difference(nasser.columns):
        raise SchemaError(f"Nasser K562 table missing columns: {sorted(missing)}")
    peak_columns = ["chr", "start", "end", "name", "activity_base"]
    peaks = nasser.loc[:, peak_columns].drop_duplicates()
    conflicts = peaks.groupby(["chr", "start", "end", "name"]).activity_base.nunique()
    if (conflicts > 1).any():
        raise SchemaError("Nasser peak activity conflicts for identical element keys")
    peaks = peaks.drop_duplicates(["chr", "start", "end", "name"])
    by_chrom = {chrom: group.reset_index(drop=True) for chrom, group in peaks.groupby("chr")}
    projections: list[dict[str, object]] = []
    for row in values.loc[:, ["chr", "start", "end", "Element name"]].drop_duplicates().itertuples(
        index=False, name=None
    ):
        chrom, start, end, element_name = str(row[0]), int(row[1]), int(row[2]), str(row[3])
        candidates = by_chrom.get(chrom)
        selected: pd.Series | None = None
        status = "no_overlap"
        overlap_bp = 0
        jaccard = 0.0
        if candidates is not None:
            overlap = np.minimum(candidates.end.to_numpy(int), end) - np.maximum(
                candidates.start.to_numpy(int), start
            )
            hit_index = np.flatnonzero(overlap > 0)
            if len(hit_index):
                union = np.maximum(candidates.end.to_numpy(int)[hit_index], end) - np.minimum(
                    candidates.start.to_numpy(int)[hit_index], start
                )
                scores = overlap[hit_index] / union
                best = float(scores.max())
                winners = hit_index[np.isclose(scores, best, rtol=0.0, atol=1e-12)]
                if len(winners) == 1:
                    selected = candidates.iloc[int(winners[0])]
                    overlap_bp = int(overlap[int(winners[0])])
                    jaccard = best
                    status = "unique_best_overlap"
                else:
                    status = "ambiguous_best_overlap"
        projections.append(
            {
                "chr": chrom,
                "start": start,
                "end": end,
                "Element name": element_name,
                "nasser_projection_status": status,
                "nasser_element_id": selected["name"] if selected is not None else pd.NA,
                "nasser_element_chr": selected["chr"] if selected is not None else pd.NA,
                "nasser_element_start": int(selected["start"]) if selected is not None else pd.NA,
                "nasser_element_end": int(selected["end"]) if selected is not None else pd.NA,
                "nasser_element_activity": (
                    float(selected["activity_base"]) if selected is not None else math.nan
                ),
                "nasser_overlap_bp": overlap_bp,
                "nasser_overlap_jaccard": jaccard,
            }
        )
    projection = pd.DataFrame(projections)
    counts = projection.nasser_projection_status.value_counts().to_dict()
    return projection, {str(key): int(value) for key, value in counts.items()}


def prepare_fulco_workbook(
    workbook_path: str | Path,
    *,
    gencode_gtf_path: str | Path,
    chain_path: str | Path,
    hgnc_path: str | Path | None = None,
    nasser_k562_path: str | Path | None = None,
    config: FulcoPreparationConfig = FulcoPreparationConfig(),
    interval_liftover: Callable[[str, int, int], tuple[str, int, int] | None] | None = None,
) -> FulcoPreparationResult:
    labels = pd.read_excel(workbook_path, sheet_name=FULCO_LABEL_SHEET, header=1)
    features = pd.read_excel(workbook_path, sheet_name=FULCO_FEATURE_SHEET, header=1)
    required_labels = set(FULCO_JOIN_KEYS).union(
        {
            "Fraction change in gene expr",
            "Significant",
            "Power to detect 25% effects",
            "Valid E-G connection",
            "Invalidating reason",
        }
    )
    required_features = set(FULCO_JOIN_KEYS).union(
        {
            "class",
            "Cell type",
            "RNA readout method",
            "Reference",
            "Gene TSS",
            "Normalized HiC Contacts",
            "DHS (RPM)",
            "H3K27ac (RPM)",
            "Activity",
            "ABC Score",
        }
    )
    if missing := required_labels.difference(labels.columns):
        raise SchemaError(f"Fulco label sheet missing columns: {sorted(missing)}")
    if missing := required_features.difference(features.columns):
        raise SchemaError(f"Fulco feature sheet missing columns: {sorted(missing)}")
    if labels.duplicated(list(FULCO_JOIN_KEYS)).any():
        raise SchemaError("Fulco label keys are not unique")
    if features.duplicated(list(FULCO_JOIN_KEYS)).any():
        raise SchemaError("Fulco feature keys are not unique")

    feature_columns = list(FULCO_JOIN_KEYS) + sorted(required_features.difference(FULCO_JOIN_KEYS))
    values = labels.merge(
        features.loc[:, feature_columns],
        on=list(FULCO_JOIN_KEYS),
        how="left",
        validate="one_to_one",
        indicator=True,
        suffixes=("_label", "_feature"),
    )
    values["feature_match"] = values.pop("_merge").eq("both")
    values["valid_pair"] = _as_boolean(values["Valid E-G connection"])
    values["significant"] = _as_boolean(values["Significant"])
    values["effect_fraction"] = pd.to_numeric(
        values["Fraction change in gene expr"], errors="coerce"
    )
    values["nonhit_power"] = pd.to_numeric(
        values["Power to detect 25% effects"], errors="coerce"
    )
    positive = values.valid_pair & values.significant & values.effect_fraction.lt(0)
    increase = values.valid_pair & values.significant & values.effect_fraction.ge(0)
    negative = (
        values.valid_pair
        & ~values.significant
        & values.nonhit_power.ge(config.min_nonhit_power)
    )
    values["label_state"] = np.select(
        [positive, negative, increase, values.valid_pair & ~values.significant],
        ["activating_hit", "assayed_nonhit", "significant_increase", "underpowered_nonhit"],
        default="invalid_pair",
    )
    values["label"] = pd.Series(pd.NA, index=values.index, dtype="Int64")
    values.loc[positive, "label"] = 1
    values.loc[negative, "label"] = 0

    converter = interval_liftover or _liftover_factory(chain_path)
    unique_intervals = values.loc[:, ["chr", "start", "end"]].drop_duplicates()
    lifted: dict[tuple[str, int, int], tuple[str, int, int] | None] = {}
    for row in unique_intervals.itertuples(index=False):
        key = (str(row.chr), int(row.start), int(row.end))
        lifted[key] = converter(*key)
    mapped = [
        lifted[(str(chrom), int(start), int(end))]
        for chrom, start, end in values.loc[:, ["chr", "start", "end"]].itertuples(index=False)
    ]
    values["liftover_pass"] = [entry is not None for entry in mapped]
    values["chrom_grch38"] = [entry[0] if entry else pd.NA for entry in mapped]
    values["start_grch38"] = pd.Series(
        [entry[1] if entry else pd.NA for entry in mapped], dtype="Int64"
    )
    values["end_grch38"] = pd.Series(
        [entry[2] if entry else pd.NA for entry in mapped], dtype="Int64"
    )

    symbol_map, symbol_conflicts = gencode_gene_map(gencode_gtf_path)
    valid_gene_ids = set(symbol_map.values()).union(
        gene_id for gene_ids in symbol_conflicts.values() for gene_id in gene_ids
    )
    alias_map: dict[str, str] = {}
    alias_conflicts: dict[str, tuple[str, ...]] = {}
    if hgnc_path is not None:
        alias_map, alias_conflicts = hgnc_previous_symbol_map(
            hgnc_path, valid_gene_ids=valid_gene_ids
        )
    gene_symbols = values["Gene"].astype(str)
    values["gene_id"] = gene_symbols.map(symbol_map)
    alias_mask = values.gene_id.isna()
    values.loc[alias_mask, "gene_id"] = gene_symbols.loc[alias_mask].map(alias_map)
    values["gene_mapping_source"] = np.select(
        [gene_symbols.isin(symbol_map), alias_mask & gene_symbols.isin(alias_map)],
        ["gencode_current_symbol", "hgnc_previous_or_alias_symbol"],
        default="unresolved_or_ambiguous",
    )
    values["gene_map_pass"] = values.gene_id.notna()
    values["gene_symbol"] = values["Gene"].astype(str)
    values["query_id"] = [
        (
            f"{chrom}:{int(start)}-{int(end)}:{name}"
            if passed
            else f"UNMAPPED:{old_chrom}:{int(old_start)}-{int(old_end)}:{name}"
        )
        for chrom, start, end, passed, old_chrom, old_start, old_end, name in values[
            [
                "chrom_grch38",
                "start_grch38",
                "end_grch38",
                "liftover_pass",
                "chr",
                "start",
                "end",
                "Element name",
            ]
        ].itertuples(index=False, name=None)
    ]
    values["row_id"] = values.query_id + "|" + values.gene_symbol

    numeric_sources = {
        "contact_raw": "Normalized HiC Contacts",
        "dhs_raw": "DHS (RPM)",
        "h3k27ac_raw": "H3K27ac (RPM)",
        "activity_raw": "Activity",
        "table6_abc_score": "ABC Score",
        "gene_tss_grch37": "Gene TSS",
    }
    for target, source in numeric_sources.items():
        values[target] = pd.to_numeric(values[source], errors="coerce")
    midpoint = (pd.to_numeric(values.start) + pd.to_numeric(values.end)) / 2.0
    values["distance_signed_grch37"] = midpoint - values.gene_tss_grch37
    values["distance_abs_grch37"] = values.distance_signed_grch37.abs()
    for raw, transformed in (
        ("contact_raw", "contact_log1p"),
        ("dhs_raw", "dhs_log1p"),
        ("h3k27ac_raw", "h3k27ac_log1p"),
        ("distance_abs_grch37", "distance_log1p"),
    ):
        values[transformed] = np.log1p(values[raw])
    values["abc_score"] = values.table6_abc_score
    values["regulatory_feature_match"] = values.feature_match
    main_features = FULCO_MAIN_FEATURES
    projection_counts: dict[str, int] = {}
    if nasser_k562_path is not None:
        nasser = pd.read_csv(nasser_k562_path, sep="\t")
        nasser = _map_nasser_genes(nasser, symbol_map, alias_map)
        projection, projection_counts = _project_elements_to_nasser(values, nasser)
        values = values.merge(
            projection,
            on=["chr", "start", "end", "Element name"],
            how="left",
            validate="many_to_one",
        )
        pair_columns = [
            "name",
            "gene_id",
            "hic_contact",
            "ABC.Score",
        ]
        pair_evidence = nasser.loc[nasser.gene_id.notna(), pair_columns].copy()
        pair_evidence["hic_contact"] = pd.to_numeric(pair_evidence.hic_contact, errors="coerce")
        pair_evidence["ABC.Score"] = pd.to_numeric(pair_evidence["ABC.Score"], errors="coerce")
        # Nasser can contain multiple promoter/TSS rows for one element-gene pair.
        # Sum non-negative path evidence rather than selecting an arbitrary TSS.
        pair_evidence = pair_evidence.groupby(["name", "gene_id"], as_index=False).agg(
            hic_contact=("hic_contact", lambda series: series.sum(min_count=1)),
            **{
                "ABC.Score": ("ABC.Score", lambda series: series.sum(min_count=1)),
                "nasser_tss_count": ("ABC.Score", "size"),
            },
        )
        pair_evidence = pair_evidence.rename(
            columns={
                "name": "nasser_element_id",
                "hic_contact": "nasser_contact_raw",
                "ABC.Score": "nasser_abc_score",
            }
        )
        values = values.merge(
            pair_evidence,
            on=["nasser_element_id", "gene_id"],
            how="left",
            validate="many_to_one",
        )
        promoter = nasser.loc[
            nasser.gene_id.notna(), ["gene_id", "TargetGenePromoterActivityQuantile"]
        ].copy()
        promoter["TargetGenePromoterActivityQuantile"] = pd.to_numeric(
            promoter.TargetGenePromoterActivityQuantile, errors="coerce"
        )
        promoter_map = (
            promoter.dropna().groupby("gene_id").TargetGenePromoterActivityQuantile.max()
        )
        values["promoter_activity_quantile"] = values.gene_id.map(promoter_map)
        contact = pd.to_numeric(values.nasser_contact_raw, errors="coerce")
        values["contact_coverage"] = np.isfinite(contact).astype(float)
        values["contact_log1p"] = np.log1p(contact.fillna(0.0).clip(lower=0.0))
        activity = pd.to_numeric(values.nasser_element_activity, errors="coerce")
        values["enhancer_activity_log1p"] = np.log1p(activity.clip(lower=0.0))
        values["abc_score"] = pd.to_numeric(values.nasser_abc_score, errors="coerce").fillna(0.0)
        values["regulatory_feature_match"] = values.nasser_projection_status.eq(
            "unique_best_overlap"
        ) & values.promoter_activity_quantile.notna()
        main_features = NASSER_DOMAIN_FEATURES
    feature_matrix = values.loc[:, list(main_features)].apply(pd.to_numeric, errors="coerce")
    values["feature_complete"] = np.isfinite(feature_matrix.to_numpy(float)).all(axis=1)
    values["coverage"] = np.isfinite(feature_matrix.to_numpy(float)).mean(axis=1)
    values["missingness"] = 1.0 - values.coverage
    values["assay_quality"] = values.nonhit_power.clip(lower=0.0, upper=1.0).fillna(0.0)
    values["batch"] = "Fulco2019_FlowFISH_batch_metadata_unavailable"
    values["chrom"] = values.chrom_grch38.astype("string").str.removeprefix("chr")
    values["element_id"] = values.query_id
    values["context_id"] = config.cell_type

    domain = (
        values.valid_pair
        & values.regulatory_feature_match
        & values.liftover_pass
        & values.gene_map_pass
        & values.feature_complete
    )
    conclusive = domain & values.label.notna()
    denominator = domain.groupby(values.query_id).transform("sum").astype(float)
    numerator = conclusive.groupby(values.query_id).transform("sum").astype(float)
    values["assay_completeness"] = np.divide(
        numerator,
        denominator,
        out=np.zeros(len(values), dtype=float),
        where=denominator.to_numpy() > 0,
    )
    values["min_assay_completeness"] = config.min_assay_completeness
    values["training_eligible"] = (
        conclusive & values.assay_completeness.ge(config.min_assay_completeness)
    )
    values["exclusion_reason_codes"] = values.apply(_reason_codes, axis=1)

    if values.row_id.duplicated().any():
        duplicates = values.loc[values.row_id.duplicated(keep=False), "row_id"].head().tolist()
        raise SchemaError(f"Fulco training row IDs are not unique: {duplicates}")
    training_columns = [
        "row_id",
        "query_id",
        "chrom",
        "batch",
        "element_id",
        "gene_id",
        "gene_symbol",
        "context_id",
        "label",
        "label_state",
        "assay_completeness",
        "coverage",
        "missingness",
        "assay_quality",
        *main_features,
        "contact_raw",
        "dhs_raw",
        "h3k27ac_raw",
        "activity_raw",
        "abc_score",
        "table6_abc_score",
        "distance_signed_grch37",
        "distance_abs_grch37",
        "chrom_grch38",
        "start_grch38",
        "end_grch38",
    ]
    if nasser_k562_path is not None:
        training_columns.extend(
            [
                "nasser_element_id",
                "nasser_element_chr",
                "nasser_element_start",
                "nasser_element_end",
                "nasser_overlap_bp",
                "nasser_overlap_jaccard",
                "nasser_contact_raw",
                "nasser_tss_count",
                "nasser_element_activity",
            ]
        )
    training = values.loc[values.training_eligible, training_columns].copy()
    training["label"] = training.label.astype(int)
    training = training.sort_values(["chrom", "query_id", "gene_id"], kind="stable").reset_index(
        drop=True
    )
    audit = values.sort_values(["chr", "start", "end", "Gene"], kind="stable").reset_index(
        drop=True
    )
    query_labels = training.groupby("query_id", sort=False).label.max()
    diagnostics: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "source": "Fulco2019_CRISPRi_FlowFISH",
        "label_sheet": FULCO_LABEL_SHEET,
        "feature_sheet": FULCO_FEATURE_SHEET,
        "source_build": config.source_build,
        "target_build": config.target_build,
        "feature_domain": (
            "Nasser2021_K562_Roadmap" if nasser_k562_path is not None else "Fulco2019_Table6a"
        ),
        "main_features": list(main_features),
        "abc_score_role": "nested_baseline_only",
        "label_rule": {
            "positive": "valid pair; significant; fraction change < 0",
            "negative": (
                "valid pair; non-significant; power to detect 25% effect >= "
                f"{config.min_nonhit_power:.2f}"
            ),
            "significant_increase": "excluded",
        },
        "input_pair_count": int(len(values)),
        "feature_matched_pair_count": int(values.feature_match.sum()),
        "regulatory_feature_matched_pair_count": int(values.regulatory_feature_match.sum()),
        "nasser_projection_status_counts": projection_counts,
        "liftover_pass_pair_count": int(values.liftover_pass.sum()),
        "gene_map_pass_pair_count": int(values.gene_map_pass.sum()),
        "hgnc_alias_resolved_pair_count": int(
            values.gene_mapping_source.eq("hgnc_previous_or_alias_symbol").sum()
        ),
        "training_pair_count": int(len(training)),
        "positive_pair_count": int(training.label.sum()),
        "negative_pair_count": int((training.label == 0).sum()),
        "training_query_count": int(training.query_id.nunique()),
        "assignable_query_count": int(query_labels.sum()),
        "unassignable_query_count": int((query_labels == 0).sum()),
        "chromosome_count": int(training.chrom.nunique()),
        "batch_metadata_status": "unavailable_single_declared_batch",
        "gencode_symbol_conflict_count": int(len(symbol_conflicts)),
        "hgnc_symbol_conflict_count": int(len(alias_conflicts)),
        "min_assay_completeness": config.min_assay_completeness,
        "min_nonhit_power": config.min_nonhit_power,
    }
    return FulcoPreparationResult(audit=audit, training_pairs=training, diagnostics=diagnostics)


def write_fulco_preparation(
    result: FulcoPreparationResult,
    output_dir: str | Path,
    *,
    workbook_path: str | Path,
    gencode_gtf_path: str | Path,
    chain_path: str | Path,
    hgnc_path: str | Path | None,
    nasser_k562_path: str | Path | None,
    config: FulcoPreparationConfig,
) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    result.audit.to_parquet(root / "fulco_pair_audit.parquet", index=False)
    result.training_pairs.to_parquet(root / "fulco_training_pairs.parquet", index=False)
    (root / "preparation_diagnostics.json").write_text(
        json.dumps(result.diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "config": asdict(config),
        "inputs": {
            "workbook": {"path": str(workbook_path), "sha256": _sha256(workbook_path)},
            "gencode_gtf": {"path": str(gencode_gtf_path), "sha256": _sha256(gencode_gtf_path)},
            "chain": {"path": str(chain_path), "sha256": _sha256(chain_path)},
        },
    }
    if hgnc_path is not None:
        provenance["inputs"]["hgnc"] = {
            "path": str(hgnc_path),
            "sha256": _sha256(hgnc_path),
        }
    if nasser_k562_path is not None:
        provenance["inputs"]["nasser_k562"] = {
            "path": str(nasser_k562_path),
            "sha256": _sha256(nasser_k562_path),
        }
    (root / "preparation_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
