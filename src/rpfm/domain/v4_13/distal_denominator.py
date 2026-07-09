from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.13.0"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/"
    "v4_13_distal_perturbation_denominator_20260630"
)
DEFAULT_V47_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/"
    "v4_7_denominator_freeze_tapseq_rescue_20260630"
)
DEFAULT_V47_RAW_DIR = Path(
    "/mnt/d/3D_RPFM/storage/raw/perturbation_denominator/v4_7_20260630"
)
DEFAULT_FULCO_XLSX = Path(
    "/mnt/d/3D_RPFM/storage/raw/training/fulco2019/supplement/"
    "NIHMS1541544-supplement-2.xlsx"
)


REGISTRY_COLUMNS = [
    "dataset_id",
    "source_file",
    "assay_context",
    "leakage_role",
    "evidence_level",
    "coordinate_build",
    "query_id",
    "pair_id",
    "element_id",
    "chrom",
    "start",
    "end",
    "gene_id",
    "gene_id_type",
    "gene_symbol",
    "label_status",
    "effect_size",
    "p_value",
    "q_value",
    "valid_connection",
    "distance_to_tss",
    "distance_bin",
    "distal_ge_10kb",
    "distal_ge_50kb",
    "distal_ge_100kb",
    "promoter_proximal",
    "assayed_nonhit_eligible",
    "reason_codes",
]


def _path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    text = str(value)
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if os.name != "nt" and match:
        rest = match.group(2).replace("\\", "/")
        return Path(f"/mnt/{match.group(1).lower()}/{rest}")
    return Path(text)


@dataclass(frozen=True)
class V413DistalDenominatorConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v47_output_dir: Path = DEFAULT_V47_OUTPUT_DIR
    v47_raw_dir: Path = DEFAULT_V47_RAW_DIR
    fulco_xlsx: Path = DEFAULT_FULCO_XLSX
    random_seed: int = 20260630
    min_distal_positive_pairs: int = 50
    min_distal_assayed_nonhit_pairs: int = 200
    min_distal_query_count: int = 50
    primary_distal_threshold_bp: int = 50_000


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        if not np.isfinite(value):
            return None
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            return str(value)
    return value


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _bool_series(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(str).str.strip().str.lower().isin(
        {"true", "t", "1", "yes", "y"}
    )


def _clean_gene_id(series: pd.Series) -> pd.Series:
    value = series.fillna("").astype(str).str.strip()
    value = value.str.replace(r"\.\d+$", "", regex=True)
    return value


def _interval_id(chrom: pd.Series, start: pd.Series, end: pd.Series) -> pd.Series:
    return (
        chrom.fillna("").astype(str)
        + ":"
        + pd.to_numeric(start, errors="coerce").fillna(-1).astype(int).astype(str)
        + "-"
        + pd.to_numeric(end, errors="coerce").fillna(-1).astype(int).astype(str)
    )


def _distance_bin_series(distance: pd.Series) -> pd.Series:
    value = pd.to_numeric(distance, errors="coerce").abs()
    bins = pd.Series("distance_missing", index=value.index, dtype="object")
    bins.loc[value.le(2_000)] = "promoter_proximal_le_2kb"
    bins.loc[value.gt(2_000) & value.lt(10_000)] = "local_2kb_to_10kb"
    bins.loc[value.ge(10_000) & value.lt(50_000)] = "distal_10kb_to_50kb"
    bins.loc[value.ge(50_000) & value.lt(100_000)] = "distal_50kb_to_100kb"
    bins.loc[value.ge(100_000)] = "distal_ge_100kb"
    bins.loc[value.isna()] = "distance_missing"
    return bins


def _standardize_registry(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in REGISTRY_COLUMNS:
        if column not in out.columns:
            out[column] = np.nan
    for column in ["start", "end"]:
        out[column] = pd.to_numeric(out[column], errors="coerce").astype("Int64")
    for column in ["effect_size", "p_value", "q_value", "distance_to_tss"]:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    for column in [
        "valid_connection",
        "distal_ge_10kb",
        "distal_ge_50kb",
        "distal_ge_100kb",
        "promoter_proximal",
        "assayed_nonhit_eligible",
    ]:
        out[column] = out[column].fillna(False).astype(bool)
    text_columns = [column for column in REGISTRY_COLUMNS if column not in out.select_dtypes("number").columns]
    for column in text_columns:
        if column in {
            "valid_connection",
            "distal_ge_10kb",
            "distal_ge_50kb",
            "distal_ge_100kb",
            "promoter_proximal",
            "assayed_nonhit_eligible",
        }:
            continue
        out[column] = out[column].fillna("").astype(str)
    return out[REGISTRY_COLUMNS].copy()


def _attach_distance_flags(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    distance = pd.to_numeric(out["distance_to_tss"], errors="coerce").abs()
    out["distance_to_tss"] = distance
    out["distance_bin"] = _distance_bin_series(distance)
    out["promoter_proximal"] = distance.le(2_000).fillna(False)
    out["distal_ge_10kb"] = distance.ge(10_000).fillna(False)
    out["distal_ge_50kb"] = distance.ge(50_000).fillna(False)
    out["distal_ge_100kb"] = distance.ge(100_000).fillna(False)
    out["assayed_nonhit_eligible"] = out["label_status"].eq("assayed_nonhit")
    return out


def parse_engreitz_file(path: Path, *, dataset_id: str, leakage_role: str) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", low_memory=False)
    required = {
        "chrom",
        "chromStart",
        "chromEnd",
        "measuredGeneSymbol",
        "measuredGeneEnsemblId",
        "Significant",
        "ValidConnection",
        "Regulated",
        "distanceToTSS",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Engreitz file missing columns: {sorted(missing)}")
    valid = _bool_series(frame["ValidConnection"])
    significant = _bool_series(frame["Significant"]) | _bool_series(frame["Regulated"])
    chrom_valid = frame["chrom"].fillna("").astype(str).str.startswith("chr")
    gene_id = _clean_gene_id(frame["measuredGeneEnsemblId"])
    has_gene = gene_id.ne("")
    status = pd.Series("unusable", index=frame.index, dtype="object")
    status.loc[valid & chrom_valid & has_gene & significant] = "positive"
    status.loc[valid & chrom_valid & has_gene & ~significant] = "assayed_nonhit"
    out = pd.DataFrame(
        {
            "dataset_id": dataset_id,
            "source_file": str(path),
            "assay_context": frame.get("CellType", "unknown").fillna("unknown").astype(str),
            "leakage_role": leakage_role,
            "evidence_level": "element_gene",
            "coordinate_build": "GRCh38",
            "query_id": _interval_id(frame["chrom"], frame["chromStart"], frame["chromEnd"]),
            "element_id": frame.get("name", _interval_id(frame["chrom"], frame["chromStart"], frame["chromEnd"])).astype(str),
            "chrom": frame["chrom"].astype(str),
            "start": pd.to_numeric(frame["chromStart"], errors="coerce"),
            "end": pd.to_numeric(frame["chromEnd"], errors="coerce"),
            "gene_id": gene_id,
            "gene_id_type": "ensembl_versionless",
            "gene_symbol": frame["measuredGeneSymbol"].fillna("").astype(str),
            "label_status": status,
            "effect_size": pd.to_numeric(frame.get("EffectSize"), errors="coerce"),
            "p_value": np.nan,
            "q_value": pd.to_numeric(frame.get("pValueAdjusted"), errors="coerce"),
            "valid_connection": valid & chrom_valid & has_gene,
            "distance_to_tss": pd.to_numeric(frame["distanceToTSS"], errors="coerce").abs(),
        }
    )
    out["pair_id"] = out["query_id"] + "|" + out["gene_id"].astype(str)
    reasons = np.where(
        out["label_status"].eq("positive"),
        "engreitz_significant_or_regulated",
        np.where(
            out["label_status"].eq("assayed_nonhit"),
            "engreitz_valid_connection_not_significant",
            "engreitz_unusable_invalid_connection_or_missing_gene",
        ),
    )
    out["reason_codes"] = reasons
    return _standardize_registry(_attach_distance_flags(out))


def _gasperini_columns(path: Path) -> tuple[dict[str, str], str]:
    columns = pd.read_csv(path, sep="\t", nrows=0).columns
    if "target_site.chr" in columns:
        return (
            {
                "chrom": "target_site.chr",
                "start": "target_site.start",
                "end": "target_site.stop",
                "target_chrom": "target_gene.chr",
                "target_tss": "target_gene.start",
                "strand": "strand",
            },
            "gasperini_2019_at_scale",
        )
    return (
        {
            "chrom": "gRNAgroup.chr",
            "start": "gRNAgroup.start",
            "end": "gRNAgroup.stop",
            "target_chrom": "chr.targetgene",
            "target_tss": "start.targetgene",
            "strand": "strand.targetgene",
        },
        "gasperini_2019_pilot",
    )


def parse_gasperini_file(path: Path, *, leakage_role: str) -> pd.DataFrame:
    columns, dataset_id = _gasperini_columns(path)
    frame = pd.read_csv(path, sep="\t", low_memory=False)
    required = {
        columns["chrom"],
        columns["start"],
        columns["end"],
        columns["target_chrom"],
        columns["target_tss"],
        "ENSG",
        "gene_short_name",
        "pvalue.raw",
        "pvalue.empirical.adjusted",
        "outlier_gene",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Gasperini file missing columns: {sorted(missing)}")
    chrom = frame[columns["chrom"]].fillna("").astype(str)
    target_chrom = frame[columns["target_chrom"]].fillna("").astype(str)
    start = pd.to_numeric(frame[columns["start"]], errors="coerce")
    end = pd.to_numeric(frame[columns["end"]], errors="coerce")
    target_tss = pd.to_numeric(frame[columns["target_tss"]], errors="coerce")
    gene_id = _clean_gene_id(frame["ENSG"])
    q_value = pd.to_numeric(frame["pvalue.empirical.adjusted"], errors="coerce")
    outlier = _bool_series(frame["outlier_gene"])
    valid = (
        chrom.str.startswith("chr")
        & target_chrom.str.startswith("chr")
        & chrom.eq(target_chrom)
        & start.notna()
        & end.notna()
        & target_tss.notna()
        & gene_id.ne("")
        & ~outlier
    )
    positive = valid & q_value.le(0.05).fillna(False)
    assayed_nonhit = valid & q_value.notna() & q_value.gt(0.05)
    ambiguous = valid & q_value.isna()
    status = pd.Series("unusable", index=frame.index, dtype="object")
    status.loc[ambiguous] = "ambiguous"
    status.loc[assayed_nonhit] = "assayed_nonhit"
    status.loc[positive] = "positive"
    distance = (start - target_tss).abs()
    out = pd.DataFrame(
        {
            "dataset_id": dataset_id,
            "source_file": str(path),
            "assay_context": "K562",
            "leakage_role": leakage_role,
            "evidence_level": "element_gene",
            "coordinate_build": "reported_native_GSE120861_not_reharmonized_in_V4_13",
            "query_id": _interval_id(chrom, start, end),
            "element_id": frame.get("gRNA_group", _interval_id(chrom, start, end)).fillna("").astype(str),
            "chrom": chrom,
            "start": start,
            "end": end,
            "gene_id": gene_id,
            "gene_id_type": "ensembl_versionless",
            "gene_symbol": frame["gene_short_name"].fillna("").astype(str),
            "label_status": status,
            "effect_size": pd.to_numeric(frame.get("beta"), errors="coerce"),
            "p_value": pd.to_numeric(frame.get("pvalue.raw"), errors="coerce"),
            "q_value": q_value,
            "valid_connection": valid,
            "distance_to_tss": distance,
        }
    )
    out["pair_id"] = out["query_id"] + "|" + out["gene_id"].astype(str)
    out["reason_codes"] = np.select(
        [
            status.eq("positive"),
            status.eq("assayed_nonhit"),
            status.eq("ambiguous"),
        ],
        [
            "gasperini_adjusted_p_le_0.05",
            "gasperini_assayed_adjusted_p_gt_0.05",
            "gasperini_assayed_missing_adjusted_p_not_used_as_nonhit",
        ],
        default="gasperini_unusable_invalid_coordinate_outlier_or_gene",
    )
    return _standardize_registry(_attach_distance_flags(out))


def parse_fulco_file(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path, sheet_name="Supplementary Table 3a", header=1)
    required = {
        "chr",
        "start",
        "end",
        "Element name",
        "Gene",
        "Fraction change in gene expr",
        "Adjusted p-value",
        "Significant",
        "Valid E-G connection",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Fulco supplement missing columns: {sorted(missing)}")
    chrom = frame["chr"].fillna("").astype(str)
    start = pd.to_numeric(frame["start"], errors="coerce")
    end = pd.to_numeric(frame["end"], errors="coerce")
    midpoint = (start + end) / 2.0
    gene_symbol = frame["Gene"].fillna("").astype(str)
    valid = _bool_series(frame["Valid E-G connection"]) & chrom.str.startswith("chr")
    significant = _bool_series(frame["Significant"])
    promoter_rows = frame["Element name"].fillna("").astype(str).str.startswith("promoter|") & valid
    promoter_midpoints = (
        pd.DataFrame(
            {
                "gene_symbol": gene_symbol[promoter_rows],
                "promoter_midpoint": midpoint[promoter_rows],
            }
        )
        .dropna()
        .groupby("gene_symbol", sort=False)["promoter_midpoint"]
        .median()
    )
    distance = [
        abs(float(site_midpoint) - float(promoter_midpoints.get(symbol, np.nan)))
        if pd.notna(site_midpoint) and symbol in promoter_midpoints
        else np.nan
        for symbol, site_midpoint in zip(gene_symbol, midpoint, strict=True)
    ]
    status = pd.Series("unusable", index=frame.index, dtype="object")
    status.loc[valid & significant] = "positive"
    status.loc[valid & ~significant] = "assayed_nonhit"
    gene_id = "HGNC_SYMBOL:" + gene_symbol
    out = pd.DataFrame(
        {
            "dataset_id": "fulco_2019_crispri_flowfish",
            "source_file": str(path),
            "assay_context": "K562",
            "leakage_role": "v1_training_or_development_do_not_use_as_external_heldout",
            "evidence_level": "element_gene",
            "coordinate_build": "reported_native_Fulco2019_not_reharmonized_in_V4_13",
            "query_id": _interval_id(chrom, start, end),
            "element_id": frame["Element name"].fillna("").astype(str),
            "chrom": chrom,
            "start": start,
            "end": end,
            "gene_id": gene_id,
            "gene_id_type": "hgnc_symbol_surrogate",
            "gene_symbol": gene_symbol,
            "label_status": status,
            "effect_size": pd.to_numeric(frame["Fraction change in gene expr"], errors="coerce"),
            "p_value": np.nan,
            "q_value": pd.to_numeric(frame["Adjusted p-value"], errors="coerce"),
            "valid_connection": valid,
            "distance_to_tss": pd.Series(distance, index=frame.index),
        }
    )
    out["pair_id"] = out["query_id"] + "|" + out["gene_id"].astype(str)
    out["reason_codes"] = np.where(
        out["label_status"].eq("positive"),
        "fulco_significant_valid_e_g_connection",
        np.where(
            out["label_status"].eq("assayed_nonhit"),
            "fulco_valid_e_g_connection_not_significant",
            "fulco_unusable_invalid_e_g_connection_or_coordinate",
        ),
    )
    return _standardize_registry(_attach_distance_flags(out))


def build_local_registry(config: V413DistalDenominatorConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_dir = config.v47_raw_dir
    sources = [
        (
            "engreitz_training_k562",
            raw_dir / "engreitz_crispr_comparison/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz",
            parse_engreitz_file,
            {
                "dataset_id": "engreitz_crispr_comparison_training_k562_grch38",
                "leakage_role": "development_reference_not_external",
            },
        ),
        (
            "engreitz_heldout_5_cell_types",
            raw_dir / "engreitz_crispr_comparison/EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz",
            parse_engreitz_file,
            {
                "dataset_id": "engreitz_crispr_comparison_heldout_5_cell_types_grch38",
                "leakage_role": "external_heldout_denominator_candidate",
            },
        ),
        (
            "gasperini_at_scale",
            raw_dir / "gasperini_2019_gse120861/GSE120861_all_deg_results.at_scale.txt.gz",
            parse_gasperini_file,
            {"leakage_role": "external_perturbseq_denominator_candidate"},
        ),
        (
            "gasperini_pilot",
            raw_dir / "gasperini_2019_gse120861/GSE120861_all_deg_results.pilot.txt.gz",
            parse_gasperini_file,
            {"leakage_role": "external_perturbseq_denominator_candidate"},
        ),
        (
            "fulco_2019",
            config.fulco_xlsx,
            parse_fulco_file,
            {},
        ),
    ]
    registry_parts: list[pd.DataFrame] = []
    audit_rows: list[dict[str, Any]] = []
    for source_name, path, parser, kwargs in sources:
        if not path.exists():
            audit_rows.append(
                {
                    "source_name": source_name,
                    "source_file": str(path),
                    "read_status": "missing",
                    "row_count": 0,
                    "error": "file_not_found",
                    "bytes": 0,
                    "sha256": "",
                }
            )
            continue
        try:
            parsed = parser(path, **kwargs)
            registry_parts.append(parsed)
            audit_rows.append(
                {
                    "source_name": source_name,
                    "source_file": str(path),
                    "read_status": "parsed",
                    "row_count": int(len(parsed)),
                    "error": "",
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        except (ValueError, OSError, KeyError) as exc:
            audit_rows.append(
                {
                    "source_name": source_name,
                    "source_file": str(path),
                    "read_status": "failed",
                    "row_count": 0,
                    "error": str(exc),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    if not registry_parts:
        registry = pd.DataFrame(columns=REGISTRY_COLUMNS)
    else:
        registry = pd.concat(registry_parts, ignore_index=True)
    return registry, pd.DataFrame(audit_rows)


def summarize_sources(registry: pd.DataFrame, source_audit: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if registry.empty:
        return source_audit.copy()
    for (dataset_id, context, leakage_role), group in registry.groupby(
        ["dataset_id", "assay_context", "leakage_role"],
        dropna=False,
        sort=False,
    ):
        positive = group["label_status"].eq("positive")
        nonhit = group["label_status"].eq("assayed_nonhit")
        rows.append(
            {
                "dataset_id": dataset_id,
                "assay_context": context,
                "leakage_role": leakage_role,
                "pair_count": int(len(group)),
                "query_count": int(group["query_id"].nunique()),
                "positive_pair_count": int(positive.sum()),
                "assayed_nonhit_pair_count": int(nonhit.sum()),
                "ambiguous_pair_count": int(group["label_status"].eq("ambiguous").sum()),
                "unusable_pair_count": int(group["label_status"].eq("unusable").sum()),
                "distal_10kb_positive_pair_count": int((positive & group["distal_ge_10kb"]).sum()),
                "distal_10kb_nonhit_pair_count": int((nonhit & group["distal_ge_10kb"]).sum()),
                "distal_50kb_positive_pair_count": int((positive & group["distal_ge_50kb"]).sum()),
                "distal_50kb_nonhit_pair_count": int((nonhit & group["distal_ge_50kb"]).sum()),
                "distal_100kb_positive_pair_count": int(
                    (positive & group["distal_ge_100kb"]).sum()
                ),
                "distal_100kb_nonhit_pair_count": int(
                    (nonhit & group["distal_ge_100kb"]).sum()
                ),
                "promoter_proximal_positive_pair_count": int(
                    (positive & group["promoter_proximal"]).sum()
                ),
                "distance_missing_pair_count": int(group["distance_bin"].eq("distance_missing").sum()),
            }
        )
    parsed = pd.DataFrame(rows)
    return parsed


def build_distal_stratum_summary(registry: pd.DataFrame) -> pd.DataFrame:
    if registry.empty:
        return pd.DataFrame()
    evaluable = registry.loc[registry["label_status"].isin(["positive", "assayed_nonhit"])].copy()
    strata = [
        ("all_evaluable", pd.Series(True, index=evaluable.index)),
        ("promoter_proximal_le_2kb", evaluable["promoter_proximal"]),
        ("distal_ge_10kb", evaluable["distal_ge_10kb"]),
        ("distal_ge_50kb", evaluable["distal_ge_50kb"]),
        ("distal_ge_100kb", evaluable["distal_ge_100kb"]),
        (
            "external_or_heldout_distal_ge_50kb",
            evaluable["distal_ge_50kb"]
            & ~evaluable["leakage_role"].str.contains(
                "development|training|do_not_use",
                regex=True,
                na=False,
            ),
        ),
        (
            "heldout_distal_ge_50kb",
            evaluable["distal_ge_50kb"]
            & evaluable["leakage_role"].str.startswith("external_heldout", na=False),
        ),
    ]
    rows: list[dict[str, Any]] = []
    for stratum, mask in strata:
        group = evaluable.loc[mask].copy()
        positive = group["label_status"].eq("positive")
        nonhit = group["label_status"].eq("assayed_nonhit")
        rows.append(
            {
                "stratum": stratum,
                "pair_count": int(len(group)),
                "query_count": int(group["query_id"].nunique()),
                "dataset_count": int(group["dataset_id"].nunique()),
                "positive_pair_count": int(positive.sum()),
                "assayed_nonhit_pair_count": int(nonhit.sum()),
                "positive_fraction": float(positive.mean()) if len(group) else math.nan,
                "median_abs_distance_to_tss": float(group["distance_to_tss"].median())
                if len(group)
                else math.nan,
            }
        )
    return pd.DataFrame(rows)


def _gate_count(frame: pd.DataFrame, *, distal_threshold: int) -> dict[str, Any]:
    if frame.empty:
        return {
            "pair_count": 0,
            "query_count": 0,
            "positive_pair_count": 0,
            "assayed_nonhit_pair_count": 0,
        }
    distance = pd.to_numeric(frame["distance_to_tss"], errors="coerce").abs()
    eligible = frame["label_status"].isin(["positive", "assayed_nonhit"]) & distance.ge(
        distal_threshold
    )
    group = frame.loc[eligible]
    return {
        "pair_count": int(len(group)),
        "query_count": int(group["query_id"].nunique()),
        "positive_pair_count": int(group["label_status"].eq("positive").sum()),
        "assayed_nonhit_pair_count": int(group["label_status"].eq("assayed_nonhit").sum()),
    }


def build_download_plan(decision: str) -> pd.DataFrame:
    if decision == "LOCAL_DISTAL_DENOMINATOR_PASS_NO_NEW_DOWNLOAD":
        return pd.DataFrame(
            [
                {
                    "priority": 0,
                    "resource": "none",
                    "download_action": "not_needed",
                    "reason": "existing Gasperini/Engreitz/Fulco resources reconstruct a distal perturbation denominator",
                    "expected_bytes": 0,
                    "url_or_discovery_target": "",
                }
            ]
        )
    return pd.DataFrame(
        [
            {
                "priority": 1,
                "resource": "additional_task_matched_distal_perturbation_denominator",
                "download_action": "exact_file_discovery_before_download",
                "reason": "local files did not meet distal positive/nonhit/query gates",
                "expected_bytes": np.nan,
                "url_or_discovery_target": "ENCODE-rE2G/CRISPRi comparison supplements, Gasperini/Engreitz related denominators, STING/beeSTING status tables",
            },
            {
                "priority": 2,
                "resource": "large_raw_single_cell_perturbation_reads",
                "download_action": "manual_only_not_downloaded",
                "reason": "large raw data are outside V4.13 local-first scope",
                "expected_bytes": np.nan,
                "url_or_discovery_target": "GEO/SRA raw archives",
            },
        ]
    )


def build_gate_decision(
    registry: pd.DataFrame,
    source_summary: pd.DataFrame,
    *,
    config: V413DistalDenominatorConfig,
) -> dict[str, Any]:
    combined = _gate_count(registry, distal_threshold=config.primary_distal_threshold_bp)
    external = _gate_count(
        registry.loc[
            ~registry["leakage_role"].str.contains(
                "development|training|do_not_use",
                regex=True,
                na=False,
            )
        ],
        distal_threshold=config.primary_distal_threshold_bp,
    )
    heldout = _gate_count(
        registry.loc[registry["leakage_role"].str.startswith("external_heldout", na=False)],
        distal_threshold=config.primary_distal_threshold_bp,
    )

    def passes(counts: dict[str, Any]) -> bool:
        return (
            counts["positive_pair_count"] >= config.min_distal_positive_pairs
            and counts["assayed_nonhit_pair_count"] >= config.min_distal_assayed_nonhit_pairs
            and counts["query_count"] >= config.min_distal_query_count
        )

    dataset_passes = []
    for row in source_summary.to_dict(orient="records"):
        dataset_counts = {
            "positive_pair_count": int(row.get("distal_50kb_positive_pair_count", 0) or 0),
            "assayed_nonhit_pair_count": int(row.get("distal_50kb_nonhit_pair_count", 0) or 0),
            "query_count": int(row.get("query_count", 0) or 0),
        }
        if passes(dataset_counts):
            dataset_passes.append(str(row.get("dataset_id", "")))

    combined_pass = passes(combined)
    external_pass = passes(external)
    heldout_pass = passes(heldout)
    if combined_pass:
        overall = "LOCAL_DISTAL_DENOMINATOR_PASS_NO_NEW_DOWNLOAD"
    else:
        overall = "LOCAL_DISTAL_DENOMINATOR_FAIL_NEW_DATA_DISCOVERY_NEEDED"

    failure_reasons: list[str] = []
    if not combined_pass:
        if combined["positive_pair_count"] < config.min_distal_positive_pairs:
            failure_reasons.append("insufficient_distal_positive_pairs")
        if combined["assayed_nonhit_pair_count"] < config.min_distal_assayed_nonhit_pairs:
            failure_reasons.append("insufficient_distal_assayed_nonhit_pairs")
        if combined["query_count"] < config.min_distal_query_count:
            failure_reasons.append("insufficient_distal_query_count")

    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": overall,
        "download_new_data_required": not combined_pass,
        "model_training_allowed": False,
        "performance_claim_allowed": False,
        "local_denominator_gate_pass": combined_pass,
        "external_or_heldout_gate_pass": external_pass,
        "heldout_gate_pass": heldout_pass,
        "dataset_level_gate_passes": dataset_passes,
        "primary_distal_threshold_bp": config.primary_distal_threshold_bp,
        "thresholds": {
            "min_distal_positive_pairs": config.min_distal_positive_pairs,
            "min_distal_assayed_nonhit_pairs": config.min_distal_assayed_nonhit_pairs,
            "min_distal_query_count": config.min_distal_query_count,
        },
        "combined_distal_counts": combined,
        "external_or_heldout_distal_counts": external,
        "heldout_distal_counts": heldout,
        "failure_reasons": failure_reasons,
        "claim_boundary": [
            "V4.13 reconstructs a distal perturbation denominator only.",
            "It does not attach contact/rE2G evidence, train a model, tune thresholds, or make performance claims.",
            "Fulco rows are retained for development/provenance but are not external held-out evidence.",
            "Gasperini coordinates are not reharmonized in V4.13; distance-based strata use within-file target TSS fields.",
        ],
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    source_summary: pd.DataFrame,
    stratum_summary: pd.DataFrame,
    download_plan: pd.DataFrame,
) -> None:
    report = f"""# V4.13 Distal Perturbation Denominator Reconstruction

Schema version: `{SCHEMA_VERSION}`

## Decision

`{decision["overall_decision"]}`

- New data download required: `{decision["download_new_data_required"]}`
- Model training allowed in this sprint: `false`
- Performance claim allowed in this sprint: `false`

## Gate counts

```json
{json.dumps(_json_safe(decision["combined_distal_counts"]), indent=2, sort_keys=True)}
```

## Source-level summary

```text
{source_summary.to_string(index=False) if len(source_summary) else "No source rows parsed."}
```

## Stratum summary

```text
{stratum_summary.to_string(index=False) if len(stratum_summary) else "No evaluable strata."}
```

## Conditional download plan

```text
{download_plan.to_string(index=False) if len(download_plan) else "No download plan emitted."}
```

## Boundary

- This is denominator reconstruction, not model fitting.
- Missing, ambiguous, unusable, and unassayed rows are not converted into negatives.
- Positive and assayed-nonhit rows are retained with leakage/provenance roles for later held-out decisions.
"""
    (output / "v4_13_report.md").write_text(report, encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_13_freeze_manifest.json"
    files = [
        {
            "relative_path": path.relative_to(output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != freeze_path
    ]
    _write_json(freeze_path, {"schema_version": SCHEMA_VERSION, "files": files})


def run_v4_13_distal_denominator_reconstruction(
    config: V413DistalDenominatorConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    registry, source_parse_audit = build_local_registry(config)
    source_summary = summarize_sources(registry, source_parse_audit)
    stratum_summary = build_distal_stratum_summary(registry)
    decision = build_gate_decision(registry, source_summary, config=config)
    download_plan = build_download_plan(str(decision["overall_decision"]))

    registry.to_parquet(output / "v4_13_distal_label_registry.parquet", index=False)
    registry.head(5000).to_csv(
        output / "v4_13_distal_label_registry_preview.tsv",
        sep="\t",
        index=False,
    )
    registry.to_csv(
        output / "v4_13_distal_label_registry.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    source_parse_audit.to_csv(output / "v4_13_source_parse_audit.tsv", sep="\t", index=False)
    source_summary.to_csv(output / "v4_13_source_audit.tsv", sep="\t", index=False)
    stratum_summary.to_csv(output / "v4_13_distal_stratum_summary.tsv", sep="\t", index=False)
    download_plan.to_csv(output / "v4_13_new_data_download_plan.tsv", sep="\t", index=False)
    _write_json(output / "v4_13_candidate_denominator_gate.json", decision)
    _write_report(output, decision, source_summary, stratum_summary, download_plan)
    input_paths = [
        config.v47_output_dir / "v4_7_gasperini_engreitz_downloads.tsv",
        config.v47_output_dir / "v4_7_schema_inspection.tsv",
        config.v47_raw_dir
        / "engreitz_crispr_comparison/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz",
        config.v47_raw_dir
        / "engreitz_crispr_comparison/EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz",
        config.v47_raw_dir
        / "gasperini_2019_gse120861/GSE120861_all_deg_results.at_scale.txt.gz",
        config.v47_raw_dir
        / "gasperini_2019_gse120861/GSE120861_all_deg_results.pilot.txt.gz",
        config.fulco_xlsx,
    ]
    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_13_distal_perturbation_denominator_reconstruction",
                "local_first": True,
                "conditional_download_branch": bool(decision["download_new_data_required"]),
                "primary_distal_threshold_bp": config.primary_distal_threshold_bp,
            },
            input_paths=[path for path in input_paths if path.exists()],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script_dir = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script_dir.exists():
        for script in sorted(source_script_dir.glob("run_v4_13_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return decision
