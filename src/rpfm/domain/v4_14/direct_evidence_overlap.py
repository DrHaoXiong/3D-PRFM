from __future__ import annotations

import gzip
import json
import math
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rpfm.domain.v4_10.tapseq_specific_graph import (
    DEFAULT_NASSER_CONTEXTS,
    _build_gene_promoters,
    _load_encode_contacts,
    _load_nasser_tables,
    _match_encode_contacts_to_tapseq,
    _match_nasser_to_tapseq,
    attach_encode_contact,
    attach_nasser_abc_contact,
)
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.14.0"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_14_denominator_direct_evidence_overlap_20260630"
)
DEFAULT_V413_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_13_distal_perturbation_denominator_20260630"
)
DEFAULT_NASSER_ROOT = Path("/mnt/d/3D_RPFM/storage/raw/regulatory/nasser_2021/ABC-Output")
DEFAULT_CONTACT_DIR = Path("/mnt/d/3D_RPFM/storage/raw/regulatory/encode_k562_contact_v3_2b")
DEFAULT_RE2G_DIR = Path("/mnt/d/3D_RPFM/storage/raw/regulatory/encode_re2g_k562_v4_12")


def _path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    text = str(value)
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if os.name != "nt" and match:
        rest = match.group(2).replace("\\", "/")
        return Path(f"/mnt/{match.group(1).lower()}/{rest}")
    return Path(text)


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


def _format_values(values: pd.Series) -> str:
    return ";".join(sorted(set(map(str, values.dropna()))))


@dataclass(frozen=True)
class V414DirectEvidenceOverlapConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v413_output_dir: Path = DEFAULT_V413_DIR
    nasser_root: Path = DEFAULT_NASSER_ROOT
    encode_contact_dir: Path = DEFAULT_CONTACT_DIR
    re2g_dir: Path = DEFAULT_RE2G_DIR
    nasser_contexts: tuple[str, ...] = field(default_factory=lambda: DEFAULT_NASSER_CONTEXTS)
    promoter_window_bp: int = 2_000
    random_seed: int = 20260630
    chunk_size: int = 250_000
    primary_distal_threshold_bp: int = 50_000
    min_direct_supported_positive_pairs: int = 50
    min_direct_supported_nonhit_pairs: int = 200
    min_direct_supported_query_fraction: float = 0.05
    min_distal_direct_supported_positives: int = 20
    min_multigene_direct_supported_queries: int = 20
    full_score_re2g_policy: str = "if_primary_fails"


def _read_v413_registry(path: Path) -> pd.DataFrame:
    registry = pd.read_parquet(path)
    required = {
        "dataset_id",
        "leakage_role",
        "query_id",
        "pair_id",
        "chrom",
        "start",
        "end",
        "gene_id",
        "gene_symbol",
        "label_status",
        "distance_to_tss",
        "distal_ge_10kb",
        "distal_ge_50kb",
        "distal_ge_100kb",
    }
    missing = required.difference(registry.columns)
    if missing:
        raise ValueError(f"V4.13 registry missing columns: {sorted(missing)}")
    labels = registry.loc[registry["label_status"].isin(["positive", "assayed_nonhit"])].copy()
    labels = labels.loc[
        labels["chrom"].fillna("").astype(str).str.startswith("chr")
        & pd.to_numeric(labels["start"], errors="coerce").notna()
        & pd.to_numeric(labels["end"], errors="coerce").notna()
    ].copy()
    labels["denominator_row_id"] = np.arange(len(labels), dtype=np.int64)
    labels["chrom_grch38"] = labels["chrom"].astype(str)
    labels["start_grch38"] = pd.to_numeric(labels["start"], errors="coerce").astype(int)
    labels["end_grch38"] = pd.to_numeric(labels["end"], errors="coerce").astype(int)
    labels["gene_id"] = labels["gene_id"].fillna("").astype(str).str.replace(r"\.\d+$", "", regex=True)
    labels["gene_symbol"] = labels["gene_symbol"].fillna("").astype(str)
    labels["gene_symbol_upper"] = labels["gene_symbol"].str.upper()
    labels["distance_to_tss"] = pd.to_numeric(labels["distance_to_tss"], errors="coerce").abs()
    labels["distal_for_gate"] = labels["distance_to_tss"].ge(50_000).fillna(False)
    labels["candidate_gene_count"] = (
        labels.groupby(["dataset_id", "query_id"], dropna=False)["gene_id"]
        .transform("nunique")
        .fillna(0)
        .astype(int)
    )
    return labels


def build_initial_graph(labels: pd.DataFrame) -> pd.DataFrame:
    graph = labels.copy()
    defaults: dict[str, Any] = {
        "abc_available": False,
        "abc_score_max": np.nan,
        "abc_contexts": "",
        "nasser_abc_pair_count": 0,
        "nasser_hic_contact_available": False,
        "nasser_hic_contact_max": np.nan,
        "nasser_hic_contact_contexts": "",
        "encode_contact_available": False,
        "encode_contact_file_count": 0,
        "encode_contact_max_score": np.nan,
        "encode_contact_sources": "",
        "primary_re2g_available": False,
        "primary_re2g_score_max": np.nan,
        "primary_re2g_sources": "",
        "full_score_re2g_available": False,
        "full_score_re2g_score_max": np.nan,
        "full_score_re2g_sources": "",
    }
    for column, value in defaults.items():
        graph[column] = value
    return graph


def _read_bed_header(path: Path) -> list[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                return line.removeprefix("#").rstrip("\n").split("\t")
            if line.strip():
                return line.rstrip("\n").split("\t")
    raise ValueError(f"empty BED file: {path}")


def _re2g_files(root: Path, *, tier: str) -> list[Path]:
    if not root.exists():
        return []
    files = sorted(root.glob("*/*.bed.gz"))
    if tier == "primary":
        return [path for path in files if path.parent.name in {"ENCFF973VRM", "ENCFF719SSG"}]
    if tier == "full_score":
        return [path for path in files if path.parent.name in {"ENCFF131KPA", "ENCFF680NBP"}]
    return files


def _target_gene_id_column(columns: list[str]) -> str | None:
    for candidate in ["TargetGeneEnsemblID", "TargetGeneEnsembl_ID", "target_gene_ensembl_id"]:
        if candidate in columns:
            return candidate
    return None


def _target_gene_symbol_column(columns: list[str]) -> str | None:
    for candidate in ["TargetGene", "target_gene", "gene_symbol"]:
        if candidate in columns:
            return candidate
    return None


def _score_column(columns: list[str]) -> str | None:
    for candidate in ["Score", "ABC.Score", "ABC.Score.Feature", "3DContact.Feature", "hic_contact"]:
        if candidate in columns:
            return candidate
    return None


def _match_re2g_chunk(
    chunk: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    file_accession: str,
    support_mode: str,
) -> pd.DataFrame:
    if chunk.empty or labels.empty:
        return pd.DataFrame()
    columns = list(chunk.columns)
    chrom_col = "#chr" if "#chr" in columns else "chr"
    gene_id_col = _target_gene_id_column(columns)
    gene_symbol_col = _target_gene_symbol_column(columns)
    score_col = _score_column(columns)
    if chrom_col not in chunk.columns or gene_id_col is None and gene_symbol_col is None:
        return pd.DataFrame()
    evidence = chunk.loc[chunk[chrom_col].astype(str).isin(set(labels.chrom_grch38))].copy()
    if evidence.empty:
        return pd.DataFrame()
    evidence["start"] = pd.to_numeric(evidence["start"], errors="coerce")
    evidence["end"] = pd.to_numeric(evidence["end"], errors="coerce")
    evidence = evidence.dropna(subset=["start", "end"]).copy()
    if evidence.empty:
        return pd.DataFrame()
    evidence["start"] = evidence["start"].astype(int)
    evidence["end"] = evidence["end"].astype(int)
    evidence["target_gene_id"] = (
        evidence[gene_id_col].fillna("").astype(str).str.replace(r"\.\d+$", "", regex=True)
        if gene_id_col
        else ""
    )
    evidence["target_gene_symbol_upper"] = (
        evidence[gene_symbol_col].fillna("").astype(str).str.upper() if gene_symbol_col else ""
    )
    gene_ids = set(labels.loc[labels["gene_id"].str.startswith("ENSG"), "gene_id"])
    symbols = set(labels["gene_symbol_upper"])
    evidence = evidence.loc[
        evidence["target_gene_id"].isin(gene_ids)
        | evidence["target_gene_symbol_upper"].isin(symbols)
    ].copy()
    if evidence.empty:
        return pd.DataFrame()
    score = pd.to_numeric(evidence[score_col], errors="coerce") if score_col else pd.Series(np.nan, index=evidence.index)
    evidence["evidence_score"] = score
    label_by_id = {
        (chrom, gene): group
        for (chrom, gene), group in labels.loc[labels["gene_id"].str.startswith("ENSG")].groupby(
            ["chrom_grch38", "gene_id"],
            sort=False,
        )
    }
    label_by_symbol = {
        (chrom, gene): group
        for (chrom, gene), group in labels.groupby(["chrom_grch38", "gene_symbol_upper"], sort=False)
    }
    rows: list[dict[str, Any]] = []
    for ev in evidence.to_dict(orient="records"):
        chrom = str(ev[chrom_col])
        matched_groups: list[pd.DataFrame] = []
        if ev["target_gene_id"]:
            group = label_by_id.get((chrom, str(ev["target_gene_id"])))
            if group is not None:
                matched_groups.append(group)
        if ev["target_gene_symbol_upper"]:
            group = label_by_symbol.get((chrom, str(ev["target_gene_symbol_upper"])))
            if group is not None:
                matched_groups.append(group)
        if not matched_groups:
            continue
        candidates = pd.concat(matched_groups, ignore_index=False).drop_duplicates(
            subset=["denominator_row_id"]
        )
        overlaps = candidates.loc[
            candidates["start_grch38"].lt(int(ev["end"]))
            & candidates["end_grch38"].gt(int(ev["start"]))
        ]
        if overlaps.empty:
            continue
        for label in overlaps.itertuples(index=False):
            rows.append(
                {
                    "denominator_row_id": int(label.denominator_row_id),
                    "dataset_id": label.dataset_id,
                    "query_id": label.query_id,
                    "pair_id": label.pair_id,
                    "gene_id": label.gene_id,
                    "gene_symbol": label.gene_symbol,
                    "label_status": label.label_status,
                    "support_mode": support_mode,
                    "file_accession": file_accession,
                    "evidence_chrom": chrom,
                    "evidence_start": int(ev["start"]),
                    "evidence_end": int(ev["end"]),
                    "evidence_score": float(ev["evidence_score"])
                    if pd.notna(ev["evidence_score"])
                    else math.nan,
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates()


def match_re2g_files(
    labels: pd.DataFrame,
    paths: list[Path],
    *,
    support_mode: str,
    chunk_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, Any]] = []
    usecols_base = {
        "#chr",
        "chr",
        "start",
        "end",
        "TargetGene",
        "TargetGeneEnsemblID",
        "TargetGeneEnsembl_ID",
        "Score",
        "ABC.Score",
        "ABC.Score.Feature",
        "3DContact.Feature",
        "hic_contact",
    }
    for path in paths:
        file_accession = path.parent.name
        row = {
            "source_kind": "encode_re2g_prediction",
            "support_mode": support_mode,
            "path": str(path),
            "file_accession": file_accession,
            "exists": path.exists(),
            "bytes": path.stat().st_size if path.exists() else 0,
            "sha256": sha256_file(path) if path.exists() else "",
            "status": "loaded" if path.exists() else "missing",
            "matched_rows": 0,
        }
        if not path.exists():
            manifest_rows.append(row)
            continue
        header = _read_bed_header(path)
        usecols = [column for column in header if column in usecols_base]
        for required in ["#chr", "chr", "start", "end"]:
            if required in header and required not in usecols:
                usecols.append(required)
        matched_parts: list[pd.DataFrame] = []
        for chunk in pd.read_csv(
            path,
            sep="\t",
            comment="#",
            names=header,
            header=None,
            compression="gzip" if path.suffix == ".gz" else None,
            usecols=usecols,
            chunksize=chunk_size,
            low_memory=False,
        ):
            matched = _match_re2g_chunk(
                chunk,
                labels,
                file_accession=file_accession,
                support_mode=support_mode,
            )
            if not matched.empty:
                matched_parts.append(matched)
        if matched_parts:
            matched_for_file = pd.concat(matched_parts, ignore_index=True).drop_duplicates()
            row["matched_rows"] = int(len(matched_for_file))
            rows.append(matched_for_file)
        manifest_rows.append(row)
    matches = (
        pd.concat(rows, ignore_index=True).drop_duplicates()
        if rows
        else pd.DataFrame(
            columns=[
                "denominator_row_id",
                "dataset_id",
                "query_id",
                "pair_id",
                "gene_id",
                "gene_symbol",
                "label_status",
                "support_mode",
                "file_accession",
                "evidence_chrom",
                "evidence_start",
                "evidence_end",
                "evidence_score",
            ]
        )
    )
    return matches, pd.DataFrame(manifest_rows)


def attach_re2g_support(
    graph: pd.DataFrame,
    matches: pd.DataFrame,
    *,
    support_mode: str,
) -> pd.DataFrame:
    out = graph.copy()
    prefix = "primary_re2g" if support_mode == "primary_thresholded" else "full_score_re2g"
    available_col = f"{prefix}_available"
    score_col = f"{prefix}_score_max"
    source_col = f"{prefix}_sources"
    if matches.empty:
        out[available_col] = False
        return out
    summary = (
        matches.groupby("denominator_row_id", dropna=False)
        .agg(
            re2g_score_max=("evidence_score", "max"),
            re2g_sources=("file_accession", _format_values),
            re2g_match_count=("file_accession", "size"),
        )
        .reset_index()
    )
    out = out.merge(summary, on="denominator_row_id", how="left", validate="one_to_one")
    out[available_col] = out["re2g_match_count"].fillna(0).astype(int).gt(0)
    out[score_col] = out["re2g_score_max"]
    out[source_col] = out["re2g_sources"].fillna("")
    out = out.drop(columns=["re2g_score_max", "re2g_sources", "re2g_match_count"])
    return out


def finalize_direct_flags(graph: pd.DataFrame) -> pd.DataFrame:
    out = graph.copy()
    for column in [
        "nasser_hic_contact_available",
        "encode_contact_available",
        "primary_re2g_available",
        "full_score_re2g_available",
        "abc_available",
    ]:
        out[column] = out[column].fillna(False).astype(bool)
    out["contact_available"] = out["nasser_hic_contact_available"] | out["encode_contact_available"]
    out["primary_direct_supported"] = out["contact_available"] | out["primary_re2g_available"]
    out["sensitivity_direct_supported"] = (
        out["primary_direct_supported"] | out["full_score_re2g_available"]
    )
    out["abc_or_primary_re2g_supported"] = out["abc_available"] | out["primary_re2g_available"]
    out["abc_missing_contact_covered"] = ~out["abc_available"] & out["contact_available"]
    out["source_count_primary_direct"] = (
        out["nasser_hic_contact_available"].astype(int)
        + out["encode_contact_available"].astype(int)
        + out["primary_re2g_available"].astype(int)
    )
    out["candidate_tier_v4_14"] = "baseline_only"
    out.loc[out["abc_available"], "candidate_tier_v4_14"] = "abc_supported_baseline_overlap"
    out.loc[out["primary_direct_supported"], "candidate_tier_v4_14"] = "primary_direct_supported"
    out.loc[
        ~out["primary_direct_supported"] & out["full_score_re2g_available"],
        "candidate_tier_v4_14",
    ] = "full_score_re2g_sensitivity_only"
    return out


def _support_counts(frame: pd.DataFrame, support_column: str) -> dict[str, Any]:
    if frame.empty:
        return {
            "pair_count": 0,
            "query_count": 0,
            "positive_pair_count": 0,
            "assayed_nonhit_pair_count": 0,
            "supported_pair_count": 0,
            "supported_query_count": 0,
            "supported_positive_pair_count": 0,
            "supported_nonhit_pair_count": 0,
        }
    support = frame[support_column].fillna(False).astype(bool)
    positive = frame["label_status"].eq("positive")
    nonhit = frame["label_status"].eq("assayed_nonhit")
    return {
        "pair_count": int(len(frame)),
        "query_count": int(frame["query_id"].nunique()),
        "positive_pair_count": int(positive.sum()),
        "assayed_nonhit_pair_count": int(nonhit.sum()),
        "supported_pair_count": int(support.sum()),
        "supported_query_count": int(frame.loc[support, "query_id"].nunique()),
        "supported_positive_pair_count": int((support & positive).sum()),
        "supported_nonhit_pair_count": int((support & nonhit).sum()),
    }


def build_overlap_audit(graph: pd.DataFrame) -> pd.DataFrame:
    support_columns = [
        "abc_available",
        "nasser_hic_contact_available",
        "encode_contact_available",
        "contact_available",
        "primary_re2g_available",
        "full_score_re2g_available",
        "primary_direct_supported",
        "sensitivity_direct_supported",
        "abc_missing_contact_covered",
    ]
    strata: list[tuple[str, pd.Series]] = [
        ("all_evaluable", pd.Series(True, index=graph.index)),
        ("distal_ge_10kb", graph["distal_ge_10kb"].fillna(False).astype(bool)),
        ("distal_ge_50kb", graph["distal_ge_50kb"].fillna(False).astype(bool)),
        ("distal_ge_100kb", graph["distal_ge_100kb"].fillna(False).astype(bool)),
        (
            "external_or_heldout_distal_ge_50kb",
            graph["distal_ge_50kb"].fillna(False).astype(bool)
            & ~graph["leakage_role"].str.contains("development|training|do_not_use", regex=True, na=False),
        ),
        (
            "heldout_distal_ge_50kb",
            graph["distal_ge_50kb"].fillna(False).astype(bool)
            & graph["leakage_role"].str.startswith("external_heldout", na=False),
        ),
    ]
    rows: list[dict[str, Any]] = []
    for stratum, mask in strata:
        subset = graph.loc[mask]
        for support_column in support_columns:
            counts = _support_counts(subset, support_column)
            rows.append(
                {
                    "stratum": stratum,
                    "support_column": support_column,
                    **counts,
                    "supported_positive_fraction": counts["supported_positive_pair_count"]
                    / max(1, counts["positive_pair_count"]),
                    "supported_nonhit_fraction": counts["supported_nonhit_pair_count"]
                    / max(1, counts["assayed_nonhit_pair_count"]),
                    "supported_query_fraction": counts["supported_query_count"]
                    / max(1, counts["query_count"]),
                }
            )
    return pd.DataFrame(rows)


def build_source_overlap_audit(graph: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (dataset_id, leakage_role), group in graph.groupby(["dataset_id", "leakage_role"], sort=False):
        for support_column in [
            "abc_available",
            "contact_available",
            "primary_re2g_available",
            "full_score_re2g_available",
            "primary_direct_supported",
            "sensitivity_direct_supported",
        ]:
            rows.append(
                {
                    "dataset_id": dataset_id,
                    "leakage_role": leakage_role,
                    "support_column": support_column,
                    **_support_counts(group, support_column),
                }
            )
    return pd.DataFrame(rows)


def build_gate_decision(
    graph: pd.DataFrame,
    resource_manifest: pd.DataFrame,
    *,
    config: V414DirectEvidenceOverlapConfig,
) -> dict[str, Any]:
    labels = graph.loc[graph["label_status"].isin(["positive", "assayed_nonhit"])].copy()
    positive = labels["label_status"].eq("positive")
    nonhit = labels["label_status"].eq("assayed_nonhit")
    distal = pd.to_numeric(labels["distance_to_tss"], errors="coerce").ge(
        config.primary_distal_threshold_bp
    )
    multigene = pd.to_numeric(labels["candidate_gene_count"], errors="coerce").gt(1)

    def coverage(support_column: str) -> dict[str, Any]:
        support = labels[support_column].fillna(False).astype(bool)
        query_fraction = labels.loc[support, "query_id"].nunique() / max(1, labels["query_id"].nunique())
        counts = {
            "supported_positive_pair_count": int((support & positive).sum()),
            "supported_nonhit_pair_count": int((support & nonhit).sum()),
            "supported_query_count": int(labels.loc[support, "query_id"].nunique()),
            "supported_query_fraction": float(query_fraction),
            "distal_supported_positive_pair_count": int((support & positive & distal).sum()),
            "multi_gene_supported_query_count": int(labels.loc[support & multigene, "query_id"].nunique()),
        }
        counts["pass"] = (
            counts["supported_positive_pair_count"] >= config.min_direct_supported_positive_pairs
            and counts["supported_nonhit_pair_count"] >= config.min_direct_supported_nonhit_pairs
            and counts["supported_query_fraction"] >= config.min_direct_supported_query_fraction
            and counts["distal_supported_positive_pair_count"] >= config.min_distal_direct_supported_positives
            and counts["multi_gene_supported_query_count"] >= config.min_multigene_direct_supported_queries
        )
        return counts

    primary = coverage("primary_direct_supported")
    sensitivity = coverage("sensitivity_direct_supported")
    abc_counts = coverage("abc_available")
    contact_counts = coverage("contact_available")
    full_score_evaluated = bool(labels["full_score_re2g_available"].fillna(False).astype(bool).any())
    if primary["pass"]:
        decision = "V4_14_PRIMARY_DIRECT_EVIDENCE_OVERLAP_PASS"
    elif sensitivity["pass"]:
        decision = "V4_14_PRIMARY_FAIL_FULL_SCORE_RE2G_SENSITIVITY_PASS"
    elif contact_counts["supported_positive_pair_count"] > 0 or abc_counts["supported_positive_pair_count"] > 0:
        decision = "V4_14_PARTIAL_GO_EVIDENCE_OVERLAP_ATTACHED_DIRECT_GATE_FAILED"
    else:
        decision = "V4_14_COVERAGE_FAILED_NOT_IDENTIFIABLE"
    failure_reasons: list[str] = []
    if not primary["pass"]:
        if primary["supported_positive_pair_count"] < config.min_direct_supported_positive_pairs:
            failure_reasons.append("primary_direct_supported_positive_pairs_below_threshold")
        if primary["supported_nonhit_pair_count"] < config.min_direct_supported_nonhit_pairs:
            failure_reasons.append("primary_direct_supported_nonhit_pairs_below_threshold")
        if primary["supported_query_fraction"] < config.min_direct_supported_query_fraction:
            failure_reasons.append("primary_direct_supported_query_fraction_below_threshold")
        if primary["distal_supported_positive_pair_count"] < config.min_distal_direct_supported_positives:
            failure_reasons.append("primary_distal_direct_supported_positive_pairs_below_threshold")
        if primary["multi_gene_supported_query_count"] < config.min_multigene_direct_supported_queries:
            failure_reasons.append("primary_multi_gene_direct_supported_queries_below_threshold")
    if {"source_kind", "status"}.issubset(resource_manifest.columns) and not resource_manifest.empty:
        resource_status = (
            resource_manifest.groupby(["source_kind", "status"], dropna=False)
            .size()
            .reset_index(name="file_count")
            .to_dict(orient="records")
        )
    else:
        resource_status = []
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": decision,
        "performance_claim_allowed": False,
        "training_allowed": False,
        "primary_direct_overlap_pass": bool(primary["pass"]),
        "full_score_re2g_evaluated": full_score_evaluated,
        "full_score_sensitivity_overlap_pass": bool(sensitivity["pass"])
        if full_score_evaluated
        else None,
        "formal_evaluation_data_ready": bool(primary["pass"]),
        "primary_distal_threshold_bp": config.primary_distal_threshold_bp,
        "thresholds": {
            "min_direct_supported_positive_pairs": config.min_direct_supported_positive_pairs,
            "min_direct_supported_nonhit_pairs": config.min_direct_supported_nonhit_pairs,
            "min_direct_supported_query_fraction": config.min_direct_supported_query_fraction,
            "min_distal_direct_supported_positives": config.min_distal_direct_supported_positives,
            "min_multigene_direct_supported_queries": config.min_multigene_direct_supported_queries,
        },
        "counts": {
            "candidate_pair_count": int(len(graph)),
            "query_count": int(graph["query_id"].nunique()),
            "positive_pair_count": int(positive.sum()),
            "assayed_nonhit_pair_count": int(nonhit.sum()),
            "abc": abc_counts,
            "contact": contact_counts,
            "primary_direct": primary,
            "sensitivity_direct": sensitivity,
        },
        "resource_status": resource_status,
        "failure_reasons": failure_reasons,
        "claim_boundary": [
            "V4.14 attaches evidence overlap only; it does not train, tune, or evaluate model performance.",
            "Primary direct support is thresholded rE2G plus contact evidence.",
            "Full-score rE2G is sensitivity-only and cannot promote a result to primary.",
            "ABC overlap is reported separately as baseline evidence, not primary direct evidence.",
        ],
    }


def _resource_manifest(
    nasser_manifest: list[dict[str, Any]],
    contact_manifest: list[dict[str, Any]],
    re2g_manifest: pd.DataFrame,
) -> pd.DataFrame:
    rows = [*nasser_manifest, *contact_manifest]
    manifest = pd.concat([pd.DataFrame(rows), re2g_manifest], ignore_index=True, sort=False)
    if manifest.empty:
        return pd.DataFrame(
            columns=["source_kind", "support_mode", "path", "exists", "bytes", "sha256", "status"]
        )
    return manifest


def _skipped_full_score_manifest(paths: list[Path], reason: str) -> pd.DataFrame:
    rows = [
        {
            "source_kind": "encode_re2g_prediction",
            "support_mode": "full_score_sensitivity",
            "path": str(path),
            "file_accession": path.parent.name,
            "exists": path.exists(),
            "bytes": path.stat().st_size if path.exists() else 0,
            "sha256": sha256_file(path) if path.exists() else "",
            "status": "skipped",
            "matched_rows": 0,
            "skip_reason": reason,
        }
        for path in paths
    ]
    return pd.DataFrame(rows)


def _write_stage_log(output: Path, rows: list[dict[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(output / "v4_14_stage_log.tsv", sep="\t", index=False)


def _write_report(
    output: Path,
    decision: dict[str, Any],
    overlap_audit: pd.DataFrame,
    source_audit: pd.DataFrame,
    resource_manifest: pd.DataFrame,
) -> None:
    key = overlap_audit.loc[
        overlap_audit["stratum"].isin(["all_evaluable", "distal_ge_50kb", "heldout_distal_ge_50kb"])
        & overlap_audit["support_column"].isin(
            ["abc_available", "contact_available", "primary_re2g_available", "primary_direct_supported"]
        )
    ]
    resource_summary = (
        resource_manifest.groupby(["source_kind", "support_mode", "status"], dropna=False)
        .agg(file_count=("path", "size"), bytes=("bytes", "sum"), matched_rows=("matched_rows", "sum"))
        .reset_index()
        .to_string(index=False)
        if not resource_manifest.empty
        else "No resource manifest rows."
    )
    report = f"""# V4.14 denominator-direct-evidence overlap

Schema version: `{SCHEMA_VERSION}`

## Decision

`{decision["overall_decision"]}`

- Primary direct overlap pass: `{decision["primary_direct_overlap_pass"]}`
- Full-score sensitivity overlap pass: `{decision["full_score_sensitivity_overlap_pass"]}`
- Performance claim allowed: `false`
- Training allowed: `false`

## Primary counts

```json
{json.dumps(_json_safe(decision["counts"]["primary_direct"]), indent=2, sort_keys=True)}
```

## Key overlap audit

```text
{key.to_string(index=False) if len(key) else "No key overlap rows."}
```

## Source-level audit preview

```text
{source_audit.head(30).to_string(index=False) if len(source_audit) else "No source audit rows."}
```

## Resource summary

```text
{resource_summary}
```

## Boundary

- Primary direct support = thresholded ENCODE-rE2G + Nasser/ENCODE contact evidence.
- Full-score rE2G support is retained only as sensitivity evidence.
- ABC is reported as baseline overlap and not counted as direct evidence.
- This is still an identifiability/coverage audit, not a performance evaluation.
"""
    (output / "v4_14_direct_evidence_overlap_report.md").write_text(report, encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_14_freeze_manifest.json"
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


def run_v4_14_direct_evidence_overlap(
    config: V414DirectEvidenceOverlapConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    stage_log: list[dict[str, Any]] = []

    def record_stage(stage: str, start: float, **extra: Any) -> None:
        stage_log.append(
            {
                "stage": stage,
                "elapsed_seconds": round(time.perf_counter() - start, 3),
                **extra,
            }
        )
        _write_stage_log(output, stage_log)

    t0 = time.perf_counter()
    labels = _read_v413_registry(config.v413_output_dir / "v4_13_distal_label_registry.parquet")
    graph = build_initial_graph(labels)
    chroms = set(labels["chrom_grch38"].astype(str))
    record_stage("read_v4_13_registry", t0, label_rows=len(labels), chrom_count=len(chroms))

    t0 = time.perf_counter()
    nasser, gene_tss, nasser_manifest = _load_nasser_tables(
        config.nasser_root,
        config.nasser_contexts,
        chroms,
    )
    nasser_matches = _match_nasser_to_tapseq(labels, nasser)
    graph, _ = attach_nasser_abc_contact(graph, nasser_matches)
    record_stage(
        "attach_nasser_abc_hic",
        t0,
        nasser_rows=len(nasser),
        nasser_matches=len(nasser_matches),
    )

    t0 = time.perf_counter()
    contacts, contact_manifest = _load_encode_contacts(config.encode_contact_dir, chroms)
    promoters = _build_gene_promoters(labels, gene_tss, config.promoter_window_bp)
    contact_matches = _match_encode_contacts_to_tapseq(labels, contacts, promoters)
    graph, _ = attach_encode_contact(graph, contact_matches)
    record_stage(
        "attach_encode_contact",
        t0,
        contact_rows=len(contacts),
        promoter_rows=len(promoters),
        contact_matches=len(contact_matches),
    )

    t0 = time.perf_counter()
    primary_re2g, primary_manifest = match_re2g_files(
        labels,
        _re2g_files(config.re2g_dir, tier="primary"),
        support_mode="primary_thresholded",
        chunk_size=config.chunk_size,
    )
    graph = attach_re2g_support(graph, primary_re2g, support_mode="primary_thresholded")
    record_stage("attach_primary_re2g", t0, primary_re2g_matches=len(primary_re2g))

    graph = finalize_direct_flags(graph)
    preliminary_manifest = _resource_manifest(nasser_manifest, contact_manifest, primary_manifest)
    preliminary_gate = build_gate_decision(graph, preliminary_manifest, config=config)
    full_paths = _re2g_files(config.re2g_dir, tier="full_score")
    run_full_score = config.full_score_re2g_policy == "always" or (
        config.full_score_re2g_policy == "if_primary_fails"
        and not preliminary_gate["primary_direct_overlap_pass"]
    )
    if run_full_score:
        t0 = time.perf_counter()
        full_re2g, full_manifest = match_re2g_files(
            labels,
            full_paths,
            support_mode="full_score_sensitivity",
            chunk_size=config.chunk_size,
        )
        graph = attach_re2g_support(graph, full_re2g, support_mode="full_score_sensitivity")
        graph = finalize_direct_flags(graph)
        record_stage("attach_full_score_re2g", t0, full_re2g_matches=len(full_re2g))
    else:
        full_re2g = pd.DataFrame(
            columns=[
                "denominator_row_id",
                "dataset_id",
                "query_id",
                "pair_id",
                "gene_id",
                "gene_symbol",
                "label_status",
                "support_mode",
                "file_accession",
                "evidence_chrom",
                "evidence_start",
                "evidence_end",
                "evidence_score",
            ]
        )
        skip_reason = (
            "primary_direct_gate_passed"
            if preliminary_gate["primary_direct_overlap_pass"]
            else f"full_score_policy_{config.full_score_re2g_policy}"
        )
        full_manifest = _skipped_full_score_manifest(full_paths, skip_reason)
        record_stage("skip_full_score_re2g", time.perf_counter(), reason=skip_reason)

    re2g_manifest = pd.concat([primary_manifest, full_manifest], ignore_index=True, sort=False)
    resource_manifest = _resource_manifest(nasser_manifest, contact_manifest, re2g_manifest)
    overlap_audit = build_overlap_audit(graph)
    source_audit = build_source_overlap_audit(graph)
    gate = build_gate_decision(graph, resource_manifest, config=config)

    graph.to_parquet(output / "v4_14_augmented_denominator_graph.parquet", index=False)
    graph.head(5000).to_csv(output / "v4_14_augmented_denominator_graph_preview.tsv", sep="\t", index=False)
    nasser_matches.to_parquet(output / "v4_14_nasser_pair_matches.parquet", index=False)
    contact_matches.to_parquet(output / "v4_14_encode_contact_pair_matches.parquet", index=False)
    primary_re2g.to_parquet(output / "v4_14_primary_re2g_pair_matches.parquet", index=False)
    full_re2g.to_parquet(output / "v4_14_full_score_re2g_pair_matches.parquet", index=False)
    promoters.to_csv(output / "v4_14_gene_promoter_registry.tsv", sep="\t", index=False)
    overlap_audit.to_csv(output / "v4_14_stratum_overlap_summary.tsv", sep="\t", index=False)
    source_audit.to_csv(output / "v4_14_source_overlap_audit.tsv", sep="\t", index=False)
    resource_manifest.to_csv(output / "v4_14_resource_manifest.tsv", sep="\t", index=False)
    _write_json(output / "v4_14_direct_supported_gate.json", gate)
    _write_report(output, gate, overlap_audit, source_audit, resource_manifest)

    input_paths = [
        config.v413_output_dir / "v4_13_distal_label_registry.parquet",
        *[
            config.nasser_root / context / "EnhancerPredictionsFull.txt"
            for context in config.nasser_contexts
            if (config.nasser_root / context / "EnhancerPredictionsFull.txt").exists()
        ],
        *sorted(config.encode_contact_dir.glob("*")),
        *_re2g_files(config.re2g_dir, tier="primary"),
        *_re2g_files(config.re2g_dir, tier="full_score"),
    ]
    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_14_denominator_direct_evidence_overlap",
                "primary_direct": "thresholded_re2g_plus_contact",
                "full_score_re2g": "sensitivity_only",
                "nasser_contexts": list(config.nasser_contexts),
                "promoter_window_bp": config.promoter_window_bp,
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
        for script in sorted(source_script_dir.glob("run_v4_14_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return gate
