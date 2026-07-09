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
from sklearn.metrics import average_precision_score

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.18.0"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_18_query_artifact_validation_20260701"
)
DEFAULT_V417_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630"
)
DEFAULT_STORAGE_ROOT = Path("/mnt/d/3D_RPFM/storage")

PRIMARY_STRATA = (
    "clean_external_eval",
    "strict_heldout_eval",
    "direct_supported_distal_ge_50kb",
    "heldout_direct_supported_distal_ge_50kb",
    "abc_missing_contact_covered",
)

METHODS = {
    "M2_baseline": "M2_s0_score",
    "M3_residual": "M3_residual_score",
    "artifact_control": "score_artifact_control",
    "no_source_count": "score_no_source_count",
    "source_count_only": "score_source_count_only",
    "no_re2g": "score_no_re2g",
    "no_contact": "score_no_contact",
}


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
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


@dataclass(frozen=True)
class V418QueryArtifactValidationConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v417_output_dir: Path = DEFAULT_V417_DIR
    storage_root: Path = DEFAULT_STORAGE_ROOT
    random_seed: int = 20260701
    bootstrap_replicates: int = 500
    null_replicates: int = 300
    min_eval_queries: int = 50
    min_eval_positive_queries: int = 20
    min_eval_positive_pairs: int = 20
    min_eval_nonhit_pairs: int = 200
    query_metric_tolerance: float = 0.0


def read_v417_scores(config: V418QueryArtifactValidationConfig) -> pd.DataFrame:
    path = config.v417_output_dir / "v4_17_calibrated_score_table.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    scores = pd.read_parquet(path)
    required = {
        "dataset_id",
        "assay_context",
        "leakage_role",
        "query_id",
        "gene_id",
        "label_value",
        "label_status",
        "distance_to_tss",
        "distance_bin",
        "is_development_train",
        "is_clean_external_eval",
        "is_strict_heldout_eval",
        "primary_direct_supported",
        "contact_available",
        "primary_re2g_available",
        "abc_missing_contact_covered",
        "source_count_primary_direct",
        "candidate_gene_count",
        "encode_contact_file_count",
        "abc_available",
        "M2_s0_score",
        "M3_residual_score",
        "M3_residual_delta",
        "score_artifact_control",
        "score_no_source_count",
        "score_source_count_only",
        "score_no_re2g",
        "score_no_contact",
    }
    missing = sorted(required.difference(scores.columns))
    if missing:
        raise ValueError(f"V4.17 score table missing columns: {missing}")
    out = scores.loc[scores["label_status"].isin(["positive", "assayed_nonhit"])].copy()
    out["label_value"] = out["label_value"].astype(int)
    out["distance_to_tss"] = pd.to_numeric(out["distance_to_tss"], errors="coerce").abs()
    out = out.loc[out["distance_to_tss"].notna()].reset_index(drop=True)
    for column in [
        "is_development_train",
        "is_clean_external_eval",
        "is_strict_heldout_eval",
        "primary_direct_supported",
        "contact_available",
        "primary_re2g_available",
        "abc_missing_contact_covered",
        "abc_available",
    ]:
        out[column] = out[column].fillna(False).astype(bool)
    return out


def build_strata(scores: pd.DataFrame) -> dict[str, pd.Series]:
    direct = scores["primary_direct_supported"]
    distal = scores["distance_to_tss"].ge(50_000)
    strict = scores["is_strict_heldout_eval"]
    contact = scores["contact_available"]
    re2g = scores["primary_re2g_available"]
    return {
        "clean_external_eval": scores["is_clean_external_eval"],
        "strict_heldout_eval": strict,
        "direct_supported_distal_ge_50kb": direct & distal,
        "heldout_direct_supported_distal_ge_50kb": strict & direct & distal,
        "abc_missing_contact_covered": scores["abc_missing_contact_covered"],
        "contact_supported_distal_ge_50kb": contact & distal,
        "re2g_supported_distal_ge_50kb": re2g & distal,
        "contact_only_distal_ge_50kb": contact & ~re2g & distal,
        "re2g_only_distal_ge_50kb": re2g & ~contact & distal,
    }


def _query_metric_rows(frame: pd.DataFrame, score_col: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for query_id, group in frame.groupby("query_id", sort=False):
        labels = group["label_value"].to_numpy(int)
        if labels.max() < 1 or labels.min() > 0:
            continue
        order = np.argsort(-pd.to_numeric(group[score_col], errors="coerce").fillna(0.0).to_numpy(float))
        ordered_labels = labels[order]
        ranks = np.flatnonzero(ordered_labels == 1) + 1
        query_auprc = (
            float(average_precision_score(labels, group[score_col].to_numpy(float)))
            if labels.max() == 1 and labels.min() == 0
            else math.nan
        )
        rows.append(
            {
                "query_id": query_id,
                "candidate_count": int(len(group)),
                "positive_count": int(labels.sum()),
                "top1": float(ordered_labels[0] == 1),
                "top3": float(ordered_labels[: min(3, len(ordered_labels))].max() == 1),
                "mrr": float((1.0 / ranks).max()) if ranks.size else 0.0,
                "query_auprc": query_auprc,
            }
        )
    return pd.DataFrame(rows)


def _evaluable(subset: pd.DataFrame, config: V418QueryArtifactValidationConfig) -> bool:
    if subset.empty:
        return False
    positive_pairs = int(subset["label_value"].sum())
    nonhit_pairs = int((subset["label_value"] == 0).sum())
    positive_queries = int(subset.loc[subset["label_value"].eq(1), "query_id"].nunique())
    query_count = int(subset["query_id"].nunique())
    return (
        query_count >= config.min_eval_queries
        and positive_queries >= config.min_eval_positive_queries
        and positive_pairs >= config.min_eval_positive_pairs
        and nonhit_pairs >= config.min_eval_nonhit_pairs
    )


def query_metric_tables(
    scores: pd.DataFrame,
    config: V418QueryArtifactValidationConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    stratum_rows: list[dict[str, Any]] = []
    for stratum, mask in build_strata(scores).items():
        subset = scores.loc[mask].copy()
        positive_queries = int(subset.loc[subset["label_value"].eq(1), "query_id"].nunique())
        row = {
            "stratum": stratum,
            "pair_count": int(len(subset)),
            "query_count": int(subset["query_id"].nunique()) if not subset.empty else 0,
            "positive_pair_count": int(subset["label_value"].sum()) if not subset.empty else 0,
            "nonhit_pair_count": int((subset["label_value"] == 0).sum()) if not subset.empty else 0,
            "positive_query_count": positive_queries,
            "evaluable": _evaluable(subset, config),
        }
        stratum_rows.append(row)
        if not row["evaluable"]:
            continue
        per_method: dict[str, pd.DataFrame] = {}
        for method, score_col in METHODS.items():
            q = _query_metric_rows(subset, score_col)
            per_method[method] = q
            metric_rows.append(
                {
                    "stratum": stratum,
                    "method": method,
                    "score_column": score_col,
                    "query_count": int(len(q)),
                    "mean_top1": float(q["top1"].mean()) if len(q) else math.nan,
                    "mean_top3": float(q["top3"].mean()) if len(q) else math.nan,
                    "mean_mrr": float(q["mrr"].mean()) if len(q) else math.nan,
                    "mean_query_auprc": float(q["query_auprc"].mean()) if len(q) else math.nan,
                }
            )
        baseline = per_method["M2_baseline"].set_index("query_id")
        for method, q in per_method.items():
            if method == "M2_baseline":
                continue
            joined = q.set_index("query_id").join(
                baseline[["top1", "top3", "mrr", "query_auprc"]],
                how="inner",
                rsuffix="_baseline",
            )
            delta_rows.append(
                {
                    "stratum": stratum,
                    "comparison": f"{method}_minus_M2",
                    "query_count": int(len(joined)),
                    "delta_top1": float((joined["top1"] - joined["top1_baseline"]).mean()),
                    "delta_top3": float((joined["top3"] - joined["top3_baseline"]).mean()),
                    "delta_mrr": float((joined["mrr"] - joined["mrr_baseline"]).mean()),
                    "delta_query_auprc": float(
                        (joined["query_auprc"] - joined["query_auprc_baseline"]).mean()
                    ),
                }
            )
    return pd.DataFrame(metric_rows), pd.DataFrame(delta_rows), pd.DataFrame(stratum_rows)


def bootstrap_query_delta(scores: pd.DataFrame, config: V418QueryArtifactValidationConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed)
    rows: list[dict[str, Any]] = []
    for stratum, mask in build_strata(scores).items():
        if stratum not in PRIMARY_STRATA:
            continue
        subset = scores.loc[mask].copy()
        if not _evaluable(subset, config):
            continue
        base = _query_metric_rows(subset, "M2_s0_score").set_index("query_id")
        residual = _query_metric_rows(subset, "M3_residual_score").set_index("query_id")
        joined = residual.join(
            base[["top1", "top3", "mrr", "query_auprc"]],
            how="inner",
            rsuffix="_baseline",
        )
        queries = joined.index.to_numpy(dtype=object)
        if queries.size == 0:
            continue
        observed = {
            "delta_top1": float((joined["top1"] - joined["top1_baseline"]).mean()),
            "delta_top3": float((joined["top3"] - joined["top3_baseline"]).mean()),
            "delta_mrr": float((joined["mrr"] - joined["mrr_baseline"]).mean()),
            "delta_query_auprc": float((joined["query_auprc"] - joined["query_auprc_baseline"]).mean()),
        }
        boot: dict[str, list[float]] = {key: [] for key in observed}
        for _ in range(config.bootstrap_replicates):
            sampled = rng.choice(queries, size=queries.size, replace=True)
            sample = joined.loc[sampled]
            for key, value_col in {
                "delta_top1": "top1",
                "delta_top3": "top3",
                "delta_mrr": "mrr",
                "delta_query_auprc": "query_auprc",
            }.items():
                values = sample[value_col] - sample[f"{value_col}_baseline"]
                boot[key].append(float(values.mean()))
        row: dict[str, Any] = {
            "stratum": stratum,
            "comparison": "M3_residual_minus_M2",
            "bootstrap_replicates_requested": config.bootstrap_replicates,
            "bootstrap_replicates_used": config.bootstrap_replicates,
            **observed,
        }
        for key, values in boot.items():
            low, high = np.quantile(np.asarray(values), [0.025, 0.975])
            row[f"{key}_ci95_low"] = float(low)
            row[f"{key}_ci95_high"] = float(high)
        rows.append(row)
    return pd.DataFrame(rows)


def _query_fixed_permuted_score(scores: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    base = scores["M2_s0_score"].to_numpy(float)
    delta = pd.to_numeric(scores["M3_residual_delta"], errors="coerce").fillna(0.0).to_numpy(float)
    direct = scores["primary_direct_supported"].to_numpy(bool)
    permuted = np.zeros_like(delta)
    for _, index in scores.groupby("query_id", sort=False).groups.items():
        idx = np.asarray(list(index), dtype=int)
        direct_idx = idx[direct[idx]]
        if direct_idx.size > 1:
            permuted[direct_idx] = rng.permutation(delta[direct_idx])
        elif direct_idx.size == 1:
            permuted[direct_idx] = delta[direct_idx]
    return base + permuted


def _query_groups(frame: pd.DataFrame) -> list[np.ndarray]:
    return [np.asarray(list(index), dtype=int) for _, index in frame.groupby("query_id", sort=False).groups.items()]


def _fast_query_metric_means(
    labels: np.ndarray,
    scores: np.ndarray,
    groups: list[np.ndarray],
) -> dict[str, float]:
    top1: list[float] = []
    top3: list[float] = []
    mrr: list[float] = []
    query_auprc: list[float] = []
    for idx in groups:
        y = labels[idx]
        if y.max() < 1 or y.min() > 0:
            continue
        order = np.argsort(-scores[idx], kind="mergesort")
        ordered_labels = y[order]
        positive_ranks = np.flatnonzero(ordered_labels == 1) + 1
        top1.append(float(ordered_labels[0] == 1))
        top3.append(float(ordered_labels[: min(3, ordered_labels.size)].max() == 1))
        mrr.append(float((1.0 / positive_ranks).max()) if positive_ranks.size else 0.0)
        cumulative_positive = np.cumsum(ordered_labels)
        precision_at_positive = cumulative_positive[ordered_labels == 1] / positive_ranks
        query_auprc.append(float(precision_at_positive.mean()) if precision_at_positive.size else 0.0)
    if not top1:
        return {
            "delta_top1": math.nan,
            "delta_top3": math.nan,
            "delta_mrr": math.nan,
            "delta_query_auprc": math.nan,
        }
    return {
        "delta_top1": float(np.mean(top1)),
        "delta_top3": float(np.mean(top3)),
        "delta_mrr": float(np.mean(mrr)),
        "delta_query_auprc": float(np.mean(query_auprc)),
    }


def _permute_delta_within_query_groups(
    delta: np.ndarray,
    direct: np.ndarray,
    groups: list[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    permuted = np.zeros_like(delta)
    for idx in groups:
        direct_idx = idx[direct[idx]]
        if direct_idx.size > 1:
            permuted[direct_idx] = rng.permutation(delta[direct_idx])
        elif direct_idx.size == 1:
            permuted[direct_idx] = delta[direct_idx]
    return permuted


def query_fixed_null_controls(scores: pd.DataFrame, config: V418QueryArtifactValidationConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed + 101)
    strata = build_strata(scores)
    observed_delta = query_metric_tables(scores, config)[1]
    observed = observed_delta.loc[
        observed_delta["comparison"].eq("M3_residual_minus_M2")
    ].set_index("stratum")
    rows: list[dict[str, Any]] = []
    for stratum, mask in strata.items():
        if stratum not in observed.index:
            continue
        subset = scores.loc[mask].copy().reset_index(drop=True)
        if not _evaluable(subset, config):
            continue
        labels = subset["label_value"].to_numpy(int)
        base_score = subset["M2_s0_score"].to_numpy(float)
        delta = pd.to_numeric(subset["M3_residual_delta"], errors="coerce").fillna(0.0).to_numpy(float)
        direct = subset["primary_direct_supported"].to_numpy(bool)
        groups = _query_groups(subset)
        base_means = _fast_query_metric_means(labels, base_score, groups)
        null_values: dict[str, list[float]] = {
            "delta_top1": [],
            "delta_top3": [],
            "delta_mrr": [],
            "delta_query_auprc": [],
        }
        for rep in range(config.null_replicates):
            null_score = base_score + _permute_delta_within_query_groups(delta, direct, groups, rng)
            null_means = _fast_query_metric_means(labels, null_score, groups)
            for metric in null_values:
                if np.isfinite(null_means[metric]) and np.isfinite(base_means[metric]):
                    null_values[metric].append(float(null_means[metric] - base_means[metric]))
        for metric, values in null_values.items():
            arr = np.asarray(values, dtype=float)
            obs = float(observed.loc[stratum, metric])
            low, high = np.quantile(arr, [0.025, 0.975]) if arr.size else (math.nan, math.nan)
            rows.append(
                {
                    "stratum": stratum,
                    "null_name": "query_fixed_direct_delta_permutation",
                    "metric": metric,
                    "observed_delta": obs,
                    "null_replicates_used": int(arr.size),
                    "null_mean": float(arr.mean()) if arr.size else math.nan,
                    "null_ci95_low": float(low),
                    "null_ci95_high": float(high),
                    "empirical_p_better_or_equal": (
                        float((1 + np.sum(arr >= obs)) / (arr.size + 1)) if arr.size else math.nan
                    ),
                    "observed_exceeds_null_ci95_high": bool(obs > high) if arr.size else False,
                }
            )
    return pd.DataFrame(rows)


def external_validation_registry(scores: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_cols = ["dataset_id", "assay_context", "leakage_role"]
    for keys, group in scores.groupby(group_cols, dropna=False, sort=True):
        dataset_id, assay_context, leakage_role = keys
        positives = int(group["label_value"].sum())
        nonhits = int((group["label_value"] == 0).sum())
        strict = bool(group["is_strict_heldout_eval"].any())
        clean = bool(group["is_clean_external_eval"].any())
        development = bool(group["is_development_train"].any())
        rows.append(
            {
                "dataset_id": dataset_id,
                "assay_context": assay_context,
                "leakage_role": leakage_role,
                "pair_count": int(len(group)),
                "query_count": int(group["query_id"].nunique()),
                "positive_pair_count": positives,
                "nonhit_pair_count": nonhits,
                "direct_supported_positive_pair_count": int(
                    group.loc[group["primary_direct_supported"], "label_value"].sum()
                ),
                "direct_supported_nonhit_pair_count": int(
                    ((group["label_value"] == 0) & group["primary_direct_supported"]).sum()
                ),
                "contact_supported_positive_pair_count": int(
                    group.loc[group["contact_available"], "label_value"].sum()
                ),
                "re2g_supported_positive_pair_count": int(
                    group.loc[group["primary_re2g_available"], "label_value"].sum()
                ),
                "is_development_train_any": development,
                "is_clean_external_eval_any": clean,
                "is_strict_heldout_eval_any": strict,
                "recommended_role": (
                    "strict_external_validation"
                    if strict
                    else "clean_external_validation"
                    if clean and not development
                    else "development_or_diagnostic"
                ),
            }
        )
    return pd.DataFrame(rows)


def cell_context_contact_audit(scores: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, group in scores.groupby(["assay_context", "dataset_id"], dropna=False, sort=True):
        assay_context, dataset_id = keys
        positives = int(group["label_value"].sum())
        nonhits = int((group["label_value"] == 0).sum())
        contact_positive = int(group.loc[group["contact_available"], "label_value"].sum())
        contact_nonhit = int(((group["label_value"] == 0) & group["contact_available"]).sum())
        rows.append(
            {
                "assay_context": assay_context,
                "dataset_id": dataset_id,
                "pair_count": int(len(group)),
                "query_count": int(group["query_id"].nunique()),
                "positive_pair_count": positives,
                "nonhit_pair_count": nonhits,
                "contact_supported_positive_pair_count": contact_positive,
                "contact_supported_nonhit_pair_count": contact_nonhit,
                "contact_positive_fraction": contact_positive / positives if positives else math.nan,
                "contact_nonhit_fraction": contact_nonhit / nonhits if nonhits else math.nan,
                "nasser_contact_positive_pair_count": int(
                    group.loc[group["nasser_hic_contact_available"], "label_value"].sum()
                    if "nasser_hic_contact_available" in group
                    else 0
                ),
                "encode_contact_positive_pair_count": int(
                    group.loc[group["encode_contact_available"], "label_value"].sum()
                    if "encode_contact_available" in group
                    else 0
                ),
                "primary_re2g_positive_pair_count": int(
                    group.loc[group["primary_re2g_available"], "label_value"].sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def gwas_case_study_readiness(config: V418QueryArtifactValidationConfig) -> pd.DataFrame:
    storage = config.storage_root
    checks = [
        (
            "fine_mapping_signal_contract",
            list(storage.glob("processed/**/finemap_signal_contract.parquet"))
            + list(storage.glob("processed/**/signal_alpha.parquet")),
            "required for signal-conditioned GWAS case studies",
        ),
        (
            "ld_reference_stability",
            list(storage.glob("processed/**/*ld*stability*.*"))
            + list(storage.glob("processed/**/*lambda_stability*.*")),
            "required before high-confidence GWAS calls",
        ),
        (
            "v4_17_frozen_residual_scores",
            [config.v417_output_dir / "v4_17_calibrated_score_table.parquet"],
            "available perturbation score artifact, not GWAS signal table",
        ),
        (
            "path_or_candidate_graph",
            list(storage.glob("processed/**/path_features.parquet"))
            + list(storage.glob("processed/**/*candidate*graph*.parquet")),
            "required to score GWAS variants against candidate genes",
        ),
        (
            "truth_or_case_gene_annotations",
            list(storage.glob("processed/**/*curated*gene*.*"))
            + list(storage.glob("processed/**/*known*gene*.*"))
            + list(storage.glob("validation/**/*gene*.*")),
            "required for non-anecdotal case-study validation",
        ),
    ]
    rows = []
    for requirement, paths, interpretation in checks:
        existing = [path for path in paths if path.exists()]
        rows.append(
            {
                "requirement": requirement,
                "available": bool(existing),
                "file_count": len(existing),
                "example_path": existing[0].as_posix() if existing else "",
                "interpretation": interpretation,
            }
        )
    return pd.DataFrame(rows)


def build_decision(
    query_delta: pd.DataFrame,
    bootstrap: pd.DataFrame,
    nulls: pd.DataFrame,
    external: pd.DataFrame,
    contact: pd.DataFrame,
    gwas: pd.DataFrame,
    config: V418QueryArtifactValidationConfig,
) -> dict[str, Any]:
    primary = bootstrap.loc[bootstrap["stratum"].isin(PRIMARY_STRATA)].copy()
    query_mrr_noninferior = bool(
        len(primary)
        and (primary["delta_mrr_ci95_low"] >= -config.query_metric_tolerance).all()
    )
    query_top3_noninferior = bool(
        len(primary)
        and (primary["delta_top3_ci95_low"] >= -config.query_metric_tolerance).all()
    )
    query_auprc_positive = bool(len(primary) and (primary["delta_query_auprc_ci95_low"] > 0).any())
    key_null = nulls.loc[
        nulls["stratum"].isin(["direct_supported_distal_ge_50kb", "abc_missing_contact_covered"])
        & nulls["metric"].isin(["delta_mrr", "delta_query_auprc"])
    ]
    query_fixed_null_pass = bool(len(key_null) and key_null["observed_exceeds_null_ci95_high"].all())
    strict_external_ready = bool(
        (
            external["recommended_role"].eq("strict_external_validation")
            & external["positive_pair_count"].ge(config.min_eval_positive_pairs)
            & external["nonhit_pair_count"].ge(config.min_eval_nonhit_pairs)
        ).any()
    )
    contact_ready = bool(contact["contact_supported_positive_pair_count"].ge(config.min_eval_positive_pairs).any())
    gwas_ready = bool(gwas.loc[gwas["requirement"].eq("fine_mapping_signal_contract"), "available"].any()) and bool(
        gwas.loc[gwas["requirement"].eq("path_or_candidate_graph"), "available"].any()
    )
    if query_mrr_noninferior and query_top3_noninferior and query_fixed_null_pass:
        overall = "V4_18_QUERY_LEVEL_AND_ARTIFACT_CONTROLS_PASS"
    elif query_auprc_positive and strict_external_ready:
        overall = "V4_18_PARTIAL_QUERY_LEVEL_SUPPORT_MORE_VALIDATION_NEEDED"
    else:
        overall = "V4_18_QUERY_LEVEL_LIMITATION_IDENTIFIED"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": overall,
        "query_mrr_noninferior_all_primary": query_mrr_noninferior,
        "query_top3_noninferior_all_primary": query_top3_noninferior,
        "query_auprc_positive_any_primary": query_auprc_positive,
        "query_fixed_artifact_null_pass": query_fixed_null_pass,
        "strict_external_validation_ready": strict_external_ready,
        "cell_context_contact_audit_ready": contact_ready,
        "gwas_case_study_inputs_ready": gwas_ready,
        "performance_claim_allowed": False,
        "claim_boundary": [
            "V4.18 is a validation/readiness scaffold; it does not retrain or tune the V4.17 model.",
            "Query-level ranking metrics are interpreted separately from pair-level AUPRC.",
            "Query-fixed residual permutation is a stricter artifact control than pair-level pooled AUPRC.",
            "External/contact/GWAS tables are readiness registries unless all required evidence is available.",
        ],
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    query_delta: pd.DataFrame,
    bootstrap: pd.DataFrame,
    nulls: pd.DataFrame,
    external: pd.DataFrame,
    contact: pd.DataFrame,
    gwas: pd.DataFrame,
) -> None:
    report = f"""# V4.18 query-level and artifact-resistant validation scaffold

Schema version: `{SCHEMA_VERSION}`

## Decision

`{decision["overall_decision"]}`

- Query MRR non-inferior across all primary strata: `{decision["query_mrr_noninferior_all_primary"]}`
- Query top-3 non-inferior across all primary strata: `{decision["query_top3_noninferior_all_primary"]}`
- Query AUPRC positive in at least one primary stratum: `{decision["query_auprc_positive_any_primary"]}`
- Query-fixed artifact null pass: `{decision["query_fixed_artifact_null_pass"]}`
- Strict external validation ready: `{decision["strict_external_validation_ready"]}`
- Cell-context contact audit ready: `{decision["cell_context_contact_audit_ready"]}`
- GWAS case-study inputs ready: `{decision["gwas_case_study_inputs_ready"]}`
- Performance claim allowed: `false`

## Query-level delta summary

```text
{query_delta.to_string(index=False) if len(query_delta) else "No query delta rows."}
```

## Query bootstrap CI

```text
{bootstrap.to_string(index=False) if len(bootstrap) else "No bootstrap rows."}
```

## Query-fixed null controls

```text
{nulls.to_string(index=False) if len(nulls) else "No null rows."}
```

## External perturbation validation registry

```text
{external.to_string(index=False) if len(external) else "No external registry rows."}
```

## Cell-context contact audit

```text
{contact.head(60).to_string(index=False) if len(contact) else "No contact audit rows."}
```

## GWAS case-study readiness

```text
{gwas.to_string(index=False) if len(gwas) else "No GWAS readiness rows."}
```
"""
    (output / "v4_18_query_artifact_validation_report.md").write_text(report, encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_18_freeze_manifest.json"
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


def run_v4_18_query_artifact_validation(
    config: V418QueryArtifactValidationConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    scores = read_v417_scores(config)
    query_metrics, query_delta, stratum_registry = query_metric_tables(scores, config)
    bootstrap = bootstrap_query_delta(scores, config)
    nulls = query_fixed_null_controls(scores, config)
    external = external_validation_registry(scores)
    contact = cell_context_contact_audit(scores)
    gwas = gwas_case_study_readiness(config)
    decision = build_decision(query_delta, bootstrap, nulls, external, contact, gwas, config)

    query_metrics.to_csv(output / "v4_18_query_metric_by_method.tsv", sep="\t", index=False)
    query_delta.to_csv(output / "v4_18_query_delta_summary.tsv", sep="\t", index=False)
    stratum_registry.to_csv(output / "v4_18_query_stratum_registry.tsv", sep="\t", index=False)
    bootstrap.to_csv(output / "v4_18_query_bootstrap_ci.tsv", sep="\t", index=False)
    nulls.to_csv(output / "v4_18_query_fixed_null_controls.tsv", sep="\t", index=False)
    external.to_csv(output / "v4_18_external_perturbation_validation_registry.tsv", sep="\t", index=False)
    contact.to_csv(output / "v4_18_cell_context_contact_audit.tsv", sep="\t", index=False)
    gwas.to_csv(output / "v4_18_gwas_case_study_readiness.tsv", sep="\t", index=False)
    _write_json(output / "v4_18_decision.json", decision)
    _write_report(output, decision, query_delta, bootstrap, nulls, external, contact, gwas)
    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_18_query_artifact_validation",
                "bootstrap_replicates": config.bootstrap_replicates,
                "null_replicates": config.null_replicates,
                "retrained_model": False,
                "heldout_used_for_training_or_tuning": False,
            },
            input_paths=[config.v417_output_dir / "v4_17_calibrated_score_table.parquet"],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script_dir = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script_dir.exists():
        for script in sorted(source_script_dir.glob("run_v4_18_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return decision
