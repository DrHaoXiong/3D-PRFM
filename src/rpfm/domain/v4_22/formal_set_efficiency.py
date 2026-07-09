from __future__ import annotations

import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rpfm.domain.v4_18.query_artifact_validation import build_strata
from rpfm.domain.v4_20.decomposition_gate import (
    V420DecompositionGateConfig,
    _json_safe,
    _write_json,
    read_scores,
)
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.22.0"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_22_formal_set_efficiency_20260701"
)
DEFAULT_V417_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630"
)
DEFAULT_V419_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260701"
)
DEFAULT_V421_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_21_matched_coverage_selective_gate_20260701"
)

BASELINE_METHOD = "M2_baseline"
RESIDUAL_METHOD = "V417_pair_residual"
PERMUTED_CONTROL = "permuted_residual_control"

METHODS = {
    BASELINE_METHOD: {
        "score_col": "M2_s0_score",
        "prob_col": "M2_calibrated_probability",
        "role": "baseline",
    },
    RESIDUAL_METHOD: {
        "score_col": "M3_residual_score",
        "prob_col": "M3_calibrated_probability",
        "role": "primary",
    },
    PERMUTED_CONTROL: {
        "score_col": "permuted_residual_score",
        "prob_col": "permuted_residual_probability",
        "role": "negative_control",
    },
}

PRIMARY_STRATA = (
    "clean_external_eval",
    "strict_heldout_eval",
    "direct_supported_distal_ge_50kb",
    "abc_missing_contact_covered",
)


@dataclass(frozen=True)
class V422FormalSetEfficiencyConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v417_output_dir: Path = DEFAULT_V417_DIR
    v419_output_dir: Path = DEFAULT_V419_DIR
    v421_output_dir: Path = DEFAULT_V421_DIR
    random_seed: int = 20260701
    bootstrap_replicates: int = 200
    coverage_grid_min: float = 0.50
    coverage_grid_max: float = 0.99
    coverage_grid_step: float = 0.01
    matched_coverage_tolerance: float = 0.015
    min_query_count: int = 30
    min_set_size_reduction: float = 0.05
    min_top1_delta: float = 0.01
    ci_alpha: float = 0.05
    retention_fractions: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50, 0.80)
    useful_set_fraction: float = 0.50
    useful_set_max_size: int = 5


def add_permuted_residual_controls(
    scores: pd.DataFrame,
    config: V422FormalSetEfficiencyConfig,
) -> pd.DataFrame:
    out = scores.copy()
    rng = np.random.default_rng(config.random_seed)
    out["permuted_residual_probability"] = out["M2_calibrated_probability"].astype(float)
    out["permuted_residual_score"] = out["M2_s0_score"].astype(float)
    role_keys = out["is_development_train"].astype(bool).map({True: "development", False: "evaluation"})
    for _, index in role_keys.groupby(role_keys).groups.items():
        idx = np.asarray(list(index), dtype=int)
        prob_delta = (
            out.iloc[idx]["M3_calibrated_probability"].to_numpy(float)
            - out.iloc[idx]["M2_calibrated_probability"].to_numpy(float)
        )
        score_delta = (
            out.iloc[idx]["M3_residual_score"].to_numpy(float)
            - out.iloc[idx]["M2_s0_score"].to_numpy(float)
        )
        out.iloc[idx, out.columns.get_loc("permuted_residual_probability")] = np.clip(
            out.iloc[idx]["M2_calibrated_probability"].to_numpy(float)
            + rng.permutation(prob_delta),
            0.0,
            1.0,
        )
        out.iloc[idx, out.columns.get_loc("permuted_residual_score")] = (
            out.iloc[idx]["M2_s0_score"].to_numpy(float) + rng.permutation(score_delta)
        )
    return out


def _coverage_grid(config: V422FormalSetEfficiencyConfig) -> tuple[float, ...]:
    values = np.arange(
        config.coverage_grid_min,
        config.coverage_grid_max + config.coverage_grid_step / 2,
        config.coverage_grid_step,
    )
    merged = sorted({round(float(value), 4) for value in values} | {0.80, 0.90, 0.95})
    return tuple(value for value in merged if 0 < value < 1)


def _valid_groups(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    groups: list[tuple[str, pd.DataFrame]] = []
    for query_id, group in frame.groupby("query_id", sort=False):
        if group["label_value"].max() < 1 or group["label_value"].min() > 0:
            continue
        groups.append((str(query_id), group))
    return groups


def _query_conformal_threshold(calibration: pd.DataFrame, prob_col: str, target: float) -> float:
    records = _query_probability_records(calibration, prob_col)
    positive_max = [
        float(values.max()) for values in records["positive_probabilities"] if len(values) > 0
    ]
    return _query_conformal_threshold_from_positive_max(positive_max, target)


def _query_conformal_threshold_from_positive_max(
    positive_max: list[float],
    target: float,
) -> float:
    if not positive_max:
        return math.nan
    nonconformity = 1.0 - np.asarray(positive_max, dtype=float)
    q_level = min(1.0, math.ceil((len(nonconformity) + 1) * target) / len(nonconformity))
    return 1.0 - float(np.quantile(nonconformity, q_level, method="higher"))


def _query_probability_records(frame: pd.DataFrame, prob_col: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for query_id, group in _valid_groups(frame):
        probabilities = pd.to_numeric(group[prob_col], errors="coerce").fillna(-np.inf).to_numpy(float)
        labels = group["label_value"].to_numpy(int)
        rows.append(
            {
                "query_id": query_id,
                "candidate_count": int(len(group)),
                "probabilities": probabilities,
                "positive_probabilities": probabilities[labels == 1],
            }
        )
    return pd.DataFrame(rows)


def _set_table_from_probability_records(
    records: pd.DataFrame,
    threshold: float,
    config: V422FormalSetEfficiencyConfig,
) -> pd.DataFrame:
    if records.empty:
        return pd.DataFrame(
            columns=["query_id", "candidate_count", "set_size", "covered", "empty_set", "large_set"]
        )
    rows: list[dict[str, Any]] = []
    for row in records.itertuples(index=False):
        probabilities = row.probabilities
        positive_probabilities = row.positive_probabilities
        set_size = int(np.sum(probabilities >= threshold))
        useful_limit = min(
            config.useful_set_max_size,
            max(1, math.ceil(config.useful_set_fraction * int(row.candidate_count))),
        )
        rows.append(
            {
                "query_id": row.query_id,
                "candidate_count": int(row.candidate_count),
                "set_size": set_size,
                "covered": bool(np.any(positive_probabilities >= threshold)),
                "empty_set": bool(set_size == 0),
                "large_set": bool(set_size > useful_limit),
            }
        )
    return pd.DataFrame(rows)


def _query_set_table(
    frame: pd.DataFrame,
    prob_col: str,
    threshold: float,
    config: V422FormalSetEfficiencyConfig,
) -> pd.DataFrame:
    return _set_table_from_probability_records(
        _query_probability_records(frame, prob_col),
        threshold,
        config,
    )


def _summarize_set_query_table(table: pd.DataFrame) -> dict[str, float | int]:
    if table.empty:
        return {
            "query_count": 0,
            "empirical_query_coverage": math.nan,
            "mean_set_size": math.nan,
            "median_set_size": math.nan,
            "mean_set_fraction": math.nan,
            "empty_set_fraction": math.nan,
            "large_set_fraction": math.nan,
        }
    return {
        "query_count": int(len(table)),
        "empirical_query_coverage": float(table["covered"].mean()),
        "mean_set_size": float(table["set_size"].mean()),
        "median_set_size": float(table["set_size"].median()),
        "mean_set_fraction": float((table["set_size"] / table["candidate_count"]).mean()),
        "empty_set_fraction": float(table["empty_set"].mean()),
        "large_set_fraction": float(table["large_set"].mean()),
    }


def build_query_conformal_set_frontier(
    scores: pd.DataFrame,
    config: V422FormalSetEfficiencyConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    calibration = scores.loc[scores["is_development_train"]].copy()
    strata = build_strata(scores)
    targets = _coverage_grid(config)
    for method, columns in METHODS.items():
        prob_col = columns["prob_col"]
        if prob_col not in scores.columns:
            continue
        calibration_records = _query_probability_records(calibration, prob_col)
        positive_max = [
            float(values.max())
            for values in calibration_records["positive_probabilities"]
            if len(values) > 0
        ]
        thresholds = {
            target: _query_conformal_threshold_from_positive_max(positive_max, target)
            for target in targets
        }
        stratum_records = {
            stratum: _query_probability_records(
                scores.loc[mask & ~scores["is_development_train"]].copy(),
                prob_col,
            )
            for stratum, mask in strata.items()
        }
        for target, threshold in thresholds.items():
            if not np.isfinite(threshold):
                continue
            for stratum, records in stratum_records.items():
                table = _set_table_from_probability_records(records, threshold, config)
                metrics = _summarize_set_query_table(table)
                if metrics["query_count"] == 0:
                    continue
                rows.append(
                    {
                        "method": method,
                        "method_role": columns["role"],
                        "probability_column": prob_col,
                        "nominal_target_coverage": target,
                        "threshold": threshold,
                        "stratum": stratum,
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def match_set_frontier(
    frontier: pd.DataFrame,
    config: V422FormalSetEfficiencyConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if frontier.empty:
        return pd.DataFrame(rows)
    for stratum, group in frontier.groupby("stratum", sort=False):
        baseline = group.loc[group["method"].eq(BASELINE_METHOD)].copy()
        if baseline.empty:
            continue
        for method, method_rows in group.loc[~group["method"].eq(BASELINE_METHOD)].groupby("method", sort=False):
            for _, method_row in method_rows.iterrows():
                candidate = baseline.copy()
                candidate["coverage_diff_abs"] = (
                    candidate["empirical_query_coverage"] - method_row["empirical_query_coverage"]
                ).abs()
                candidate = candidate.sort_values(
                    ["coverage_diff_abs", "mean_set_size", "nominal_target_coverage"],
                    ascending=[True, True, True],
                    kind="mergesort",
                )
                best = candidate.iloc[0]
                if best["coverage_diff_abs"] > config.matched_coverage_tolerance:
                    continue
                baseline_size = float(best["mean_set_size"])
                method_size = float(method_row["mean_set_size"])
                rows.append(
                    {
                        "stratum": stratum,
                        "comparison_method": method,
                        "comparison_role": METHODS[method]["role"],
                        "query_count": int(method_row["query_count"]),
                        "method_nominal_target": float(method_row["nominal_target_coverage"]),
                        "baseline_nominal_target": float(best["nominal_target_coverage"]),
                        "method_threshold": float(method_row["threshold"]),
                        "baseline_threshold": float(best["threshold"]),
                        "method_empirical_coverage": float(method_row["empirical_query_coverage"]),
                        "baseline_empirical_coverage": float(best["empirical_query_coverage"]),
                        "coverage_diff_abs": float(best["coverage_diff_abs"]),
                        "method_mean_set_size": method_size,
                        "baseline_mean_set_size": baseline_size,
                        "delta_mean_set_size": method_size - baseline_size,
                        "relative_set_size_reduction": (baseline_size - method_size) / baseline_size
                        if baseline_size > 0
                        else math.nan,
                        "method_large_set_fraction": float(method_row["large_set_fraction"]),
                        "baseline_large_set_fraction": float(best["large_set_fraction"]),
                    }
                )
    return pd.DataFrame(rows)


def select_set_efficiency_candidates(
    matched: pd.DataFrame,
    config: V422FormalSetEfficiencyConfig,
) -> pd.DataFrame:
    rows: list[pd.Series] = []
    if matched.empty:
        return pd.DataFrame(rows)
    for keys, group in matched.groupby(["stratum", "comparison_method"], sort=False):
        stratum, _ = keys
        eligible = group.loc[
            group["query_count"].ge(config.min_query_count)
            & group["method_empirical_coverage"].ge(0.80)
            & group["baseline_empirical_coverage"].ge(0.80)
        ].copy()
        if eligible.empty:
            continue
        best = eligible.sort_values(
            ["relative_set_size_reduction", "method_empirical_coverage"],
            ascending=[False, False],
            kind="mergesort",
        ).iloc[0]
        best = best.copy()
        best["is_primary_stratum"] = stratum in PRIMARY_STRATA
        best["observed_set_efficiency_pass"] = bool(
            stratum in PRIMARY_STRATA
            and best["relative_set_size_reduction"] >= config.min_set_size_reduction
            and best["coverage_diff_abs"] <= config.matched_coverage_tolerance
        )
        rows.append(best)
    return pd.DataFrame(rows).reset_index(drop=True) if rows else pd.DataFrame()


def _bootstrap_ci(values: list[float], alpha: float) -> tuple[float, float]:
    clean = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if clean.size == 0:
        return math.nan, math.nan
    return (
        float(np.quantile(clean, alpha / 2)),
        float(np.quantile(clean, 1.0 - alpha / 2)),
    )


def bootstrap_set_efficiency(
    scores: pd.DataFrame,
    candidates: pd.DataFrame,
    config: V422FormalSetEfficiencyConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if candidates.empty:
        return pd.DataFrame(rows)
    strata = build_strata(scores)
    rng = np.random.default_rng(config.random_seed + 17)
    record_cache: dict[tuple[str, str], pd.DataFrame] = {}
    table_cache: dict[tuple[str, str, float], pd.DataFrame] = {}

    def cached_set_table(stratum_name: str, method_name: str, threshold: float) -> pd.DataFrame:
        table_key = (stratum_name, method_name, float(threshold))
        if table_key in table_cache:
            return table_cache[table_key]
        record_key = (stratum_name, method_name)
        if record_key not in record_cache:
            eval_subset = scores.loc[
                strata[stratum_name] & ~scores["is_development_train"]
            ].copy()
            record_cache[record_key] = _query_probability_records(
                eval_subset,
                METHODS[method_name]["prob_col"],
            )
        table_cache[table_key] = _set_table_from_probability_records(
            record_cache[record_key],
            threshold,
            config,
        )
        return table_cache[table_key]

    for _, candidate in candidates.iterrows():
        stratum = str(candidate["stratum"])
        method = str(candidate["comparison_method"])
        method_table = cached_set_table(
            stratum,
            method,
            float(candidate["method_threshold"]),
        ).set_index("query_id")
        baseline_table = cached_set_table(
            stratum,
            BASELINE_METHOD,
            float(candidate["baseline_threshold"]),
        ).set_index("query_id")
        common = method_table.join(baseline_table, lsuffix="_method", rsuffix="_baseline", how="inner")
        if common.empty:
            continue
        index = np.arange(len(common))
        delta_sizes: list[float] = []
        relative_reductions: list[float] = []
        coverage_deltas: list[float] = []
        for _ in range(config.bootstrap_replicates):
            sample = common.iloc[rng.choice(index, size=len(index), replace=True)]
            method_size = float(sample["set_size_method"].mean())
            baseline_size = float(sample["set_size_baseline"].mean())
            delta_sizes.append(method_size - baseline_size)
            relative_reductions.append(
                (baseline_size - method_size) / baseline_size if baseline_size > 0 else math.nan
            )
            coverage_deltas.append(float(sample["covered_method"].mean() - sample["covered_baseline"].mean()))
        delta_low, delta_high = _bootstrap_ci(delta_sizes, config.ci_alpha)
        reduction_low, reduction_high = _bootstrap_ci(relative_reductions, config.ci_alpha)
        coverage_low, coverage_high = _bootstrap_ci(coverage_deltas, config.ci_alpha)
        rows.append(
            {
                **candidate.to_dict(),
                "bootstrap_replicates": config.bootstrap_replicates,
                "delta_mean_set_size_ci_low": delta_low,
                "delta_mean_set_size_ci_high": delta_high,
                "relative_set_size_reduction_ci_low": reduction_low,
                "relative_set_size_reduction_ci_high": reduction_high,
                "delta_coverage_ci_low": coverage_low,
                "delta_coverage_ci_high": coverage_high,
                "bootstrap_set_efficiency_pass": bool(
                    str(candidate["comparison_method"]) == RESIDUAL_METHOD
                    and bool(candidate["observed_set_efficiency_pass"])
                    and reduction_low > 0
                    and delta_high < 0
                ),
            }
        )
    return pd.DataFrame(rows)


def _rank_query_table(frame: pd.DataFrame, method: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    score_col = METHODS[method]["score_col"]
    prob_col = METHODS[method]["prob_col"]
    for query_id, group in _valid_groups(frame):
        ordered = group.sort_values(score_col, ascending=False, kind="mergesort").reset_index(drop=True)
        labels = ordered["label_value"].to_numpy(int)
        ranks = np.flatnonzero(labels == 1) + 1
        probs = pd.to_numeric(ordered[prob_col], errors="coerce").fillna(0.0).to_numpy(float)
        rows.append(
            {
                "query_id": query_id,
                "top_is_positive": bool(labels[0] == 1),
                "best_positive_rank": int(ranks.min()) if ranks.size else -1,
                "top_probability": float(probs[0]) if probs.size else math.nan,
                "probability_gap": float(probs[0] - probs[1]) if probs.size > 1 else float(probs[0]),
                "candidate_count": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def _selective_metrics(query: pd.DataFrame, selector: str, retention_fraction: float) -> dict[str, float | int]:
    if query.empty:
        return {
            "query_count": 0,
            "selected_query_count": 0,
            "top1_accuracy": math.nan,
            "selective_risk": math.nan,
            "top3_recall": math.nan,
            "mrr": math.nan,
        }
    selected_n = max(1, int(math.ceil(retention_fraction * len(query))))
    selected = query.sort_values(selector, ascending=False, kind="mergesort").head(selected_n)
    best_rank = pd.to_numeric(selected["best_positive_rank"], errors="coerce")
    top1 = selected["top_is_positive"].astype(bool)
    return {
        "query_count": int(len(query)),
        "selected_query_count": int(len(selected)),
        "top1_accuracy": float(top1.mean()),
        "selective_risk": float(1.0 - top1.mean()),
        "top3_recall": float(best_rank.le(3).mean()),
        "mrr": float((1.0 / best_rank.replace(0, np.nan)).mean()),
    }


def build_selective_frontier(scores: pd.DataFrame, config: V422FormalSetEfficiencyConfig) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    strata = build_strata(scores)
    for stratum, mask in strata.items():
        eval_frame = scores.loc[mask & ~scores["is_development_train"]].copy()
        if eval_frame.empty:
            continue
        for method in METHODS:
            query = _rank_query_table(eval_frame, method)
            if query.empty:
                continue
            for selector in ["top_probability", "probability_gap"]:
                for fraction in config.retention_fractions:
                    rows.append(
                        {
                            "stratum": stratum,
                            "method": method,
                            "method_role": METHODS[method]["role"],
                            "selector": selector,
                            "retention_fraction": float(fraction),
                            **_selective_metrics(query, selector, fraction),
                        }
                    )
    return pd.DataFrame(rows)


def match_selective_frontier(frontier: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if frontier.empty:
        return pd.DataFrame(rows)
    for keys, group in frontier.groupby(["stratum", "selector", "retention_fraction"], sort=False):
        stratum, selector, retention = keys
        baseline = group.loc[group["method"].eq(BASELINE_METHOD)]
        if baseline.empty:
            continue
        baseline_row = baseline.iloc[0]
        for _, method_row in group.loc[~group["method"].eq(BASELINE_METHOD)].iterrows():
            rows.append(
                {
                    "stratum": stratum,
                    "comparison_method": method_row["method"],
                    "comparison_role": method_row["method_role"],
                    "selector": selector,
                    "retention_fraction": float(retention),
                    "query_count": int(method_row["query_count"]),
                    "baseline_top1_accuracy": float(baseline_row["top1_accuracy"]),
                    "method_top1_accuracy": float(method_row["top1_accuracy"]),
                    "delta_top1_accuracy": float(method_row["top1_accuracy"] - baseline_row["top1_accuracy"]),
                    "baseline_selective_risk": float(baseline_row["selective_risk"]),
                    "method_selective_risk": float(method_row["selective_risk"]),
                    "selective_risk_reduction": float(
                        baseline_row["selective_risk"] - method_row["selective_risk"]
                    ),
                    "baseline_top3_recall": float(baseline_row["top3_recall"]),
                    "method_top3_recall": float(method_row["top3_recall"]),
                    "delta_top3_recall": float(method_row["top3_recall"] - baseline_row["top3_recall"]),
                    "baseline_mrr": float(baseline_row["mrr"]),
                    "method_mrr": float(method_row["mrr"]),
                    "delta_mrr": float(method_row["mrr"] - baseline_row["mrr"]),
                }
            )
    return pd.DataFrame(rows)


def select_selective_candidates(
    matched: pd.DataFrame,
    config: V422FormalSetEfficiencyConfig,
) -> pd.DataFrame:
    rows: list[pd.Series] = []
    if matched.empty:
        return pd.DataFrame(rows)
    for keys, group in matched.groupby(["stratum", "comparison_method"], sort=False):
        stratum, _ = keys
        eligible = group.loc[
            group["query_count"].ge(config.min_query_count)
            & group["selector"].eq("top_probability")
            & group["retention_fraction"].lt(1.0)
        ].copy()
        if eligible.empty:
            continue
        best = eligible.sort_values(
            ["delta_top1_accuracy", "selective_risk_reduction", "retention_fraction"],
            ascending=[False, False, True],
            kind="mergesort",
        ).iloc[0]
        best = best.copy()
        best["is_primary_stratum"] = stratum in PRIMARY_STRATA
        best["observed_selective_pass"] = bool(
            stratum in PRIMARY_STRATA and best["delta_top1_accuracy"] >= config.min_top1_delta
        )
        rows.append(best)
    return pd.DataFrame(rows).reset_index(drop=True) if rows else pd.DataFrame()


def bootstrap_selective_reliability(
    scores: pd.DataFrame,
    candidates: pd.DataFrame,
    config: V422FormalSetEfficiencyConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if candidates.empty:
        return pd.DataFrame(rows)
    strata = build_strata(scores)
    rng = np.random.default_rng(config.random_seed + 31)
    query_cache: dict[tuple[str, str], pd.DataFrame] = {}

    def cached_rank_table(stratum_name: str, method_name: str) -> pd.DataFrame:
        key = (stratum_name, method_name)
        if key not in query_cache:
            eval_subset = scores.loc[
                strata[stratum_name] & ~scores["is_development_train"]
            ].copy()
            query_cache[key] = _rank_query_table(eval_subset, method_name)
        return query_cache[key]

    for _, candidate in candidates.iterrows():
        stratum = str(candidate["stratum"])
        method = str(candidate["comparison_method"])
        selector = str(candidate["selector"])
        retention = float(candidate["retention_fraction"])
        method_query = cached_rank_table(stratum, method).set_index("query_id")
        baseline_query = cached_rank_table(stratum, BASELINE_METHOD).set_index("query_id")
        common = method_query.join(baseline_query, lsuffix="_method", rsuffix="_baseline", how="inner")
        if common.empty:
            continue
        index = np.arange(len(common))
        deltas: list[float] = []
        risks: list[float] = []
        mrrs: list[float] = []
        for _ in range(config.bootstrap_replicates):
            sample = common.iloc[rng.choice(index, size=len(index), replace=True)].reset_index(drop=True)
            selected_n = max(1, int(math.ceil(retention * len(sample))))
            method_selected = sample.sort_values(
                f"{selector}_method", ascending=False, kind="mergesort"
            ).head(selected_n)
            baseline_selected = sample.sort_values(
                f"{selector}_baseline", ascending=False, kind="mergesort"
            ).head(selected_n)
            method_top1 = method_selected["top_is_positive_method"].astype(bool).mean()
            baseline_top1 = baseline_selected["top_is_positive_baseline"].astype(bool).mean()
            deltas.append(float(method_top1 - baseline_top1))
            risks.append(float((1.0 - baseline_top1) - (1.0 - method_top1)))
            method_rank = pd.to_numeric(method_selected["best_positive_rank_method"], errors="coerce")
            baseline_rank = pd.to_numeric(baseline_selected["best_positive_rank_baseline"], errors="coerce")
            mrrs.append(float((1.0 / method_rank).mean() - (1.0 / baseline_rank).mean()))
        delta_low, delta_high = _bootstrap_ci(deltas, config.ci_alpha)
        risk_low, risk_high = _bootstrap_ci(risks, config.ci_alpha)
        mrr_low, mrr_high = _bootstrap_ci(mrrs, config.ci_alpha)
        rows.append(
            {
                **candidate.to_dict(),
                "bootstrap_replicates": config.bootstrap_replicates,
                "delta_top1_accuracy_ci_low": delta_low,
                "delta_top1_accuracy_ci_high": delta_high,
                "selective_risk_reduction_ci_low": risk_low,
                "selective_risk_reduction_ci_high": risk_high,
                "delta_mrr_ci_low": mrr_low,
                "delta_mrr_ci_high": mrr_high,
                "bootstrap_selective_pass": bool(
                    str(candidate["comparison_method"]) == RESIDUAL_METHOD
                    and bool(candidate["observed_selective_pass"])
                    and delta_low > 0
                ),
            }
        )
    return pd.DataFrame(rows)


def _control_passes(set_bootstrap: pd.DataFrame, selective_bootstrap: pd.DataFrame) -> bool:
    control_set_pass = (
        not set_bootstrap.empty
        and {
            "comparison_method",
            "relative_set_size_reduction_ci_low",
            "delta_mean_set_size_ci_high",
        }.issubset(set_bootstrap.columns)
        and set_bootstrap.loc[
            set_bootstrap["comparison_method"].eq(PERMUTED_CONTROL)
            & set_bootstrap["relative_set_size_reduction_ci_low"].gt(0)
            & set_bootstrap["delta_mean_set_size_ci_high"].lt(0)
        ].shape[0]
        > 0
    )
    control_selective_pass = (
        not selective_bootstrap.empty
        and {"comparison_method", "delta_top1_accuracy_ci_low"}.issubset(selective_bootstrap.columns)
        and selective_bootstrap.loc[
            selective_bootstrap["comparison_method"].eq(PERMUTED_CONTROL)
            & selective_bootstrap["delta_top1_accuracy_ci_low"].gt(0)
        ].shape[0]
        > 0
    )
    return bool(control_set_pass or control_selective_pass)


def build_decision(
    set_bootstrap: pd.DataFrame,
    selective_bootstrap: pd.DataFrame,
    config: V422FormalSetEfficiencyConfig,
) -> dict[str, Any]:
    residual_set = set_bootstrap.loc[set_bootstrap["comparison_method"].eq(RESIDUAL_METHOD)].copy()
    residual_selective = selective_bootstrap.loc[
        selective_bootstrap["comparison_method"].eq(RESIDUAL_METHOD)
    ].copy()
    set_pass_strata = set(
        residual_set.loc[residual_set["bootstrap_set_efficiency_pass"], "stratum"].astype(str)
    ) if not residual_set.empty else set()
    selective_pass_strata = set(
        residual_selective.loc[
            residual_selective["bootstrap_selective_pass"], "stratum"
        ].astype(str)
    ) if not residual_selective.empty else set()
    same_stratum_support = bool(set_pass_strata.intersection(selective_pass_strata))
    controls_explain_gain = _control_passes(set_bootstrap, selective_bootstrap)
    if same_stratum_support and not controls_explain_gain:
        decision = "V4_22_GO_SET_EFFICIENCY_CLAIM_CANDIDATE"
        route = "prepare_external_validation_and_manuscript_level_checks"
    elif (set_pass_strata or selective_pass_strata) and not controls_explain_gain:
        decision = "V4_22_PARTIAL_GO_ABSTENTION_OR_SET_ONLY"
        route = "diagnostic_set_valued_framework"
    else:
        decision = "V4_22_NO_GO_BENCHMARK_FALSIFICATION_RESOURCE"
        route = "benchmark_falsification_resource"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": decision,
        "recommended_route": route,
        "set_efficiency_pass_strata": sorted(set_pass_strata),
        "selective_reliability_pass_strata": sorted(selective_pass_strata),
        "same_stratum_set_and_selective_support": same_stratum_support,
        "negative_controls_explain_gain": controls_explain_gain,
        "method_claim_candidate": decision == "V4_22_GO_SET_EFFICIENCY_CLAIM_CANDIDATE",
        "performance_claim_allowed": False,
        "gate_parameters": {
            "bootstrap_replicates": config.bootstrap_replicates,
            "ci_alpha": config.ci_alpha,
            "matched_coverage_tolerance": config.matched_coverage_tolerance,
            "min_set_size_reduction": config.min_set_size_reduction,
            "min_top1_delta": config.min_top1_delta,
            "retention_fractions": list(config.retention_fractions),
            "coverage_grid": list(_coverage_grid(config)),
        },
        "claim_boundary": [
            "V4.22 is a formal viability gate, not final manuscript evidence.",
            "Calibration uses query-level conformal nonconformity: 1 - max positive probability per calibration query.",
            "Bootstrap CIs are query-grouped over the assayed perturbation denominator.",
            "Performance claims remain forbidden until external validation and artifact controls are reviewed.",
        ],
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    set_bootstrap: pd.DataFrame,
    selective_bootstrap: pd.DataFrame,
    set_candidates: pd.DataFrame,
    selective_candidates: pd.DataFrame,
) -> None:
    report = f"""# V4.22 formal set-efficiency and abstention-reliability gate

Schema version: `{SCHEMA_VERSION}`

## Decision

`{decision["overall_decision"]}`

- Recommended route: `{decision["recommended_route"]}`
- Set-efficiency pass strata: `{decision["set_efficiency_pass_strata"]}`
- Selective-reliability pass strata: `{decision["selective_reliability_pass_strata"]}`
- Same-stratum support: `{decision["same_stratum_set_and_selective_support"]}`
- Negative controls explain gain: `{decision["negative_controls_explain_gain"]}`
- Method claim candidate: `{decision["method_claim_candidate"]}`
- Performance claim allowed: `{decision["performance_claim_allowed"]}`

## Bootstrap set-efficiency candidates

```text
{set_bootstrap.to_string(index=False) if len(set_bootstrap) else "No set-efficiency bootstrap rows."}
```

## Bootstrap selective-risk candidates

```text
{selective_bootstrap.to_string(index=False) if len(selective_bootstrap) else "No selective bootstrap rows."}
```

## Observed set candidates

```text
{set_candidates.to_string(index=False) if len(set_candidates) else "No observed set candidates."}
```

## Observed selective candidates

```text
{selective_candidates.to_string(index=False) if len(selective_candidates) else "No observed selective candidates."}
```
"""
    (output / "v4_22_formal_set_efficiency_report.md").write_text(report, encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_22_freeze_manifest.json"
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


def run_v4_22_formal_set_efficiency(
    config: V422FormalSetEfficiencyConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    scores = read_scores(
        V420DecompositionGateConfig(
            v417_output_dir=config.v417_output_dir,
            v419_output_dir=config.v419_output_dir,
        )
    )
    scores = add_permuted_residual_controls(scores, config)
    set_frontier = build_query_conformal_set_frontier(scores, config)
    matched_sets = match_set_frontier(set_frontier, config)
    set_candidates = select_set_efficiency_candidates(matched_sets, config)
    set_bootstrap = bootstrap_set_efficiency(scores, set_candidates, config)
    selective_frontier = build_selective_frontier(scores, config)
    matched_selective = match_selective_frontier(selective_frontier)
    selective_candidates = select_selective_candidates(matched_selective, config)
    selective_bootstrap = bootstrap_selective_reliability(scores, selective_candidates, config)
    decision = build_decision(set_bootstrap, selective_bootstrap, config)

    set_frontier.to_csv(output / "v4_22_query_conformal_set_frontier.tsv", sep="\t", index=False)
    matched_sets.to_csv(output / "v4_22_matched_set_efficiency.tsv", sep="\t", index=False)
    set_candidates.to_csv(output / "v4_22_set_efficiency_candidates.tsv", sep="\t", index=False)
    set_bootstrap.to_csv(output / "v4_22_set_efficiency_bootstrap.tsv", sep="\t", index=False)
    selective_frontier.to_csv(output / "v4_22_selective_risk_frontier.tsv", sep="\t", index=False)
    matched_selective.to_csv(output / "v4_22_matched_selective_risk.tsv", sep="\t", index=False)
    selective_candidates.to_csv(output / "v4_22_selective_risk_candidates.tsv", sep="\t", index=False)
    selective_bootstrap.to_csv(output / "v4_22_selective_risk_bootstrap.tsv", sep="\t", index=False)
    _write_json(output / "v4_22_gate_decision.json", decision)
    _write_report(output, decision, set_bootstrap, selective_bootstrap, set_candidates, selective_candidates)
    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_22_formal_set_efficiency",
                "trained_new_model": False,
                "bootstrap_replicates": config.bootstrap_replicates,
                "random_seed": config.random_seed,
            },
            input_paths=[
                config.v417_output_dir / "v4_17_calibrated_score_table.parquet",
                config.v419_output_dir / "v4_19_score_table.parquet",
                config.v421_output_dir / "v4_21_gate_decision.json",
            ],
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script_dir = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script_dir.exists():
        for script in sorted(source_script_dir.glob("run_v4_22_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return _json_safe(decision)
