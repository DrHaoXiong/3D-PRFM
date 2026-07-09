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


SCHEMA_VERSION = "4.21.0"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_21_matched_coverage_selective_gate_20260701"
)
DEFAULT_V417_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630"
)
DEFAULT_V419_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260701"
)
DEFAULT_V420_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_20_decomposition_gate_20260701"
)

METHODS = {
    "M2_baseline": {
        "score_col": "M2_s0_score",
        "prob_col": "M2_calibrated_probability",
    },
    "V417_pair_residual": {
        "score_col": "M3_residual_score",
        "prob_col": "M3_calibrated_probability",
    },
}

PRIMARY_STRATA = (
    "clean_external_eval",
    "strict_heldout_eval",
    "direct_supported_distal_ge_50kb",
    "abc_missing_contact_covered",
)


@dataclass(frozen=True)
class V421MatchedCoverageSelectiveGateConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v417_output_dir: Path = DEFAULT_V417_DIR
    v419_output_dir: Path = DEFAULT_V419_DIR
    v420_output_dir: Path = DEFAULT_V420_DIR
    coverage_grid_min: float = 0.50
    coverage_grid_max: float = 0.99
    coverage_grid_step: float = 0.01
    matched_coverage_tolerance: float = 0.015
    min_query_count: int = 30
    min_set_size_reduction: float = 0.05
    min_top1_delta: float = 0.01
    retention_fractions: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50, 0.80, 1.00)
    useful_set_fraction: float = 0.50
    useful_set_max_size: int = 5


def _coverage_grid(config: V421MatchedCoverageSelectiveGateConfig) -> tuple[float, ...]:
    values = np.arange(
        config.coverage_grid_min,
        config.coverage_grid_max + config.coverage_grid_step / 2,
        config.coverage_grid_step,
    )
    merged = sorted({round(float(value), 4) for value in values} | {0.80, 0.90, 0.95})
    return tuple(value for value in merged if 0 < value < 1)


def _conformal_threshold(calibration: pd.DataFrame, prob_col: str, target: float) -> float:
    positives = calibration.loc[calibration["label_value"].eq(1), prob_col].dropna().to_numpy(float)
    if positives.size == 0:
        return math.nan
    nonconformity = 1.0 - positives
    q_level = min(1.0, math.ceil((positives.size + 1) * target) / positives.size)
    threshold_nonconformity = float(np.quantile(nonconformity, q_level, method="higher"))
    return 1.0 - threshold_nonconformity


def _valid_query_groups(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    groups: list[tuple[str, pd.DataFrame]] = []
    for query_id, group in frame.groupby("query_id", sort=False):
        if group["label_value"].max() < 1 or group["label_value"].min() > 0:
            continue
        groups.append((str(query_id), group))
    return groups


def _set_metrics_for_threshold(
    frame: pd.DataFrame,
    prob_col: str,
    threshold: float,
    config: V421MatchedCoverageSelectiveGateConfig,
) -> dict[str, float | int]:
    rows: list[dict[str, Any]] = []
    for query_id, group in _valid_query_groups(frame):
        selected = group.loc[group[prob_col].ge(threshold)]
        useful_limit = min(
            config.useful_set_max_size,
            max(1, math.ceil(config.useful_set_fraction * len(group))),
        )
        rows.append(
            {
                "query_id": query_id,
                "candidate_count": int(len(group)),
                "set_size": int(len(selected)),
                "covered": bool(selected["label_value"].eq(1).any()) if len(selected) else False,
                "empty": len(selected) == 0,
                "large": len(selected) > useful_limit,
            }
        )
    query = pd.DataFrame(rows)
    if query.empty:
        return {
            "query_count": 0,
            "empirical_query_coverage": math.nan,
            "mean_set_size": math.nan,
            "median_set_size": math.nan,
            "mean_set_fraction": math.nan,
            "empty_abstention_fraction": math.nan,
            "large_set_fraction": math.nan,
        }
    return {
        "query_count": int(len(query)),
        "empirical_query_coverage": float(query["covered"].mean()),
        "mean_set_size": float(query["set_size"].mean()),
        "median_set_size": float(query["set_size"].median()),
        "mean_set_fraction": float((query["set_size"] / query["candidate_count"]).mean()),
        "empty_abstention_fraction": float(query["empty"].mean()),
        "large_set_fraction": float(query["large"].mean()),
    }


def build_set_coverage_frontier(
    scores: pd.DataFrame,
    config: V421MatchedCoverageSelectiveGateConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    calibration = scores.loc[scores["is_development_train"]].copy()
    strata = build_strata(scores)
    target_grid = _coverage_grid(config)
    for method, columns in METHODS.items():
        prob_col = columns["prob_col"]
        if prob_col not in scores.columns:
            continue
        for target in target_grid:
            threshold = _conformal_threshold(calibration, prob_col, target)
            if not np.isfinite(threshold):
                continue
            for stratum, mask in strata.items():
                eval_frame = scores.loc[mask & ~scores["is_development_train"]].copy()
                if eval_frame.empty:
                    continue
                metrics = _set_metrics_for_threshold(eval_frame, prob_col, threshold, config)
                if metrics["query_count"] == 0:
                    continue
                rows.append(
                    {
                        "method": method,
                        "probability_column": prob_col,
                        "nominal_target_coverage": target,
                        "threshold": threshold,
                        "stratum": stratum,
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def matched_coverage_set_efficiency(
    frontier: pd.DataFrame,
    config: V421MatchedCoverageSelectiveGateConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if frontier.empty:
        return pd.DataFrame(rows)
    for stratum, group in frontier.groupby("stratum", sort=False):
        baseline = group.loc[group["method"].eq("M2_baseline")].copy()
        residual = group.loc[group["method"].eq("V417_pair_residual")].copy()
        if baseline.empty or residual.empty:
            continue
        for _, residual_row in residual.iterrows():
            candidate = baseline.copy()
            candidate["coverage_diff_abs"] = (
                candidate["empirical_query_coverage"] - residual_row["empirical_query_coverage"]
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
            residual_size = float(residual_row["mean_set_size"])
            rows.append(
                {
                    "stratum": stratum,
                    "query_count": int(residual_row["query_count"]),
                    "residual_nominal_target": float(residual_row["nominal_target_coverage"]),
                    "baseline_nominal_target": float(best["nominal_target_coverage"]),
                    "residual_empirical_coverage": float(residual_row["empirical_query_coverage"]),
                    "baseline_empirical_coverage": float(best["empirical_query_coverage"]),
                    "coverage_diff_abs": float(best["coverage_diff_abs"]),
                    "residual_mean_set_size": residual_size,
                    "baseline_mean_set_size": baseline_size,
                    "delta_mean_set_size_residual_minus_baseline": residual_size - baseline_size,
                    "relative_set_size_reduction": (baseline_size - residual_size) / baseline_size
                    if baseline_size > 0
                    else math.nan,
                    "residual_median_set_size": float(residual_row["median_set_size"]),
                    "baseline_median_set_size": float(best["median_set_size"]),
                    "residual_empty_fraction": float(residual_row["empty_abstention_fraction"]),
                    "baseline_empty_fraction": float(best["empty_abstention_fraction"]),
                    "residual_large_set_fraction": float(residual_row["large_set_fraction"]),
                    "baseline_large_set_fraction": float(best["large_set_fraction"]),
                    "matched_coverage_pass": bool(best["coverage_diff_abs"] <= config.matched_coverage_tolerance),
                    "set_size_smaller": bool(residual_size < baseline_size),
                }
            )
    return pd.DataFrame(rows)


def summarize_matched_coverage(
    matched: pd.DataFrame,
    config: V421MatchedCoverageSelectiveGateConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if matched.empty:
        return pd.DataFrame(rows)
    primary = set(PRIMARY_STRATA)
    for stratum, group in matched.groupby("stratum", sort=False):
        eligible = group.loc[group["query_count"].ge(config.min_query_count)].copy()
        if eligible.empty:
            continue
        high_coverage = eligible.loc[eligible["residual_empirical_coverage"].ge(0.80)]
        gate_frame = high_coverage if not high_coverage.empty else eligible
        best = gate_frame.sort_values(
            ["relative_set_size_reduction", "residual_empirical_coverage"],
            ascending=[False, False],
            kind="mergesort",
        ).iloc[0]
        rows.append(
            {
                "stratum": stratum,
                "is_primary_stratum": stratum in primary,
                "matched_row_count": int(len(eligible)),
                "query_count_max": int(eligible["query_count"].max()),
                "fraction_residual_smaller": float(eligible["set_size_smaller"].mean()),
                "mean_relative_set_size_reduction": float(eligible["relative_set_size_reduction"].mean()),
                "best_relative_set_size_reduction": float(best["relative_set_size_reduction"]),
                "best_residual_empirical_coverage": float(best["residual_empirical_coverage"]),
                "best_baseline_empirical_coverage": float(best["baseline_empirical_coverage"]),
                "best_residual_mean_set_size": float(best["residual_mean_set_size"]),
                "best_baseline_mean_set_size": float(best["baseline_mean_set_size"]),
                "best_coverage_diff_abs": float(best["coverage_diff_abs"]),
                "set_efficiency_pass": bool(
                    stratum in primary
                    and best["residual_empirical_coverage"] >= 0.80
                    and best["relative_set_size_reduction"] >= config.min_set_size_reduction
                    and best["coverage_diff_abs"] <= config.matched_coverage_tolerance
                ),
            }
        )
    return pd.DataFrame(rows)


def _rank_for_group(group: pd.DataFrame, score_col: str, prob_col: str) -> dict[str, Any]:
    ordered = group.sort_values(score_col, ascending=False, kind="mergesort").reset_index(drop=True)
    labels = ordered["label_value"].to_numpy(int)
    positive_positions = np.flatnonzero(labels == 1) + 1
    probs = pd.to_numeric(ordered[prob_col], errors="coerce").fillna(0.0).to_numpy(float)
    top_prob = float(probs[0]) if len(probs) else math.nan
    second_prob = float(probs[1]) if len(probs) > 1 else 0.0
    return {
        "top_is_positive": bool(labels[0] == 1),
        "best_positive_rank": int(positive_positions.min()) if positive_positions.size else -1,
        "top_probability": top_prob,
        "probability_gap": top_prob - second_prob,
        "candidate_count": int(len(group)),
    }


def build_selective_risk_frontier(
    scores: pd.DataFrame,
    config: V421MatchedCoverageSelectiveGateConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    strata = build_strata(scores)
    selectors = {
        "top_probability": "top_probability",
        "probability_gap": "probability_gap",
    }
    for stratum, mask in strata.items():
        eval_frame = scores.loc[mask & ~scores["is_development_train"]].copy()
        if eval_frame.empty:
            continue
        for method, columns in METHODS.items():
            query_rows = []
            for query_id, group in _valid_query_groups(eval_frame):
                ranked = _rank_for_group(group, columns["score_col"], columns["prob_col"])
                query_rows.append({"query_id": query_id, **ranked})
            query = pd.DataFrame(query_rows)
            if query.empty:
                continue
            for selector_name, selector_col in selectors.items():
                ordered = query.sort_values(selector_col, ascending=False, kind="mergesort")
                for fraction in config.retention_fractions:
                    selected_n = max(1, int(math.ceil(fraction * len(ordered))))
                    selected = ordered.head(selected_n)
                    best_rank = pd.to_numeric(selected["best_positive_rank"], errors="coerce")
                    top1 = selected["top_is_positive"].astype(bool)
                    rows.append(
                        {
                            "stratum": stratum,
                            "method": method,
                            "selector": selector_name,
                            "retention_fraction": float(fraction),
                            "query_count": int(len(ordered)),
                            "selected_query_count": int(len(selected)),
                            "abstention_fraction": float(1.0 - len(selected) / len(ordered)),
                            "top1_accuracy": float(top1.mean()),
                            "selective_risk": float(1.0 - top1.mean()),
                            "top3_recall": float(best_rank.le(3).mean()),
                            "mrr": float((1.0 / best_rank.replace(0, np.nan)).mean()),
                            "mean_candidate_count": float(selected["candidate_count"].mean()),
                            "mean_top_probability": float(selected["top_probability"].mean()),
                            "mean_probability_gap": float(selected["probability_gap"].mean()),
                        }
                    )
    return pd.DataFrame(rows)


def matched_abstention_reliability(frontier: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if frontier.empty:
        return pd.DataFrame(rows)
    for keys, group in frontier.groupby(["stratum", "selector", "retention_fraction"], sort=False):
        stratum, selector, retention = keys
        pivot = group.set_index("method")
        if {"M2_baseline", "V417_pair_residual"}.issubset(pivot.index):
            baseline = pivot.loc["M2_baseline"]
            residual = pivot.loc["V417_pair_residual"]
            rows.append(
                {
                    "stratum": stratum,
                    "selector": selector,
                    "retention_fraction": float(retention),
                    "query_count": int(residual["query_count"]),
                    "baseline_top1_accuracy": float(baseline["top1_accuracy"]),
                    "residual_top1_accuracy": float(residual["top1_accuracy"]),
                    "delta_top1_accuracy": float(residual["top1_accuracy"] - baseline["top1_accuracy"]),
                    "baseline_selective_risk": float(baseline["selective_risk"]),
                    "residual_selective_risk": float(residual["selective_risk"]),
                    "selective_risk_reduction": float(
                        baseline["selective_risk"] - residual["selective_risk"]
                    ),
                    "baseline_top3_recall": float(baseline["top3_recall"]),
                    "residual_top3_recall": float(residual["top3_recall"]),
                    "delta_top3_recall": float(residual["top3_recall"] - baseline["top3_recall"]),
                    "baseline_mrr": float(baseline["mrr"]),
                    "residual_mrr": float(residual["mrr"]),
                    "delta_mrr": float(residual["mrr"] - baseline["mrr"]),
                    "residual_more_reliable": bool(residual["top1_accuracy"] > baseline["top1_accuracy"]),
                }
            )
    return pd.DataFrame(rows)


def summarize_selective_risk(
    matched: pd.DataFrame,
    config: V421MatchedCoverageSelectiveGateConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if matched.empty:
        return pd.DataFrame(rows)
    primary = set(PRIMARY_STRATA)
    for stratum, group in matched.groupby("stratum", sort=False):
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
        rows.append(
            {
                "stratum": stratum,
                "is_primary_stratum": stratum in primary,
                "matched_row_count": int(len(eligible)),
                "query_count_max": int(eligible["query_count"].max()),
                "fraction_residual_more_reliable": float(eligible["residual_more_reliable"].mean()),
                "best_retention_fraction": float(best["retention_fraction"]),
                "best_delta_top1_accuracy": float(best["delta_top1_accuracy"]),
                "best_selective_risk_reduction": float(best["selective_risk_reduction"]),
                "best_delta_top3_recall": float(best["delta_top3_recall"]),
                "best_delta_mrr": float(best["delta_mrr"]),
                "selective_reliability_pass": bool(
                    stratum in primary and best["delta_top1_accuracy"] >= config.min_top1_delta
                ),
            }
        )
    return pd.DataFrame(rows)


def build_decision(
    set_summary: pd.DataFrame,
    selective_summary: pd.DataFrame,
    config: V421MatchedCoverageSelectiveGateConfig,
) -> dict[str, Any]:
    set_pass = bool(
        not set_summary.empty
        and set_summary.loc[set_summary["set_efficiency_pass"], "is_primary_stratum"].fillna(False).any()
    )
    selective_pass = bool(
        not selective_summary.empty
        and selective_summary.loc[
            selective_summary["selective_reliability_pass"], "is_primary_stratum"
        ]
        .fillna(False)
        .any()
    )
    strict_set_pass = bool(
        not set_summary.empty
        and set_summary.loc[set_summary["stratum"].eq("strict_heldout_eval"), "set_efficiency_pass"]
        .fillna(False)
        .any()
    )
    strict_selective_pass = bool(
        not selective_summary.empty
        and selective_summary.loc[
            selective_summary["stratum"].eq("strict_heldout_eval"),
            "selective_reliability_pass",
        ]
        .fillna(False)
        .any()
    )
    set_pass_strata = set(
        set_summary.loc[set_summary["set_efficiency_pass"], "stratum"].astype(str)
    ) if not set_summary.empty else set()
    selective_pass_strata = set(
        selective_summary.loc[selective_summary["selective_reliability_pass"], "stratum"].astype(str)
    ) if not selective_summary.empty else set()
    same_stratum_support = bool(set_pass_strata.intersection(selective_pass_strata))
    if set_pass and selective_pass and same_stratum_support and (strict_set_pass or strict_selective_pass):
        decision = "V4_21_GO_FOR_FORMAL_SET_EFFICIENCY_EVALUATION"
        route = "formal_set_efficiency_evaluation_candidate"
    elif set_pass or selective_pass:
        decision = "V4_21_PARTIAL_GO_DIAGNOSTIC_OR_SET_VALUED_ONLY"
        route = "diagnostic_or_abstention_framework"
    else:
        decision = "V4_21_NO_GO_FOR_METHOD_PERFORMANCE_CLAIM"
        route = "benchmark_falsification_resource"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": decision,
        "recommended_route": route,
        "matched_coverage_set_efficiency_pass": set_pass,
        "matched_abstention_selective_reliability_pass": selective_pass,
        "same_stratum_set_and_selective_support": same_stratum_support,
        "set_efficiency_pass_strata": sorted(set_pass_strata),
        "selective_reliability_pass_strata": sorted(selective_pass_strata),
        "strict_heldout_set_efficiency_pass": strict_set_pass,
        "strict_heldout_selective_reliability_pass": strict_selective_pass,
        "method_claim_opportunity": decision == "V4_21_GO_FOR_FORMAL_SET_EFFICIENCY_EVALUATION",
        "performance_claim_allowed": False,
        "gate_parameters": {
            "matched_coverage_tolerance": config.matched_coverage_tolerance,
            "min_query_count": config.min_query_count,
            "min_set_size_reduction": config.min_set_size_reduction,
            "min_top1_delta": config.min_top1_delta,
            "retention_fractions": list(config.retention_fractions),
            "coverage_grid": list(_coverage_grid(config)),
        },
        "claim_boundary": [
            "V4.21 evaluates matched empirical coverage and matched retention; it does not train a new model.",
            "Set coverage is over the assayed perturbation denominator, not the full unassayed candidate universe.",
            "A method-performance claim requires smaller sets at matched coverage and more reliable retained assignments.",
            "Pair-level AUPRC is not sufficient for the V4.21 GO decision.",
            "A V4.21 GO only authorizes a formal evaluation sprint; it is not itself a manuscript-level claim.",
        ],
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    set_summary: pd.DataFrame,
    selective_summary: pd.DataFrame,
    matched_sets: pd.DataFrame,
    matched_selective: pd.DataFrame,
) -> None:
    report = f"""# V4.21 matched-coverage set efficiency and selective-risk gate

Schema version: `{SCHEMA_VERSION}`

## Decision

`{decision["overall_decision"]}`

- Recommended route: `{decision["recommended_route"]}`
- Matched-coverage set efficiency pass: `{decision["matched_coverage_set_efficiency_pass"]}`
- Matched-abstention selective reliability pass: `{decision["matched_abstention_selective_reliability_pass"]}`
- Same-stratum support: `{decision["same_stratum_set_and_selective_support"]}`
- Strict heldout set efficiency pass: `{decision["strict_heldout_set_efficiency_pass"]}`
- Strict heldout selective reliability pass: `{decision["strict_heldout_selective_reliability_pass"]}`
- Method claim opportunity: `{decision["method_claim_opportunity"]}`
- Performance claim allowed: `{decision["performance_claim_allowed"]}`

## Set efficiency summary

```text
{set_summary.to_string(index=False) if len(set_summary) else "No matched-coverage set summary rows."}
```

## Selective-risk summary

```text
{selective_summary.to_string(index=False) if len(selective_summary) else "No selective-risk summary rows."}
```

## Top matched-coverage rows

```text
{matched_sets.head(80).to_string(index=False) if len(matched_sets) else "No matched-coverage rows."}
```

## Top matched-abstention rows

```text
{matched_selective.head(80).to_string(index=False) if len(matched_selective) else "No matched selective-risk rows."}
```
"""
    (output / "v4_21_matched_coverage_selective_gate_report.md").write_text(
        report,
        encoding="utf-8",
    )


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_21_freeze_manifest.json"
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


def run_v4_21_matched_coverage_selective_gate(
    config: V421MatchedCoverageSelectiveGateConfig,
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
    set_frontier = build_set_coverage_frontier(scores, config)
    matched_sets = matched_coverage_set_efficiency(set_frontier, config)
    set_summary = summarize_matched_coverage(matched_sets, config)
    selective_frontier = build_selective_risk_frontier(scores, config)
    matched_selective = matched_abstention_reliability(selective_frontier)
    selective_summary = summarize_selective_risk(matched_selective, config)
    decision = build_decision(set_summary, selective_summary, config)

    set_frontier.to_csv(output / "v4_21_set_coverage_frontier.tsv", sep="\t", index=False)
    matched_sets.to_csv(output / "v4_21_matched_coverage_set_efficiency.tsv", sep="\t", index=False)
    set_summary.to_csv(output / "v4_21_matched_coverage_summary.tsv", sep="\t", index=False)
    selective_frontier.to_csv(output / "v4_21_selective_risk_frontier.tsv", sep="\t", index=False)
    matched_selective.to_csv(output / "v4_21_matched_abstention_reliability.tsv", sep="\t", index=False)
    selective_summary.to_csv(output / "v4_21_selective_risk_summary.tsv", sep="\t", index=False)
    _write_json(output / "v4_21_gate_decision.json", decision)
    _write_report(output, decision, set_summary, selective_summary, matched_sets, matched_selective)
    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_21_matched_coverage_selective_gate",
                "trained_new_model": False,
                "matched_coverage_tolerance": config.matched_coverage_tolerance,
                "min_query_count": config.min_query_count,
            },
            input_paths=[
                config.v417_output_dir / "v4_17_calibrated_score_table.parquet",
                config.v419_output_dir / "v4_19_score_table.parquet",
                config.v420_output_dir / "v4_20_decision.json",
            ],
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script_dir = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script_dir.exists():
        for script in sorted(source_script_dir.glob("run_v4_21_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return _json_safe(decision)
