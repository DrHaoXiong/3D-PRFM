#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss


DEFAULT_MODEL_ROOT = Path(
    "/mnt/d/3D_RPFM/storage/processed/models/fulco2019_nasser_k562_l2_v1_20260624"
)
DEFAULT_PHASE4B_ROOT = Path(
    "/mnt/d/3D_RPFM/storage/processed/phase4b/phase4b_domain_revision_20260624"
)
DEFAULT_VALIDATION_ROOT = Path(
    "/mnt/d/3D_RPFM/storage/processed/validation/gasperini2019_sealed_v1_20260624"
)
DEFAULT_FAILURE_ROOT = Path(
    "/mnt/d/3D_RPFM/storage/processed/failure_attribution/v1_phase4b_20260624"
)
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v2_feasibility/tiered_direct_sprint_20260625"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a short v2 feasibility sprint gate for tiered direct candidate ranking. "
            "This does not retrain or recalibrate v1; it audits whether existing direct-tier "
            "scores contain enough signal to justify v2 development."
        )
    )
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--phase4b-root", type=Path, default=DEFAULT_PHASE4B_ROOT)
    parser.add_argument("--validation-root", type=Path, default=DEFAULT_VALIDATION_ROOT)
    parser.add_argument("--failure-root", type=Path, default=DEFAULT_FAILURE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--random-seed", type=int, default=20260625)
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if pd.isna(value):
        return None
    raise TypeError(type(value).__name__)


def sigmoid(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    result = np.empty_like(arr, dtype=float)
    positive = arr >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-arr[positive]))
    exp_values = np.exp(arr[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)
    return result


def finite_auprc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores)
    labels = labels[valid]
    scores = scores[valid]
    if labels.size == 0 or labels.min() == labels.max():
        return math.nan
    return float(average_precision_score(labels, scores))


def finite_log_loss(labels: np.ndarray, probabilities: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    valid = np.isfinite(probabilities)
    labels = labels[valid]
    probabilities = probabilities[valid]
    if labels.size == 0 or labels.min() == labels.max():
        return math.nan
    clipped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    return float(log_loss(labels, clipped, labels=[0, 1]))


def query_softmax_scores(frame: pd.DataFrame, score_col: str) -> np.ndarray:
    result = pd.Series(np.nan, index=frame.index, dtype=float)
    values = pd.to_numeric(frame[score_col], errors="coerce")
    for _, index in frame.groupby("query_id", sort=False).groups.items():
        idx = list(index)
        raw = values.loc[idx].to_numpy(float)
        finite = np.isfinite(raw)
        if not finite.any():
            continue
        shifted = raw[finite] - np.max(raw[finite])
        probs = np.exp(shifted)
        probs = probs / probs.sum()
        block = np.zeros(len(idx), dtype=float)
        block[finite] = probs
        result.loc[idx] = block
    return result.to_numpy(float)


def metric_record(
    frame: pd.DataFrame,
    *,
    dataset: str,
    subset: str,
    scorer: str,
    score_col: str,
    probability_col: str | None = None,
) -> dict[str, Any]:
    labels = frame.label.to_numpy(int)
    scores = frame[score_col].to_numpy(float)
    probabilities = (
        frame[probability_col].to_numpy(float) if probability_col is not None else None
    )
    return {
        "dataset": dataset,
        "subset": subset,
        "scorer": scorer,
        "pair_count": int(len(frame)),
        "positive_pair_count": int(labels.sum()),
        "query_count": int(frame.query_id.nunique()),
        "positive_query_count": int(frame.groupby("query_id").label.max().sum()),
        "auprc": finite_auprc(labels, scores),
        "log_loss": (
            finite_log_loss(labels, probabilities)
            if probabilities is not None
            else math.nan
        ),
    }


def grouped_bootstrap_delta(
    frame: pd.DataFrame,
    *,
    left_col: str,
    right_col: str,
    metric: str,
    replicates: int,
    random_seed: int,
) -> tuple[float, float, float, int]:
    labels = frame.label.to_numpy(int)
    groups = frame.query_id.astype(str).unique()
    if groups.size == 0:
        return math.nan, math.nan, math.nan, 0
    group_indices = {
        group: np.flatnonzero(frame.query_id.astype(str).to_numpy() == group)
        for group in groups
    }
    left = frame[left_col].to_numpy(float)
    right = frame[right_col].to_numpy(float)
    if metric == "auprc":
        point = finite_auprc(labels, left) - finite_auprc(labels, right)
        metric_fn = finite_auprc
    elif metric == "log_loss":
        point = finite_log_loss(labels, left) - finite_log_loss(labels, right)
        metric_fn = finite_log_loss
    else:
        raise ValueError(f"unsupported metric: {metric}")
    rng = np.random.default_rng(random_seed)
    deltas: list[float] = []
    for _ in range(replicates):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        idx = np.concatenate([group_indices[group] for group in sampled])
        sampled_labels = labels[idx]
        if sampled_labels.size == 0 or sampled_labels.min() == sampled_labels.max():
            continue
        delta = metric_fn(sampled_labels, left[idx]) - metric_fn(sampled_labels, right[idx])
        if np.isfinite(delta):
            deltas.append(float(delta))
    if not deltas:
        return point, math.nan, math.nan, 0
    ci = np.quantile(np.asarray(deltas, dtype=float), [0.025, 0.975])
    return float(point), float(ci[0]), float(ci[1]), len(deltas)


def add_direct_flags(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    contact = (
        pd.to_numeric(result.get("contact_log1p", 0.0), errors="coerce")
        .fillna(0.0)
        .gt(0.0)
    )
    coverage = (
        pd.to_numeric(result.get("contact_coverage", 0.0), errors="coerce")
        .fillna(0.0)
        .gt(0.0)
    )
    abc = (
        pd.to_numeric(result.get("abc_score", 0.0), errors="coerce")
        .fillna(0.0)
        .gt(0.0)
    )
    for col in ("contact_supported", "abc_supported", "pchic_supported"):
        if col in result.columns:
            contact = contact | result[col].fillna(False).astype(bool)
    result["direct_tier"] = contact | coverage | abc
    return result


def prepare_fulco_oof(model_root: Path, phase4b_root: Path) -> pd.DataFrame:
    oof = pd.read_parquet(model_root / "oof_pair_predictions.parquet")
    full = pd.read_parquet(phase4b_root / "phase4b_model" / "scored_full_candidates.parquet")
    full = full.loc[full.label.notna()].copy()
    keys = ["query_id", "gene_id"]
    merged = full.drop(columns=["gene_score"], errors="ignore").merge(
        oof.loc[:, [*keys, "outer_fold", "gene_score"]],
        on=keys,
        how="inner",
        validate="one_to_one",
        suffixes=("", "_oof"),
    )
    merged["label"] = merged.label.astype(int)
    merged["model_score"] = merged.gene_score.astype(float)
    merged["model_probability"] = sigmoid(merged.model_score.to_numpy(float))
    merged["abc_probability"] = np.clip(
        pd.to_numeric(merged.abc_score, errors="coerce").fillna(0.0).to_numpy(float),
        1e-12,
        1.0 - 1e-12,
    )
    merged["distance_score"] = -pd.to_numeric(
        merged.distance_log1p, errors="coerce"
    ).fillna(np.inf)
    merged["degree_proxy_score"] = pd.to_numeric(
        merged.promoter_activity_quantile, errors="coerce"
    ).fillna(0.0)
    merged["assay_depth_proxy_score"] = pd.to_numeric(
        merged.contact_coverage, errors="coerce"
    ).fillna(0.0)
    return add_direct_flags(merged)


def prepare_gasperini(validation_root: Path) -> pd.DataFrame:
    data = pd.read_parquet(validation_root / "gasperini_scored_pairs.parquet")
    data["label"] = data.label.astype(int)
    data["model_score"] = data.model_score.astype(float)
    data["model_probability"] = np.clip(
        pd.to_numeric(data.model_probability, errors="coerce").to_numpy(float),
        1e-12,
        1.0 - 1e-12,
    )
    data["abc_probability"] = np.clip(
        pd.to_numeric(data.abc_probability, errors="coerce").to_numpy(float),
        1e-12,
        1.0 - 1e-12,
    )
    data["distance_score"] = -pd.to_numeric(
        data.distance_log1p, errors="coerce"
    ).fillna(np.inf)
    data["degree_proxy_score"] = pd.to_numeric(
        data.promoter_activity_quantile, errors="coerce"
    ).fillna(0.0)
    data["assay_depth_proxy_score"] = pd.to_numeric(
        data.contact_coverage, errors="coerce"
    ).fillna(0.0)
    return add_direct_flags(data)


def add_query_softmax_probabilities(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for col in ("model_score", "distance_score", "degree_proxy_score", "assay_depth_proxy_score"):
        result[f"{col}_query_probability"] = query_softmax_scores(result, col)
    result["abc_score_query_probability"] = query_softmax_scores(result, "abc_score")
    return result


def evaluate_task(
    frame: pd.DataFrame,
    *,
    dataset: str,
    replicates: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scored = add_query_softmax_probabilities(frame)
    metric_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    scorers = [
        ("model", "model_score", "model_probability"),
        ("abc", "abc_score", "abc_probability"),
        ("distance", "distance_score", None),
        ("degree_proxy", "degree_proxy_score", None),
        ("assay_depth_proxy", "assay_depth_proxy_score", None),
    ]
    for subset_name, subset in (
        ("full", scored),
        ("direct", scored.loc[scored.direct_tier].copy()),
    ):
        if subset.empty:
            continue
        for scorer, score_col, probability_col in scorers:
            metric_rows.append(
                metric_record(
                    subset,
                    dataset=dataset,
                    subset=subset_name,
                    scorer=scorer,
                    score_col=score_col,
                    probability_col=probability_col,
                )
            )
        counts = subset.groupby("query_id").size()
        positives = subset.groupby("query_id").label.max()
        candidate_rows.append(
            {
                "dataset": dataset,
                "subset": subset_name,
                "query_count": int(len(counts)),
                "positive_query_count": int(positives.sum()),
                "candidate_count_median": float(counts.median()),
                "candidate_count_p95": float(counts.quantile(0.95)),
                "candidate_count_p99": float(counts.quantile(0.99)),
                "candidate_count_max": int(counts.max()),
            }
        )
    direct = scored.loc[scored.direct_tier].copy()
    comparisons = [
        ("model_minus_abc", "model_score", "abc_score", "auprc"),
        ("model_minus_distance", "model_score", "distance_score", "auprc"),
        ("model_minus_degree_proxy", "model_score", "degree_proxy_score", "auprc"),
        (
            "model_minus_assay_depth_proxy",
            "model_score",
            "assay_depth_proxy_score",
            "auprc",
        ),
        ("model_minus_abc", "model_probability", "abc_probability", "log_loss"),
    ]
    for comparison, left_col, right_col, metric in comparisons:
        if direct.empty:
            point, low, high, valid = math.nan, math.nan, math.nan, 0
        else:
            point, low, high, valid = grouped_bootstrap_delta(
                direct,
                left_col=left_col,
                right_col=right_col,
                metric=metric,
                replicates=replicates,
                random_seed=random_seed + len(delta_rows),
            )
        delta_rows.append(
            {
                "dataset": dataset,
                "subset": "direct",
                "comparison": comparison,
                "metric": metric,
                "point_delta": point,
                "ci95_low": low,
                "ci95_high": high,
                "valid_bootstrap_replicates": valid,
                "bootstrap_group": "query_id",
            }
        )
    return pd.DataFrame(metric_rows), pd.DataFrame(delta_rows), pd.DataFrame(candidate_rows)


def summarize_gwas_candidate_universe(failure_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    path_graph = pd.read_parquet(failure_root / "path_graph_sensitivity_audit.parquet")
    variants = path_graph.loc[path_graph.record_type.eq("variant_graph")].copy()
    ablations = path_graph.loc[path_graph.record_type.eq("signal_source_ablation")].copy()
    rows: list[dict[str, Any]] = []
    for count_col, label in (
        ("candidate_gene_count", "global_union"),
        ("supported_candidate_count", "direct_supported"),
        ("distance_only_candidate_count", "distance_rescue"),
    ):
        values = pd.to_numeric(variants[count_col], errors="coerce").dropna()
        rows.append(
            {
                "dataset": "phase5_gwas_path_graph",
                "subset": label,
                "variant_count": int(len(values)),
                "candidate_count_median": float(values.median()),
                "candidate_count_p90": float(values.quantile(0.90)),
                "candidate_count_p95": float(values.quantile(0.95)),
                "candidate_count_p99": float(values.quantile(0.99)),
                "candidate_count_max": float(values.max()),
                "fraction_le_fulco_oof_p99_7": float(values.le(7).mean()),
                "fraction_le_fulco_full_p99_13": float(values.le(13).mean()),
            }
        )
    stability_rows: list[dict[str, Any]] = []
    for mode, group in ablations.groupby("ablation_mode", dropna=True):
        tv = pd.to_numeric(group.total_variation, errors="coerce")
        stability_rows.append(
            {
                "dataset": "phase5_gwas_path_graph",
                "comparison": f"global_vs_{mode}",
                "signal_count": int(len(group)),
                "median_total_variation": float(tv.median()),
                "tv_gt_0_5_signal_count": int(tv.gt(0.5).sum()),
                "top_gene_agreement_fraction": float(group.top_gene_agreement.mean()),
                "median_top3_jaccard": float(
                    pd.to_numeric(group.top3_jaccard, errors="coerce").median()
                ),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(stability_rows)


def get_delta(
    deltas: pd.DataFrame, dataset: str, comparison: str, metric: str
) -> dict[str, Any] | None:
    rows = deltas.loc[
        deltas.dataset.eq(dataset)
        & deltas.comparison.eq(comparison)
        & deltas.metric.eq(metric)
    ]
    if rows.empty:
        return None
    return rows.iloc[0].to_dict()


def decide_gate(
    metrics: pd.DataFrame,
    deltas: pd.DataFrame,
    task_candidates: pd.DataFrame,
    gwas_candidates: pd.DataFrame,
    stability: pd.DataFrame,
) -> dict[str, Any]:
    datasets = sorted(metrics.dataset.unique().tolist())
    per_task: dict[str, dict[str, Any]] = {}
    for dataset in datasets:
        abc = get_delta(deltas, dataset, "model_minus_abc", "auprc")
        distance = get_delta(deltas, dataset, "model_minus_distance", "auprc")
        degree = get_delta(deltas, dataset, "model_minus_degree_proxy", "auprc")
        depth = get_delta(deltas, dataset, "model_minus_assay_depth_proxy", "auprc")
        per_task[dataset] = {
            "direct_model_matches_or_beats_abc_point": bool(
                abc is not None and np.isfinite(abc["point_delta"]) and abc["point_delta"] >= 0.0
            ),
            "direct_model_vs_abc_positive_trend": bool(
                abc is not None
                and np.isfinite(abc["point_delta"])
                and abc["point_delta"] > 0.0
                and (
                    not np.isfinite(abc["ci95_low"])
                    or abc["ci95_low"] > -0.01
                )
            ),
            "direct_model_beats_distance_point": bool(
                distance is not None
                and np.isfinite(distance["point_delta"])
                and distance["point_delta"] > 0.0
            ),
            "direct_model_beats_degree_proxy_point": bool(
                degree is not None
                and np.isfinite(degree["point_delta"])
                and degree["point_delta"] > 0.0
            ),
            "direct_model_beats_assay_depth_proxy_point": bool(
                depth is not None
                and np.isfinite(depth["point_delta"])
                and depth["point_delta"] > 0.0
            ),
            "deltas": {
                "abc": abc,
                "distance": distance,
                "degree_proxy": degree,
                "assay_depth_proxy": depth,
            },
        }
    candidate_global = gwas_candidates.loc[gwas_candidates.subset.eq("global_union")].iloc[0]
    candidate_direct = gwas_candidates.loc[gwas_candidates.subset.eq("direct_supported")].iloc[0]
    supported_stability = stability.loc[
        stability.comparison.eq("global_vs_supported_only")
    ].iloc[0]
    candidate_explosion_mitigated = bool(
        candidate_direct.candidate_count_p95 <= 13
        and candidate_direct.candidate_count_p95 < candidate_global.candidate_count_p95 * 0.25
    )
    stability_flag = bool(
        supported_stability.median_total_variation > 0.5
        and supported_stability.top_gene_agreement_fraction < 0.5
    )
    any_task_control_pass = any(
        value["direct_model_beats_distance_point"]
        and value["direct_model_beats_degree_proxy_point"]
        and value["direct_model_beats_assay_depth_proxy_point"]
        for value in per_task.values()
    )
    any_task_abc_noninferior = any(
        value["direct_model_matches_or_beats_abc_point"] for value in per_task.values()
    )
    any_task_trend = any(value["direct_model_vs_abc_positive_trend"] for value in per_task.values())
    feasibility_go = bool(
        any_task_control_pass
        and any_task_abc_noninferior
        and candidate_explosion_mitigated
        and stability_flag
        and any_task_trend
    )
    return {
        "gate_type": "v2_feasibility_sprint_not_manuscript_success",
        "overall_decision": "GO_CONTINUE_V2_PROTOTYPE" if feasibility_go else "NO_GO_AS_STRONG_METHOD_NOW",
        "criteria": {
            "direct_beats_distance_degree_depth_controls_in_at_least_one_task": any_task_control_pass,
            "direct_matches_or_beats_abc_auprc_point_in_at_least_one_task": any_task_abc_noninferior,
            "candidate_explosion_mitigated_for_gwas_direct_tier": candidate_explosion_mitigated,
            "global_softmax_instability_supports_tiered_redesign": stability_flag,
            "positive_abc_gain_trend_in_at_least_one_task": any_task_trend,
        },
        "per_task": per_task,
        "candidate_explosion": {
            "global_p95": float(candidate_global.candidate_count_p95),
            "direct_p95": float(candidate_direct.candidate_count_p95),
            "direct_fraction_le_fulco_oof_p99_7": float(
                candidate_direct.fraction_le_fulco_oof_p99_7
            ),
            "direct_fraction_le_fulco_full_p99_13": float(
                candidate_direct.fraction_le_fulco_full_p99_13
            ),
        },
        "ranking_stability": {
            "global_vs_supported_only_median_tv": float(
                supported_stability.median_total_variation
            ),
            "global_vs_supported_only_top_gene_agreement_fraction": float(
                supported_stability.top_gene_agreement_fraction
            ),
        },
        "interpretation": (
            "This gate only justifies a short v2 tiered-direct prototype; it does not "
            "license calibrated posterior, high-confidence calls, or manuscript-level "
            "performance claims."
            if feasibility_go
            else "The available existing-score audit does not justify pushing 3D-RPFM as a "
            "strong method without either redesigning labels/data or finding a new task-matched "
            "benchmark."
        ),
    }


def render_report(
    decision: dict[str, Any],
    metrics: pd.DataFrame,
    deltas: pd.DataFrame,
    task_candidates: pd.DataFrame,
    gwas_candidates: pd.DataFrame,
    stability: pd.DataFrame,
) -> str:
    lines = [
        "# 3D-RPFM v2 tiered-direct feasibility sprint gate",
        "",
        "## Decision",
        "",
        f"- Gate type: `{decision['gate_type']}`.",
        f"- Decision: `{decision['overall_decision']}`.",
        f"- Interpretation: {decision['interpretation']}",
        "",
        "This is a feasibility gate only. It does not establish manuscript-level success, "
        "calibrated assignment probability, or formal high-confidence GWAS calls.",
        "",
        "## Gate criteria",
        "",
        "| Criterion | Pass |",
        "|---|---:|",
    ]
    for key, value in decision["criteria"].items():
        lines.append(f"| `{key}` | {bool(value)} |")
    lines.extend(
        [
            "",
            "## Direct-tier perturbation task deltas",
            "",
            "| Dataset | Comparison | Metric | Point delta | 95% CI | Valid bootstraps |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in deltas.itertuples(index=False):
        lines.append(
            f"| {row.dataset} | {row.comparison} | {row.metric} | "
            f"{row.point_delta:.6f} | [{row.ci95_low:.6f}, {row.ci95_high:.6f}] | "
            f"{row.valid_bootstrap_replicates} |"
        )
    lines.extend(
        [
            "",
            "## Direct-tier and full-task metrics",
            "",
            "| Dataset | Subset | Scorer | Pairs | Positives | AUPRC | Log loss |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in metrics.itertuples(index=False):
        logloss = "NA" if not np.isfinite(row.log_loss) else f"{row.log_loss:.6f}"
        lines.append(
            f"| {row.dataset} | {row.subset} | {row.scorer} | {row.pair_count} | "
            f"{row.positive_pair_count} | {row.auprc:.6f} | {logloss} |"
        )
    lines.extend(
        [
            "",
            "## Candidate-universe audit",
            "",
            "Perturbation-task candidate counts:",
            "",
            "| Dataset | Subset | Queries | Positive queries | Median | P95 | P99 | Max |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in task_candidates.itertuples(index=False):
        lines.append(
            f"| {row.dataset} | {row.subset} | {row.query_count} | {row.positive_query_count} | "
            f"{row.candidate_count_median:.3f} | {row.candidate_count_p95:.3f} | "
            f"{row.candidate_count_p99:.3f} | {row.candidate_count_max} |"
        )
    lines.extend(
        [
            "",
            "GWAS path-graph candidate counts:",
            "",
            "| Subset | Variants | Median | P95 | P99 | Max | Fraction <= Fulco OOF p99=7 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in gwas_candidates.itertuples(index=False):
        lines.append(
            f"| {row.subset} | {row.variant_count} | {row.candidate_count_median:.3f} | "
            f"{row.candidate_count_p95:.3f} | {row.candidate_count_p99:.3f} | "
            f"{row.candidate_count_max:.3f} | {row.fraction_le_fulco_oof_p99_7:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Ranking stability evidence supporting tiered redesign",
            "",
            "| Comparison | Signals | Median TV | TV > 0.5 signals | Top-gene agreement | Median top-3 Jaccard |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in stability.itertuples(index=False):
        lines.append(
            f"| {row.comparison} | {row.signal_count} | {row.median_total_variation:.6f} | "
            f"{row.tv_gt_0_5_signal_count} | {row.top_gene_agreement_fraction:.6f} | "
            f"{row.median_top3_jaccard:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            "- A `GO_CONTINUE_V2_PROTOTYPE` result means only that a tiered-direct v2 prototype is worth implementing.",
            "- It does not mean RPFM-v2 beats ABC at manuscript level.",
            "- Manuscript-level success still requires AUPRC and log loss to beat ABC with grouped-bootstrap CIs excluding zero on a frozen task-matched benchmark.",
            "- Current Gasperini results remain exposed re-validation, not untouched confirmation.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.replace:
        raise FileExistsError(f"output already exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fulco = prepare_fulco_oof(args.model_root, args.phase4b_root)
    gasperini = prepare_gasperini(args.validation_root)
    metric_frames: list[pd.DataFrame] = []
    delta_frames: list[pd.DataFrame] = []
    task_candidate_frames: list[pd.DataFrame] = []
    for dataset, frame in (("Fulco2019_OOF", fulco), ("Gasperini2019_exposed", gasperini)):
        metrics, deltas, candidates = evaluate_task(
            frame,
            dataset=dataset,
            replicates=args.bootstrap_replicates,
            random_seed=args.random_seed,
        )
        metric_frames.append(metrics)
        delta_frames.append(deltas)
        task_candidate_frames.append(candidates)
    all_metrics = pd.concat(metric_frames, ignore_index=True)
    all_deltas = pd.concat(delta_frames, ignore_index=True)
    task_candidates = pd.concat(task_candidate_frames, ignore_index=True)
    gwas_candidates, stability = summarize_gwas_candidate_universe(args.failure_root)
    decision = decide_gate(all_metrics, all_deltas, task_candidates, gwas_candidates, stability)

    all_metrics.to_parquet(args.output_dir / "perturbation_task_metrics.parquet", index=False)
    all_deltas.to_parquet(args.output_dir / "direct_tier_bootstrap_deltas.parquet", index=False)
    task_candidates.to_parquet(args.output_dir / "perturbation_candidate_counts.parquet", index=False)
    gwas_candidates.to_parquet(args.output_dir / "gwas_candidate_universe_metrics.parquet", index=False)
    stability.to_parquet(args.output_dir / "ranking_stability_metrics.parquet", index=False)
    (args.output_dir / "v2_feasibility_gate_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True, default=json_default) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "v2_feasibility_sprint_report.md").write_text(
        render_report(decision, all_metrics, all_deltas, task_candidates, gwas_candidates, stability),
        encoding="utf-8",
    )
    provenance = {
        "script": str(Path(__file__)),
        "gate": "tiered_direct_feasibility_sprint",
        "inputs": {
            "fulco_oof_pair_predictions": {
                "path": str(args.model_root / "oof_pair_predictions.parquet"),
                "sha256": sha256(args.model_root / "oof_pair_predictions.parquet"),
            },
            "phase4b_scored_full_candidates": {
                "path": str(args.phase4b_root / "phase4b_model" / "scored_full_candidates.parquet"),
                "sha256": sha256(args.phase4b_root / "phase4b_model" / "scored_full_candidates.parquet"),
            },
            "gasperini_scored_pairs": {
                "path": str(args.validation_root / "gasperini_scored_pairs.parquet"),
                "sha256": sha256(args.validation_root / "gasperini_scored_pairs.parquet"),
            },
            "path_graph_sensitivity_audit": {
                "path": str(args.failure_root / "path_graph_sensitivity_audit.parquet"),
                "sha256": sha256(args.failure_root / "path_graph_sensitivity_audit.parquet"),
            },
        },
        "bootstrap_replicates": args.bootstrap_replicates,
        "random_seed": args.random_seed,
        "claim_boundary": "feasibility_only_not_manuscript_success",
    }
    (args.output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True, default=json_default) + "\n",
        encoding="utf-8",
    )
    print(args.output_dir)
    print(decision["overall_decision"])


if __name__ == "__main__":
    main()
