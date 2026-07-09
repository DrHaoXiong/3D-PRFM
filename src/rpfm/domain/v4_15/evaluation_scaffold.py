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
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from rpfm.learning.offset import OffsetLogisticRegression
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.15.0"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_15_nonclaiming_evaluation_scaffold_20260630"
)
DEFAULT_V414_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_14_denominator_direct_evidence_overlap_20260630"
)

BASELINE_FEATURES = [
    "distance_score",
    "log1p_abs_distance",
    "promoter_proximal",
    "distal_ge_50kb",
    "abc_available",
    "abc_log_score",
]
RESIDUAL_FEATURES = [
    "primary_re2g_available",
    "primary_re2g_score",
    "nasser_contact_available",
    "nasser_contact_score",
    "encode_contact_available",
    "encode_contact_score",
    "source_count_primary_direct",
]
METHOD_SCORE_COLUMNS = {
    "M0_distance": "M0_distance_score",
    "M1_ABC": "M1_abc_score",
    "M2_s0_calibrated": "M2_s0_score",
    "M3_baseline_plus_gated_direct_residual": "M3_residual_score",
    "M3_control_residual_permuted_by_distance": "M3_permuted_control_score",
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


@dataclass(frozen=True)
class V415EvaluationScaffoldConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v414_output_dir: Path = DEFAULT_V414_DIR
    random_seed: int = 20260630
    bootstrap_replicates: int = 200
    residual_l2_penalty: float = 1.0
    baseline_c: float = 1.0
    primary_distal_threshold_bp: int = 50_000
    min_train_positive_pairs: int = 50
    min_train_nonhit_pairs: int = 200
    min_eval_positive_pairs: int = 20
    min_eval_nonhit_pairs: int = 200


def _read_graph(path: Path) -> pd.DataFrame:
    graph = pd.read_parquet(path)
    required = {
        "dataset_id",
        "leakage_role",
        "query_id",
        "pair_id",
        "gene_id",
        "gene_symbol",
        "label_status",
        "distance_to_tss",
        "promoter_proximal",
        "distal_ge_50kb",
        "abc_available",
        "abc_score_max",
        "nasser_hic_contact_available",
        "nasser_hic_contact_max",
        "encode_contact_available",
        "encode_contact_max_score",
        "primary_re2g_available",
        "primary_re2g_score_max",
        "primary_direct_supported",
        "candidate_gene_count",
    }
    missing = required.difference(graph.columns)
    if missing:
        raise ValueError(f"V4.14 graph missing columns: {sorted(missing)}")
    out = graph.loc[graph["label_status"].isin(["positive", "assayed_nonhit"])].copy()
    out["label_value"] = out["label_status"].eq("positive").astype(int)
    out["distance_to_tss"] = pd.to_numeric(out["distance_to_tss"], errors="coerce").abs()
    out = out.loc[out["distance_to_tss"].notna()].copy().reset_index(drop=True)
    out["row_id_v4_15"] = np.arange(len(out), dtype=np.int64)
    return out


def add_fixed_features(graph: pd.DataFrame) -> pd.DataFrame:
    out = graph.copy()
    if "label_value" not in out.columns:
        out["label_value"] = out["label_status"].eq("positive").astype(int)
    distance = pd.to_numeric(out["distance_to_tss"], errors="coerce").abs()
    out["log1p_abs_distance"] = np.log1p(distance)
    out["distance_score"] = -out["log1p_abs_distance"]
    out["M0_distance_score"] = out["distance_score"]
    out["abc_available"] = out["abc_available"].fillna(False).astype(bool)
    out["abc_log_score"] = np.log1p(pd.to_numeric(out["abc_score_max"], errors="coerce").fillna(0.0).clip(lower=0.0))
    out["M1_abc_score"] = out["abc_log_score"]
    out["promoter_proximal"] = out["promoter_proximal"].fillna(False).astype(bool)
    out["distal_ge_50kb"] = out["distal_ge_50kb"].fillna(False).astype(bool)
    out["primary_direct_supported"] = out["primary_direct_supported"].fillna(False).astype(bool)
    out["nasser_contact_available"] = out["nasser_hic_contact_available"].fillna(False).astype(bool)
    out["encode_contact_available"] = out["encode_contact_available"].fillna(False).astype(bool)
    out["primary_re2g_available"] = out["primary_re2g_available"].fillna(False).astype(bool)
    out["nasser_contact_score"] = np.log1p(
        pd.to_numeric(out["nasser_hic_contact_max"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    out["encode_contact_score"] = np.log1p(
        pd.to_numeric(out["encode_contact_max_score"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    out["primary_re2g_score"] = pd.to_numeric(out["primary_re2g_score_max"], errors="coerce").fillna(0.0)
    out["source_count_primary_direct"] = (
        pd.to_numeric(out["source_count_primary_direct"], errors="coerce").fillna(0).astype(int)
        if "source_count_primary_direct" in out.columns
        else (
            out["nasser_contact_available"].astype(int)
            + out["encode_contact_available"].astype(int)
            + out["primary_re2g_available"].astype(int)
        )
    )
    out["is_development_train"] = out["leakage_role"].eq("development_reference_not_external")
    out["is_clean_external_eval"] = (
        out["leakage_role"].str.startswith("external_heldout", na=False)
        | out["leakage_role"].str.startswith("external_perturbseq", na=False)
    )
    out["is_strict_heldout_eval"] = out["leakage_role"].str.startswith("external_heldout", na=False)
    out["is_fulco_diagnostic"] = out["leakage_role"].str.contains("do_not_use", na=False)
    return out


def _class_weight_balanced(labels: pd.Series) -> np.ndarray:
    y = labels.astype(int).to_numpy()
    n = len(y)
    positives = int(y.sum())
    negatives = n - positives
    weights = np.ones(n, dtype=float)
    if positives > 0:
        weights[y == 1] = n / (2.0 * positives)
    if negatives > 0:
        weights[y == 0] = n / (2.0 * negatives)
    return weights


def fit_baseline_and_residual(
    graph: pd.DataFrame,
    *,
    config: V415EvaluationScaffoldConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = graph.copy()
    train_mask = out["is_development_train"].fillna(False).astype(bool)
    train = out.loc[train_mask].copy()
    train_pos = int(train["label_value"].sum())
    train_neg = int((train["label_value"] == 0).sum())
    if train_pos < config.min_train_positive_pairs or train_neg < config.min_train_nonhit_pairs:
        raise ValueError(
            "insufficient development training denominator: "
            f"positives={train_pos}, nonhits={train_neg}"
        )
    baseline_scaler = StandardScaler()
    baseline_x_train = baseline_scaler.fit_transform(train[BASELINE_FEATURES].astype(float))
    baseline_model = LogisticRegression(
        C=config.baseline_c,
        solver="lbfgs",
        max_iter=1000,
        class_weight="balanced",
        random_state=config.random_seed,
    )
    baseline_model.fit(baseline_x_train, train["label_value"].astype(int))
    baseline_x_all = baseline_scaler.transform(out[BASELINE_FEATURES].astype(float))
    out["M2_s0_score"] = baseline_model.decision_function(baseline_x_all)
    train = out.loc[train_mask].copy()

    residual_scaler = StandardScaler()
    residual_x_train = residual_scaler.fit_transform(train[RESIDUAL_FEATURES].astype(float))
    residual_x_all = residual_scaler.transform(out[RESIDUAL_FEATURES].astype(float))
    residual_model = OffsetLogisticRegression(
        l2_penalty=config.residual_l2_penalty,
        fit_intercept=True,
        max_iter=1000,
    )
    residual_model.fit(
        residual_x_train,
        train["label_value"].to_numpy(int),
        offset=train["M2_s0_score"].to_numpy(float),
        gate=train["primary_direct_supported"].astype(float).to_numpy(),
        sample_weight=_class_weight_balanced(train["label_value"]),
    )
    residual_linear_all = residual_model.intercept_ + residual_x_all @ np.asarray(residual_model.coef_)
    gate = out["primary_direct_supported"].astype(float).to_numpy()
    out["M3_residual_delta"] = gate * residual_linear_all
    out["M3_residual_score"] = out["M2_s0_score"].to_numpy(float) + out["M3_residual_delta"].to_numpy(float)
    no_direct = ~out["primary_direct_supported"].astype(bool)
    if not np.allclose(
        out.loc[no_direct, "M3_residual_score"].to_numpy(float),
        out.loc[no_direct, "M2_s0_score"].to_numpy(float),
        atol=1e-12,
    ):
        raise ValueError("residual path changed no-direct rows; gate invariant violated")
    out["M2_s0_probability"] = expit(out["M2_s0_score"].to_numpy(float))
    out["M3_residual_probability"] = expit(out["M3_residual_score"].to_numpy(float))
    rng = np.random.default_rng(config.random_seed)
    permuted_delta = out["M3_residual_delta"].to_numpy(float).copy()
    for _, idx in out.groupby("distance_bin", sort=False).groups.items():
        idx_array = np.asarray(list(idx), dtype=int)
        direct_idx = idx_array[out.iloc[idx_array]["primary_direct_supported"].to_numpy(bool)]
        if direct_idx.size > 1:
            permuted_delta[direct_idx] = rng.permutation(permuted_delta[direct_idx])
    out["M3_permuted_control_score"] = out["M2_s0_score"].to_numpy(float) + permuted_delta
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "model_type": "v4_15_nonclaiming_baseline_plus_gated_direct_residual",
        "training_role": "development_reference_not_external_only",
        "heldout_used_for_training_or_tuning": False,
        "baseline_features": BASELINE_FEATURES,
        "residual_features": RESIDUAL_FEATURES,
        "baseline_intercept": baseline_model.intercept_.tolist(),
        "baseline_coefficients": baseline_model.coef_.tolist(),
        "baseline_scaler_mean": baseline_scaler.mean_.tolist(),
        "baseline_scaler_scale": baseline_scaler.scale_.tolist(),
        "residual_intercept": residual_model.intercept_,
        "residual_coefficients": residual_model.coef_.tolist() if residual_model.coef_ is not None else [],
        "residual_scaler_mean": residual_scaler.mean_.tolist(),
        "residual_scaler_scale": residual_scaler.scale_.tolist(),
        "residual_l2_penalty": config.residual_l2_penalty,
        "residual_converged": residual_model.converged_,
        "residual_objective": residual_model.objective_,
        "training_pair_count": int(len(train)),
        "training_positive_count": train_pos,
        "training_nonhit_count": train_neg,
        "random_seed": config.random_seed,
        "claim_boundary": "diagnostic scaffold only; not a manuscript performance claim",
    }
    return out, artifact


def _safe_metric_values(frame: pd.DataFrame, score_col: str) -> dict[str, float]:
    if frame.empty or frame["label_value"].nunique() < 2:
        return {"auprc": math.nan, "auroc": math.nan, "log_loss": math.nan, "brier": math.nan}
    labels = frame["label_value"].astype(int).to_numpy()
    scores = pd.to_numeric(frame[score_col], errors="coerce").fillna(0.0).to_numpy(float)
    probs = expit(scores)
    return {
        "auprc": float(average_precision_score(labels, scores)),
        "auroc": float(roc_auc_score(labels, scores)),
        "log_loss": float(log_loss(labels, probs, labels=[0, 1])),
        "brier": float(brier_score_loss(labels, probs)),
    }


def _topk_and_mrr(frame: pd.DataFrame, score_col: str, k: int = 3) -> tuple[float, float, float]:
    hits_top1: list[int] = []
    hits_topk: list[int] = []
    reciprocal_ranks: list[float] = []
    if frame.empty:
        return math.nan, math.nan, math.nan
    for _, group in frame.groupby("query_id", sort=False):
        if int(group["label_value"].sum()) == 0:
            continue
        ordered = group.sort_values(score_col, ascending=False, kind="stable").reset_index(drop=True)
        positive_positions = np.flatnonzero(ordered["label_value"].to_numpy(int) == 1)
        if positive_positions.size == 0:
            continue
        rank = int(positive_positions[0]) + 1
        hits_top1.append(int(rank == 1))
        hits_topk.append(int(rank <= k))
        reciprocal_ranks.append(1.0 / rank)
    return (
        float(np.mean(hits_top1)) if hits_top1 else math.nan,
        float(np.mean(hits_topk)) if hits_topk else math.nan,
        float(np.mean(reciprocal_ranks)) if reciprocal_ranks else math.nan,
    )


def build_strata(graph: pd.DataFrame, config: V415EvaluationScaffoldConfig) -> dict[str, pd.Series]:
    low_baseline = graph["M2_s0_probability"].between(0.05, 0.50, inclusive="both")
    return {
        "all_evaluable": pd.Series(True, index=graph.index),
        "development_train": graph["is_development_train"].fillna(False).astype(bool),
        "clean_external_eval": graph["is_clean_external_eval"].fillna(False).astype(bool),
        "strict_heldout_eval": graph["is_strict_heldout_eval"].fillna(False).astype(bool),
        "gasperini_external": graph["dataset_id"].astype(str).eq("gasperini_2019_at_scale"),
        "distal_ge_50kb": pd.to_numeric(graph["distance_to_tss"], errors="coerce").ge(
            config.primary_distal_threshold_bp
        ),
        "primary_direct_supported": graph["primary_direct_supported"].fillna(False).astype(bool),
        "direct_supported_distal_ge_50kb": graph["primary_direct_supported"].fillna(False).astype(bool)
        & pd.to_numeric(graph["distance_to_tss"], errors="coerce").ge(config.primary_distal_threshold_bp),
        "heldout_direct_supported_distal_ge_50kb": graph["is_strict_heldout_eval"].fillna(False).astype(bool)
        & graph["primary_direct_supported"].fillna(False).astype(bool)
        & pd.to_numeric(graph["distance_to_tss"], errors="coerce").ge(config.primary_distal_threshold_bp),
        "abc_missing_contact_covered": graph["abc_missing_contact_covered"].fillna(False).astype(bool),
        "low_baseline_confidence": low_baseline,
    }


def metric_row(frame: pd.DataFrame, *, method: str, score_col: str, stratum: str) -> dict[str, Any]:
    metrics = _safe_metric_values(frame, score_col)
    top1, top3, mrr = _topk_and_mrr(frame, score_col, k=3)
    candidate_counts = frame.groupby("query_id", sort=False)["gene_id"].nunique() if not frame.empty else pd.Series(dtype=float)
    return {
        "stratum": stratum,
        "method": method,
        "score_column": score_col,
        "pair_count": int(len(frame)),
        "query_count": int(frame["query_id"].nunique()) if not frame.empty else 0,
        "positive_count": int(frame["label_value"].sum()) if not frame.empty else 0,
        "nonhit_count": int((frame["label_value"] == 0).sum()) if not frame.empty else 0,
        "median_candidates_per_query": float(candidate_counts.median()) if not candidate_counts.empty else math.nan,
        "top1_recall_by_query": top1,
        "top3_recall_by_query": top3,
        "mrr_by_query": mrr,
        **metrics,
    }


def evaluate_methods(graph: pd.DataFrame, config: V415EvaluationScaffoldConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    strata = build_strata(graph, config)
    metric_rows: list[dict[str, Any]] = []
    stratum_rows: list[dict[str, Any]] = []
    for stratum, mask in strata.items():
        subset = graph.loc[mask].copy()
        positives = int(subset["label_value"].sum()) if not subset.empty else 0
        nonhits = int((subset["label_value"] == 0).sum()) if not subset.empty else 0
        evaluable = positives >= config.min_eval_positive_pairs and nonhits >= config.min_eval_nonhit_pairs
        stratum_rows.append(
            {
                "stratum": stratum,
                "pair_count": int(len(subset)),
                "query_count": int(subset["query_id"].nunique()) if not subset.empty else 0,
                "positive_count": positives,
                "nonhit_count": nonhits,
                "evaluable": bool(evaluable),
                "reason": "" if evaluable else "below_min_eval_positive_or_nonhit_count",
            }
        )
        if not evaluable:
            continue
        for method, score_col in METHOD_SCORE_COLUMNS.items():
            metric_rows.append(metric_row(subset, method=method, score_col=score_col, stratum=stratum))
    return pd.DataFrame(metric_rows), pd.DataFrame(stratum_rows)


def build_delta_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for stratum, group in metrics.groupby("stratum", sort=False):
        base = group.loc[group["method"].eq("M2_s0_calibrated")]
        residual = group.loc[group["method"].eq("M3_baseline_plus_gated_direct_residual")]
        control = group.loc[group["method"].eq("M3_control_residual_permuted_by_distance")]
        if base.empty or residual.empty:
            continue
        b = base.iloc[0]
        r = residual.iloc[0]
        row = {
            "stratum": stratum,
            "comparison": "M3_minus_M2",
            "delta_auprc": float(r["auprc"] - b["auprc"]),
            "delta_log_loss": float(r["log_loss"] - b["log_loss"]),
            "delta_brier": float(r["brier"] - b["brier"]),
            "delta_top1": float(r["top1_recall_by_query"] - b["top1_recall_by_query"]),
            "delta_top3": float(r["top3_recall_by_query"] - b["top3_recall_by_query"]),
            "delta_mrr": float(r["mrr_by_query"] - b["mrr_by_query"]),
        }
        if not control.empty:
            c = control.iloc[0]
            row.update(
                {
                    "control_delta_auprc": float(c["auprc"] - b["auprc"]),
                    "observed_minus_control_delta_auprc": float((r["auprc"] - b["auprc"]) - (c["auprc"] - b["auprc"])),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_delta(
    graph: pd.DataFrame,
    *,
    config: V415EvaluationScaffoldConfig,
    strata: tuple[str, ...],
) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed)
    masks = build_strata(graph, config)
    rows: list[dict[str, Any]] = []
    for stratum in strata:
        subset = graph.loc[masks[stratum]].copy()
        if subset.empty or subset["label_value"].nunique() < 2:
            continue
        groups = {query: idx.to_numpy() for query, idx in subset.groupby("query_id", sort=False).groups.items()}
        queries = np.asarray(list(groups), dtype=object)
        if queries.size < 2:
            continue
        deltas_auprc: list[float] = []
        deltas_logloss: list[float] = []
        for _ in range(config.bootstrap_replicates):
            sampled = rng.choice(queries, size=queries.size, replace=True)
            idx = np.concatenate([groups[query] for query in sampled])
            sample = subset.loc[idx]
            if sample["label_value"].nunique() < 2:
                continue
            m2 = _safe_metric_values(sample, "M2_s0_score")
            m3 = _safe_metric_values(sample, "M3_residual_score")
            if np.isfinite(m2["auprc"]) and np.isfinite(m3["auprc"]):
                deltas_auprc.append(float(m3["auprc"] - m2["auprc"]))
            if np.isfinite(m2["log_loss"]) and np.isfinite(m3["log_loss"]):
                deltas_logloss.append(float(m3["log_loss"] - m2["log_loss"]))
        if not deltas_auprc:
            continue
        observed_m2 = _safe_metric_values(subset, "M2_s0_score")
        observed_m3 = _safe_metric_values(subset, "M3_residual_score")
        auprc_low, auprc_high = np.quantile(np.asarray(deltas_auprc), [0.025, 0.975])
        if deltas_logloss:
            ll_low, ll_high = np.quantile(np.asarray(deltas_logloss), [0.025, 0.975])
        else:
            ll_low = ll_high = math.nan
        rows.append(
            {
                "stratum": stratum,
                "comparison": "M3_minus_M2",
                "delta_auprc": float(observed_m3["auprc"] - observed_m2["auprc"]),
                "delta_auprc_ci95_low": float(auprc_low),
                "delta_auprc_ci95_high": float(auprc_high),
                "delta_log_loss": float(observed_m3["log_loss"] - observed_m2["log_loss"]),
                "delta_log_loss_ci95_low": float(ll_low),
                "delta_log_loss_ci95_high": float(ll_high),
                "bootstrap_replicates_requested": config.bootstrap_replicates,
                "bootstrap_replicates_used": len(deltas_auprc),
            }
        )
    return pd.DataFrame(rows)


def build_decision(
    metrics: pd.DataFrame,
    delta: pd.DataFrame,
    bootstrap: pd.DataFrame,
    artifact: dict[str, Any],
) -> dict[str, Any]:
    candidate_strata = {
        "clean_external_eval",
        "strict_heldout_eval",
        "direct_supported_distal_ge_50kb",
        "heldout_direct_supported_distal_ge_50kb",
        "abc_missing_contact_covered",
    }
    promising = False
    if not bootstrap.empty:
        eligible = bootstrap.loc[bootstrap["stratum"].isin(candidate_strata)].copy()
        promising = bool(
            (
                eligible["delta_auprc_ci95_low"].gt(0)
                | eligible["delta_log_loss_ci95_high"].lt(0)
            ).any()
        )
    global_noninferior = True
    global_delta = delta.loc[delta["stratum"].eq("clean_external_eval")]
    if not global_delta.empty:
        row = global_delta.iloc[0]
        global_noninferior = bool(row["delta_auprc"] >= -0.005 and row["delta_log_loss"] <= 0.02)
    if promising and global_noninferior:
        decision = "V4_15_PROMISING_DIAGNOSTIC_SIGNAL_FORMAL_EVALUATION_NEXT"
    else:
        decision = "V4_15_EVALUATION_SCAFFOLD_COMPLETE_NO_PERFORMANCE_CLAIM"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": decision,
        "performance_claim_allowed": False,
        "training_allowed": True,
        "heldout_used_for_training_or_tuning": False,
        "formal_evaluation_next_recommended": bool(promising and global_noninferior),
        "residual_converged": bool(artifact.get("residual_converged", False)),
        "training_pair_count": artifact.get("training_pair_count", 0),
        "training_positive_count": artifact.get("training_positive_count", 0),
        "training_nonhit_count": artifact.get("training_nonhit_count", 0),
        "global_noninferior_on_clean_external_eval": global_noninferior,
        "promising_bootstrap_signal": promising,
        "claim_boundary": [
            "This is a non-claiming scaffold, not a manuscript performance conclusion.",
            "Held-out/external rows are not used for training, tuning, threshold selection, or model choice.",
            "Residual Model B uses direct/contact/rE2G features only and is gated by primary_direct_supported.",
            "No-direct rows are forced to equal the calibrated baseline.",
            "A future formal sprint must pre-register strata, null controls, and CI gates before any claim.",
        ],
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    metrics: pd.DataFrame,
    delta: pd.DataFrame,
    bootstrap: pd.DataFrame,
    artifact: dict[str, Any],
) -> None:
    key_metrics = metrics.loc[
        metrics["stratum"].isin(
            [
                "clean_external_eval",
                "strict_heldout_eval",
                "direct_supported_distal_ge_50kb",
                "heldout_direct_supported_distal_ge_50kb",
            ]
        )
        & metrics["method"].isin(["M2_s0_calibrated", "M3_baseline_plus_gated_direct_residual"])
    ]
    report = f"""# V4.15 non-claiming evaluation scaffold

Schema version: `{SCHEMA_VERSION}`

## Decision

`{decision["overall_decision"]}`

- Performance claim allowed: `false`
- Held-out used for training/tuning: `false`
- Formal evaluation next recommended: `{decision["formal_evaluation_next_recommended"]}`

## Model artifact summary

```json
{json.dumps(_json_safe({k: artifact[k] for k in ['training_pair_count', 'training_positive_count', 'training_nonhit_count', 'residual_converged']}), indent=2, sort_keys=True)}
```

## Key metrics

```text
{key_metrics.to_string(index=False) if len(key_metrics) else "No key metric rows."}
```

## Delta metrics

```text
{delta.to_string(index=False) if len(delta) else "No delta metrics."}
```

## Bootstrap CI

```text
{bootstrap.to_string(index=False) if len(bootstrap) else "No bootstrap rows."}
```

## Boundary

- This sprint only verifies that a train/evaluate scaffold can run on a non-degenerate direct-supported denominator.
- It does not authorize a paper-level performance claim.
- Any future performance claim needs a separately frozen formal sprint with null controls and no post-hoc model choice.
"""
    (output / "v4_15_evaluation_scaffold_report.md").write_text(report, encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_15_freeze_manifest.json"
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


def run_v4_15_evaluation_scaffold(
    config: V415EvaluationScaffoldConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    graph = _read_graph(config.v414_output_dir / "v4_14_augmented_denominator_graph.parquet")
    graph = add_fixed_features(graph)
    scores, artifact = fit_baseline_and_residual(graph, config=config)
    metrics, strata = evaluate_methods(scores, config)
    delta = build_delta_metrics(metrics)
    bootstrap = bootstrap_delta(
        scores,
        config=config,
        strata=(
            "clean_external_eval",
            "strict_heldout_eval",
            "direct_supported_distal_ge_50kb",
            "heldout_direct_supported_distal_ge_50kb",
            "abc_missing_contact_covered",
        ),
    )
    decision = build_decision(metrics, delta, bootstrap, artifact)

    scores.to_parquet(output / "v4_15_score_table.parquet", index=False)
    scores.head(5000).to_csv(output / "v4_15_score_table_preview.tsv", sep="\t", index=False)
    metrics.to_csv(output / "v4_15_metric_by_method.tsv", sep="\t", index=False)
    strata.to_csv(output / "v4_15_stratum_registry.tsv", sep="\t", index=False)
    delta.to_csv(output / "v4_15_delta_metrics.tsv", sep="\t", index=False)
    bootstrap.to_csv(output / "v4_15_bootstrap_ci.tsv", sep="\t", index=False)
    _write_json(output / "v4_15_model_artifact.json", artifact)
    _write_json(output / "v4_15_decision.json", decision)
    _write_report(output, decision, metrics, delta, bootstrap, artifact)
    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_15_nonclaiming_evaluation_scaffold",
                "baseline_features": BASELINE_FEATURES,
                "residual_features": RESIDUAL_FEATURES,
                "training_role": "development_reference_not_external_only",
                "bootstrap_replicates": config.bootstrap_replicates,
            },
            input_paths=[config.v414_output_dir / "v4_14_augmented_denominator_graph.parquet"],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script_dir = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script_dir.exists():
        for script in sorted(source_script_dir.glob("run_v4_15_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return decision
