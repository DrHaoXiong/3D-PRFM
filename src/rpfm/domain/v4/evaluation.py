from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -709, 709)))


def metric_row(frame: pd.DataFrame, method: str, score_col: str, stratum: str) -> dict[str, object]:
    labels = frame.label_value.astype(int).to_numpy()
    scores = pd.to_numeric(frame[score_col], errors="coerce").fillna(0.0).to_numpy(float)
    probs = _sigmoid(scores)
    if len(frame) == 0 or np.unique(labels).size < 2:
        auprc = auroc = logloss = brier = math.nan
    else:
        auprc = float(average_precision_score(labels, scores))
        auroc = float(roc_auc_score(labels, scores))
        logloss = float(log_loss(labels, probs, labels=[0, 1]))
        brier = float(brier_score_loss(labels, probs))
    top1 = topk_recall(frame, score_col, 1)
    top3 = topk_recall(frame, score_col, 3)
    candidate_counts = (
        frame.groupby("query_id", sort=False).gene_id.nunique()
        if not frame.empty and "gene_id" in frame.columns
        else pd.Series(dtype=float)
    )
    median_candidates = float(candidate_counts.median()) if not candidate_counts.empty else 0.0
    top1_interpretable = median_candidates > 1.0
    return {
        "stratum": stratum,
        "method": method,
        "pair_count": int(len(frame)),
        "query_count": int(frame.query_id.nunique()) if not frame.empty else 0,
        "positive_count": int(frame.label_value.astype(int).sum()) if not frame.empty else 0,
        "auprc": auprc,
        "auroc": auroc,
        "top1_accuracy_by_query": top1,
        "top3_recall_by_query": top3,
        "median_candidates_per_query": median_candidates,
        "top1_metric_interpretable": top1_interpretable,
        "top1_warning": ""
        if top1_interpretable
        else "Top1 accuracy is structurally uninformative because most queries have only one candidate.",
        "log_loss": logloss,
        "brier": brier,
        "calibration_slope": math.nan,
        "ece": math.nan,
    }


def topk_recall(frame: pd.DataFrame, score_col: str, k: int) -> float:
    if frame.empty:
        return math.nan
    hits = []
    for _, group in frame.groupby("query_id", sort=False):
        if int(group.label_value.astype(int).sum()) == 0:
            continue
        top = group.sort_values(score_col, ascending=False).head(k)
        hits.append(int(top.label_value.astype(int).max() == 1))
    return float(np.mean(hits)) if hits else math.nan


def evaluate_methods(scores: pd.DataFrame, stratum_registry: pd.DataFrame | None = None) -> pd.DataFrame:
    if scores.empty:
        return pd.DataFrame()
    strata = {"all_supervised": pd.Series(True, index=scores.index)}
    if "direct_supported" in scores.columns:
        strata["direct_supported"] = scores.direct_supported.astype(bool)
    if "is_distal" in scores.columns:
        strata["distal"] = scores.is_distal.astype(bool)
    if "abc_available" in scores.columns:
        strata["ABC_overlap"] = scores.abc_available.astype(bool)
    if "distance_matched_distal" in scores.columns:
        strata["distance_matched_distal"] = scores.distance_matched_distal.astype(bool)
    if "variant_effect_available" in scores.columns:
        strata["variant_effect_supported"] = scores.variant_effect_available.astype(bool)
    if "contact_and_variant_effect_supported" in scores.columns:
        strata["contact_and_variant_effect_supported"] = scores.contact_and_variant_effect_supported.astype(bool)
    if "context_matched" in scores.columns:
        strata["context_matched"] = scores.context_matched.astype(bool)
    m5_method = (
        "M5_placeholder_equals_M2"
        if "M5_status" in scores.columns
        and scores.M5_status.astype(str).str.contains("not_run|placeholder", case=False, na=False).all()
        else "M5_s0_contact_gated_variant_effect"
    )
    methods = {
        "M0_distance": "M0_distance_score",
        "M2_s0": "M2_s0_score",
        m5_method: "M5_score",
    }
    rows = []
    stratum_info = (
        stratum_registry.set_index("stratum").to_dict(orient="index")
        if stratum_registry is not None and not stratum_registry.empty and "stratum" in stratum_registry.columns
        else {}
    )
    for stratum, mask in strata.items():
        subset = scores.loc[mask & scores.label_status.isin(["positive", "assayed_nonhit"])]
        for method, column in methods.items():
            if column in subset.columns:
                row = metric_row(subset, method, column, stratum)
                row.update(
                    {
                        "stratum_status": stratum_info.get(stratum, {}).get("stratum_status", ""),
                        "stratum_evaluable": stratum_info.get(stratum, {}).get("evaluable", pd.NA),
                        "claim_eligible": stratum_info.get(stratum, {}).get("claim_eligible", pd.NA),
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_delta(
    scores: pd.DataFrame,
    *,
    seed: int,
    replicates: int,
    stratum: str = "direct_supported",
) -> pd.DataFrame:
    if scores.empty or "M5_score" not in scores.columns:
        return pd.DataFrame()
    frame = scores.loc[
        scores.label_status.isin(["positive", "assayed_nonhit"])
        & (scores.get(stratum, pd.Series(True, index=scores.index)).astype(bool))
    ].copy()
    if frame.empty or frame.label_value.nunique() < 2:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    groups = {q: idx.to_numpy() for q, idx in frame.groupby("query_id", sort=False).groups.items()}
    queries = np.asarray(list(groups), dtype=object)
    deltas = []
    for _ in range(replicates):
        sampled = rng.choice(queries, size=len(queries), replace=True)
        idx = np.concatenate([groups[q] for q in sampled])
        sample = frame.loc[idx]
        if sample.label_value.nunique() < 2:
            continue
        delta = average_precision_score(sample.label_value.astype(int), sample.M5_score) - average_precision_score(
            sample.label_value.astype(int),
            sample.M2_s0_score,
        )
        if np.isfinite(delta):
            deltas.append(float(delta))
    if not deltas:
        return pd.DataFrame()
    low, high = np.quantile(np.asarray(deltas), [0.025, 0.975])
    observed = average_precision_score(frame.label_value.astype(int), frame.M5_score) - average_precision_score(
        frame.label_value.astype(int),
        frame.M2_s0_score,
    )
    return pd.DataFrame(
        [
            {
                "stratum": stratum,
                "comparison": "M5_minus_M2",
                "delta_auprc": float(observed),
                "ci95_low": float(low),
                "ci95_high": float(high),
                "ci95_width": float(high - low),
                "bootstrap_replicates": len(deltas),
            }
        ]
    )
