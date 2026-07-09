from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from .config import V4Config
from .schemas import (
    FEATURE_ROLE_MAP,
    LEGACY_FEATURE_ROLES,
    NEW_RESIDUAL_PRIMARY_ROLES,
    SUPERVISED_LABEL_STATUSES,
)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -709, 709)))


def _pearson(a: pd.Series, b: pd.Series) -> float:
    x = pd.to_numeric(a, errors="coerce")
    y = pd.to_numeric(b, errors="coerce")
    valid = x.notna() & y.notna()
    if int(valid.sum()) < 3:
        return math.nan
    if float(x.loc[valid].std()) == 0 or float(y.loc[valid].std()) == 0:
        return math.nan
    return float(x.loc[valid].corr(y.loc[valid]))


def _safe_auprc(labels: pd.Series, scores: pd.Series) -> float:
    y = labels.astype(int).to_numpy()
    x = pd.to_numeric(scores, errors="coerce").to_numpy(float)
    valid = np.isfinite(x)
    if valid.sum() == 0 or np.unique(y[valid]).size < 2:
        return math.nan
    return float(average_precision_score(y[valid], x[valid]))


def _safe_logloss(labels: pd.Series, scores: pd.Series) -> float:
    y = labels.astype(int).to_numpy()
    p = _sigmoid(pd.to_numeric(scores, errors="coerce").fillna(0.0).to_numpy(float))
    if np.unique(y).size < 2:
        return math.nan
    return float(log_loss(y, p, labels=[0, 1]))


def _safe_brier(labels: pd.Series, scores: pd.Series) -> float:
    p = _sigmoid(pd.to_numeric(scores, errors="coerce").fillna(0.0).to_numpy(float))
    return float(brier_score_loss(labels.astype(int).to_numpy(), p))


def _delta_after_s0(frame: pd.DataFrame, feature: str) -> tuple[float, float, float]:
    y = frame.label_value.astype(int)
    if y.nunique() < 2:
        return math.nan, math.nan, math.nan
    baseline = pd.to_numeric(frame.s0_score, errors="coerce").fillna(0.0)
    values = pd.to_numeric(frame[feature], errors="coerce").fillna(0.0)
    if float(values.std()) == 0:
        return 0.0, 0.0, 0.0
    x = np.column_stack([baseline.to_numpy(float), ((values - values.mean()) / values.std()).to_numpy(float)])
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=20260629)
    model.fit(x, y.to_numpy())
    final = pd.Series(model.decision_function(x), index=frame.index)
    return (
        _safe_auprc(y, final) - _safe_auprc(y, baseline),
        _safe_logloss(y, final) - _safe_logloss(y, baseline),
        _safe_brier(y, final) - _safe_brier(y, baseline),
    )


def _distance_matched_delta(frame: pd.DataFrame, feature: str) -> float:
    deltas = []
    for _, group in frame.groupby("distance_bin", sort=False):
        if group.label_value.nunique() < 2:
            continue
        delta, _, _ = _delta_after_s0(group, feature)
        if np.isfinite(delta):
            deltas.append(delta)
    return float(np.mean(deltas)) if deltas else math.nan


def _matched_null_delta(frame: pd.DataFrame, feature: str, seed: int, replicates: int) -> float:
    rng = np.random.default_rng(seed)
    values = pd.to_numeric(frame[feature], errors="coerce").fillna(0.0).to_numpy(float)
    deltas = []
    for _ in range(max(1, min(replicates, 25))):
        shuffled = values.copy()
        for _, idx in frame.groupby("distance_bin", sort=False).indices.items():
            index = np.asarray(idx, dtype=int)
            shuffled[index] = rng.permutation(shuffled[index])
        temp = frame.copy()
        temp[feature] = shuffled
        delta, _, _ = _delta_after_s0(temp, feature)
        if np.isfinite(delta):
            deltas.append(delta)
    return float(max(deltas)) if deltas else math.nan


def _pass_status_for_role(role: str) -> str:
    if role == "legacy_regulatory_annotation":
        return "PASS_LEGACY_REGULATORY_ONLY"
    if role == "legacy_activity_feature":
        return "PASS_LEGACY_ACTIVITY_ONLY"
    if role == "contact_support_or_gate":
        return "PASS_CONTACT_GATE_ONLY"
    if role in NEW_RESIDUAL_PRIMARY_ROLES:
        return "PASS_NEW_RESIDUAL_PRIMARY"
    if role == "qc_only":
        return "PASS_QC_ONLY"
    return "NOT_EVALUABLE"


def audit_residual_features(
    config: V4Config,
    label_registry: pd.DataFrame,
    evidence: pd.DataFrame,
    s0_scores: pd.DataFrame,
) -> pd.DataFrame:
    labels = label_registry.loc[
        label_registry.label_status.isin(SUPERVISED_LABEL_STATUSES),
        ["pair_id", "label_value", "label_status"],
    ]
    frame = evidence.merge(labels, on="pair_id", how="inner").merge(
        s0_scores.loc[:, ["pair_id", "s0_score"]],
        on="pair_id",
        how="left",
    )
    if frame.empty:
        return pd.DataFrame()
    frame["s0_score"] = pd.to_numeric(frame.get("s0_score", 0.0), errors="coerce").fillna(0.0)
    distance = pd.to_numeric(frame.get("distance_to_tss", 0.0), errors="coerce").abs()
    frame["distance_log1p_abs"] = np.log1p(distance.fillna(0.0))
    frame["distance_bin"] = pd.cut(
        distance.fillna(0.0),
        bins=[0, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, np.inf],
        labels=["0-10kb", "10-25kb", "25-50kb", "50-100kb", "100-250kb", "250-500kb", "500kb-1Mb", ">1Mb"],
        include_lowest=True,
    ).astype(str)
    rows = []
    source_columns = set(frame.columns)
    for feature, role in FEATURE_ROLE_MAP.items():
        if feature not in frame.columns:
            frame[feature] = 0.0
        values = pd.to_numeric(frame[feature], errors="coerce").fillna(0.0)
        nonzero = float(values.ne(0.0).mean())
        positive = frame.label_value.astype(int).eq(1)
        delta_auprc, delta_logloss, delta_brier = _delta_after_s0(frame, feature)
        null_delta = _matched_null_delta(frame, feature, config.random_seed, config.n_bootstrap)
        corr_distance = _pearson(values, frame.distance_log1p_abs)
        corr_abc = _pearson(values, frame.get("abc_score", pd.Series(0.0, index=frame.index)))
        corr_promoter = _pearson(values, frame.get("promoter_proximal_flag", pd.Series(0.0, index=frame.index)))
        artifact = role == "artifact_only"
        reasons = []
        if artifact:
            status = "ARTIFACT_ONLY"
            reasons.append("artifact_only_feature_forbidden_from_primary")
        elif nonzero < config.min_feature_nonzero_rate:
            status = "FAIL_LOW_COVERAGE"
            reasons.append("nonzero_rate_below_threshold")
        elif any(
            np.isfinite(value) and abs(value) > threshold
            for value, threshold in (
                (corr_distance, config.max_abs_corr_with_distance),
                (corr_abc, config.max_abs_corr_with_abc),
                (corr_promoter, config.max_abs_corr_with_promoter),
            )
        ):
            status = "FAIL_COLLINEARITY"
            reasons.append("collinear_with_distance_abc_or_promoter")
        elif not np.isfinite(delta_auprc) or delta_auprc <= config.min_residual_association:
            status = "FAIL_NO_RESIDUAL_SIGNAL"
            reasons.append("no_positive_residual_association_after_s0")
        elif np.isfinite(null_delta) and delta_auprc <= null_delta:
            status = "FAIL_NULL_CONTROL"
            reasons.append("matched_null_explains_signal")
        else:
            status = _pass_status_for_role(role)
            if role in LEGACY_FEATURE_ROLES:
                reasons.append("legacy_feature_not_sufficient_for_v4_primary_residual")
            elif role == "contact_support_or_gate":
                reasons.append("contact_is_gate_or_support_not_variant_effect_residual")
        allowed_primary = status in {"PASS_NEW_RESIDUAL_PRIMARY", "PASS_NEW_RESIDUAL_SECONDARY"} and role in NEW_RESIDUAL_PRIMARY_ROLES
        rows.append(
            {
                "feature_name": feature,
                "feature_group": role,
                "feature_role": role,
                "source_column_present": feature in source_columns,
                "nonmissing_rate": float(pd.to_numeric(frame[feature], errors="coerce").notna().mean())
                if feature in source_columns
                else 0.0,
                "nonzero_rate": nonzero,
                "positive_mean": float(values.loc[positive].mean()) if positive.any() else math.nan,
                "nonhit_mean": float(values.loc[~positive].mean()) if (~positive).any() else math.nan,
                "correlation_with_distance": corr_distance,
                "correlation_with_abc": corr_abc,
                "correlation_with_re2g": math.nan,
                "correlation_with_promoter": corr_promoter,
                "correlation_with_gene_degree": _pearson(values, frame.get("promoter_degree", pd.Series(0.0, index=frame.index))),
                "correlation_with_assay_depth": _pearson(values, frame.get("assay_depth", pd.Series(0.0, index=frame.index))),
                "residual_label_association_after_s0": _pearson(values, frame.label_value.astype(float) - _sigmoid(frame.s0_score.to_numpy(float))),
                "distance_bin_matched_delta_auprc": _distance_matched_delta(frame, feature),
                "conditional_delta_logloss": delta_logloss,
                "conditional_delta_brier": delta_brier,
                "matched_null_delta_auprc": null_delta,
                "conditional_delta_auprc": delta_auprc,
                "artifact_only_flag": artifact,
                "legacy_feature_flag": role in LEGACY_FEATURE_ROLES,
                "new_residual_candidate_flag": role in NEW_RESIDUAL_PRIMARY_ROLES,
                "allowed_in_primary_model_b": allowed_primary,
                "audit_status": status,
                "exclusion_reason": ";".join(reasons),
            }
        )
    return pd.DataFrame(rows)
