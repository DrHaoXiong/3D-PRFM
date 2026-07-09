from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .config import V4Config
from .schemas import SUPERVISED_LABEL_STATUSES


BASELINE_FEATURES = (
    "distance_log1p_abs",
    "distance_rank",
    "nearest_tss_flag",
    "promoter_proximal_flag",
    "abc_score",
    "abc_missing_indicator",
    "abc_rank_within_query",
    "re2g_score",
    "re2g_missing_indicator",
    "candidate_gene_count",
)

BASELINE_FEATURE_GROUPS = {
    "distance": ("distance_log1p_abs", "distance_rank"),
    "promoter/TSS": ("nearest_tss_flag", "promoter_proximal_flag"),
    "ABC": ("abc_score", "abc_missing_indicator", "abc_rank_within_query"),
    "rE2G": ("re2g_score", "re2g_missing_indicator"),
    "annotation/activity": (),
}


@dataclass(frozen=True)
class BaselineS0Result:
    oof_scores: pd.DataFrame
    heldout_scores: pd.DataFrame
    calibration_report: pd.DataFrame
    feature_coefficients: pd.DataFrame
    split_registry: pd.DataFrame
    leakage_audit: pd.DataFrame


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    result = np.empty_like(values)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)
    return result


def _feature_frame(universe: pd.DataFrame) -> pd.DataFrame:
    values = universe.copy()
    out = pd.DataFrame(index=values.index)
    distance = pd.to_numeric(values.get("distance_to_tss", np.nan), errors="coerce").abs()
    out["distance_log1p_abs"] = np.log1p(distance.fillna(distance.median() if distance.notna().any() else 0.0))
    out["distance_rank"] = pd.to_numeric(values.get("distance_rank", 0.0), errors="coerce").fillna(0.0)
    out["nearest_tss_flag"] = values.get("nearest_tss_flag", False).astype(float)
    out["promoter_proximal_flag"] = values.get("promoter_proximal_flag", False).astype(float)
    out["abc_score"] = pd.to_numeric(values.get("abc_score", 0.0), errors="coerce").fillna(0.0)
    out["abc_missing_indicator"] = (~values.get("abc_available", False).astype(bool)).astype(float)
    out["abc_rank_within_query"] = pd.to_numeric(values.get("abc_rank", 0.0), errors="coerce").fillna(0.0)
    out["re2g_score"] = pd.to_numeric(values.get("re2g_score", 0.0), errors="coerce").fillna(0.0)
    out["re2g_missing_indicator"] = (~values.get("re2g_available", False).astype(bool)).astype(float)
    out["candidate_gene_count"] = pd.to_numeric(values.get("candidate_gene_count", 0.0), errors="coerce").fillna(0.0)
    return out.loc[:, BASELINE_FEATURES]


def _standardize(train_x: pd.DataFrame, test_x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0).to_numpy(float)
    scale = train_x.std(axis=0).replace(0.0, 1.0).fillna(1.0).to_numpy(float)
    return (
        (train_x.to_numpy(float) - mean) / scale,
        (test_x.to_numpy(float) - mean) / scale,
        mean,
        scale,
    )


def _fallback_score(frame: pd.DataFrame) -> pd.Series:
    distance = pd.to_numeric(frame.get("distance_to_tss", 0.0), errors="coerce").abs().fillna(0.0)
    return -np.log1p(distance)


def _fit_predict(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    test_x: pd.DataFrame,
    *,
    seed: int,
) -> tuple[np.ndarray, dict[str, float], bool]:
    if train_y.nunique() < 2 or train_x.empty or test_x.empty:
        return np.repeat(math.nan, len(test_x)), {}, False
    x_train, x_test, _, _ = _standardize(train_x, test_x)
    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=2000,
        random_state=seed,
    )
    model.fit(x_train, train_y.astype(int).to_numpy())
    coefs = {name: float(value) for name, value in zip(BASELINE_FEATURES, model.coef_[0], strict=True)}
    coefs["intercept"] = float(model.intercept_[0])
    return model.decision_function(x_test), coefs, True


def _fold_map(query_ids: pd.Series, n_folds: int, seed: int) -> dict[str, int]:
    unique = np.asarray(sorted(query_ids.astype(str).unique()), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    folds = max(1, min(n_folds, len(unique)))
    return {str(query): int(i % folds) for i, query in enumerate(unique)}


def fit_foldwise_s0(
    config: V4Config,
    label_registry: pd.DataFrame,
    universe: pd.DataFrame,
) -> BaselineS0Result:
    merged = universe.merge(
        label_registry.loc[:, ["pair_id", "label_status", "label_value", "split_group", "leakage_group"]],
        on="pair_id",
        how="left",
    )
    supervised = merged.loc[merged.label_status.isin(SUPERVISED_LABEL_STATUSES)].copy()
    x = _feature_frame(supervised)
    supervised["s0_score"] = _fallback_score(supervised)
    supervised["s0_probability"] = _sigmoid(supervised.s0_score.to_numpy(float))
    supervised["s0_fold"] = -1
    supervised["s0_status"] = "fallback_distance"
    train_mask = ~supervised.split_group.astype(str).eq("heldout")
    heldout_mask = supervised.split_group.astype(str).eq("heldout")
    fold_rows = []
    coef_rows = []
    fold_map = _fold_map(supervised.loc[train_mask, "query_id"], 5, config.random_seed)
    supervised.loc[train_mask, "s0_fold"] = supervised.loc[train_mask, "query_id"].astype(str).map(fold_map)
    for fold in sorted(supervised.loc[train_mask, "s0_fold"].dropna().unique()):
        test = train_mask & supervised.s0_fold.eq(fold)
        train = train_mask & ~supervised.s0_fold.eq(fold)
        scores, coefs, fit = _fit_predict(x.loc[train], supervised.loc[train, "label_value"], x.loc[test], seed=config.random_seed)
        if fit:
            supervised.loc[test, "s0_score"] = scores
            supervised.loc[test, "s0_probability"] = _sigmoid(scores)
            supervised.loc[test, "s0_status"] = "oof_l2_logistic"
            for feature, value in coefs.items():
                coef_rows.append({"split": f"fold_{int(fold)}", "feature": feature, "coefficient": value})
        fold_rows.append(
            {
                "fold": int(fold),
                "train_pair_count": int(train.sum()),
                "test_pair_count": int(test.sum()),
                "fit_status": "fit" if fit else "fallback_distance",
            }
        )
    if bool(heldout_mask.any()):
        scores, coefs, fit = _fit_predict(
            x.loc[train_mask],
            supervised.loc[train_mask, "label_value"],
            x.loc[heldout_mask],
            seed=config.random_seed,
        )
        if fit:
            supervised.loc[heldout_mask, "s0_score"] = scores
            supervised.loc[heldout_mask, "s0_probability"] = _sigmoid(scores)
            supervised.loc[heldout_mask, "s0_status"] = "heldout_l2_logistic"
            for feature, value in coefs.items():
                coef_rows.append({"split": "heldout_model", "feature": feature, "coefficient": value})
    oof = supervised.loc[train_mask].copy()
    heldout = supervised.loc[heldout_mask].copy()
    calibration = (
        supervised.groupby(["split_group", "s0_status"], sort=False)
        .agg(
            pair_count=("pair_id", "size"),
            positive_count=("label_value", "sum"),
            mean_probability=("s0_probability", "mean"),
        )
        .reset_index()
    )
    split_registry = supervised.loc[:, ["pair_id", "query_id", "split_group", "s0_fold", "leakage_group"]].copy()
    leakage = split_registry.groupby("query_id", sort=False).split_group.nunique().reset_index()
    leakage["leakage_issue"] = leakage.split_group.gt(1)
    return BaselineS0Result(
        oof_scores=oof,
        heldout_scores=heldout,
        calibration_report=calibration,
        feature_coefficients=pd.DataFrame(coef_rows),
        split_registry=split_registry,
        leakage_audit=leakage,
    )


def summarize_s0_feature_groups(universe: pd.DataFrame, feature_coefficients: pd.DataFrame) -> pd.DataFrame:
    coef_features = set(feature_coefficients.feature.astype(str)) if not feature_coefficients.empty else set()
    rows = []
    def _numeric(name: str, default: float = 0.0) -> pd.Series:
        if name in universe.columns:
            return pd.to_numeric(universe[name], errors="coerce").fillna(default)
        return pd.Series(default, index=universe.index)

    availability = {
        "distance": float(pd.to_numeric(universe.get("distance_to_tss", pd.Series(dtype=float)), errors="coerce").notna().mean())
        if not universe.empty
        else 0.0,
        "promoter/TSS": float(
            universe.get("nearest_tss_flag", pd.Series(False, index=universe.index)).fillna(False).astype(bool).mean()
            if not universe.empty
            else 0.0
        ),
        "ABC": float(universe.get("abc_available", pd.Series(False, index=universe.index)).fillna(False).astype(bool).mean())
        if not universe.empty
        else 0.0,
        "rE2G": float(universe.get("re2g_available", pd.Series(False, index=universe.index)).fillna(False).astype(bool).mean())
        if not universe.empty
        else 0.0,
        "annotation/activity": float(
            (
                _numeric("ccre_gene_link").gt(0.0)
                | _numeric("enhancer_gene_link").gt(0.0)
                | _numeric("enhancer_activity_log1p").gt(0.0)
            ).mean()
        )
        if not universe.empty
        else 0.0,
    }
    for group, features in BASELINE_FEATURE_GROUPS.items():
        in_baseline = bool(features)
        used = in_baseline and bool(set(features) & coef_features) and availability.get(group, 0.0) > 0.0
        if not in_baseline:
            reason = "not_in_s0_baseline_by_design"
        elif availability.get(group, 0.0) <= 0.0:
            reason = "feature_group_unavailable_in_current_run"
        elif not set(features) & coef_features:
            reason = "baseline_model_fallback_or_no_nonzero_coefficient_recorded"
        else:
            reason = ""
        rows.append(
            {
                "s0_feature_group": group,
                "features": ";".join(features),
                "available_fraction": availability.get(group, 0.0),
                "included_in_s0_design": in_baseline,
                "used_in_model": used,
                "reason_if_not_used": reason,
            }
        )
    return pd.DataFrame(rows)
