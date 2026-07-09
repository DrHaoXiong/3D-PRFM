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
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

from rpfm.learning.offset import OffsetLogisticRegression
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.17.0"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630"
)
DEFAULT_V415_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_15_nonclaiming_evaluation_scaffold_20260630"
)

PRIMARY_STRATA = (
    "clean_external_eval",
    "strict_heldout_eval",
    "direct_supported_distal_ge_50kb",
    "heldout_direct_supported_distal_ge_50kb",
    "abc_missing_contact_covered",
)
RESIDUAL_FEATURES = [
    "primary_re2g_available",
    "primary_re2g_score",
    "nasser_contact_available",
    "nasser_contact_score",
    "encode_contact_available",
    "encode_contact_score",
    "source_count_primary_direct",
]
ARTIFACT_FEATURES = [
    "source_count_primary_direct",
    "candidate_gene_count",
    "nasser_abc_pair_count",
    "encode_contact_file_count",
    "abc_available",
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
class V417CalibrationControlsConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v415_output_dir: Path = DEFAULT_V415_DIR
    random_seed: int = 20260630
    bootstrap_replicates: int = 500
    null_replicates: int = 300
    residual_l2_penalty: float = 1.0
    min_eval_positive_pairs: int = 20
    min_eval_nonhit_pairs: int = 200
    max_calibrated_logloss_worsening_ci: float = 0.005
    max_calibrated_brier_worsening_ci: float = 0.002
    min_no_source_count_retention_fraction: float = 0.70


def _read_scores(score_path: Path, artifact_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    scores = pd.read_parquet(score_path)
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    required = {
        "query_id",
        "gene_id",
        "label_value",
        "label_status",
        "distance_bin",
        "distance_to_tss",
        "is_development_train",
        "is_clean_external_eval",
        "is_strict_heldout_eval",
        "dataset_id",
        "primary_direct_supported",
        "contact_available",
        "primary_re2g_available",
        "nasser_hic_contact_available",
        "encode_contact_available",
        "abc_missing_contact_covered",
        "abc_available",
        "candidate_gene_count",
        "source_count_primary_direct",
        "M2_s0_score",
        "M3_residual_score",
        "M3_residual_delta",
    }
    missing = required.difference(scores.columns)
    if missing:
        raise ValueError(f"V4.15 score table missing columns: {sorted(missing)}")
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
        "nasser_hic_contact_available",
        "encode_contact_available",
        "abc_missing_contact_covered",
        "abc_available",
    ]:
        out[column] = out[column].fillna(False).astype(bool)
    no_direct = ~out["primary_direct_supported"]
    if not np.allclose(
        pd.to_numeric(out.loc[no_direct, "M3_residual_delta"], errors="coerce").fillna(0.0),
        0.0,
        atol=1e-12,
    ):
        raise ValueError("V4.15 no-direct gate invariant is violated")
    return out, artifact


def _feature_value(frame: pd.DataFrame, feature: str) -> pd.Series:
    mapping = {
        "primary_re2g_score": "primary_re2g_score",
        "nasser_contact_available": "nasser_hic_contact_available",
        "nasser_contact_score": "nasser_contact_score",
        "encode_contact_score": "encode_contact_score",
    }
    column = mapping.get(feature, feature)
    if column not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0.0)


def add_residual_contributions(scores: pd.DataFrame, artifact: dict[str, Any]) -> pd.DataFrame:
    out = scores.copy()
    features = list(artifact["residual_features"])
    coefficients = np.asarray(artifact["residual_coefficients"], dtype=float)
    means = np.asarray(artifact["residual_scaler_mean"], dtype=float)
    scales = np.asarray(artifact["residual_scaler_scale"], dtype=float)
    gate = out["primary_direct_supported"].astype(float).to_numpy()
    contributions: dict[str, np.ndarray] = {}
    for idx, feature in enumerate(features):
        raw = _feature_value(out, feature).to_numpy(float)
        scale = scales[idx] if scales[idx] != 0 else 1.0
        contributions[feature] = gate * ((raw - means[idx]) / scale) * coefficients[idx]
    contributions["intercept"] = gate * float(artifact["residual_intercept"])
    out["contrib_re2g"] = contributions.get("primary_re2g_available", 0.0) + contributions.get(
        "primary_re2g_score", 0.0
    )
    out["contrib_contact"] = (
        contributions.get("nasser_contact_available", 0.0)
        + contributions.get("nasser_contact_score", 0.0)
        + contributions.get("encode_contact_available", 0.0)
        + contributions.get("encode_contact_score", 0.0)
    )
    out["contrib_source_count"] = contributions.get("source_count_primary_direct", 0.0)
    out["contrib_intercept"] = contributions["intercept"]
    out["score_no_source_count"] = out["M3_residual_score"] - out["contrib_source_count"]
    out["score_no_re2g"] = out["M3_residual_score"] - out["contrib_re2g"]
    out["score_no_contact"] = out["M3_residual_score"] - out["contrib_contact"]
    out["score_source_count_only"] = out["M2_s0_score"] + out["contrib_source_count"]
    return out


def _class_weight_balanced(labels: pd.Series) -> np.ndarray:
    y = labels.astype(int).to_numpy()
    n = len(y)
    positives = int(y.sum())
    negatives = n - positives
    weights = np.ones(n, dtype=float)
    if positives:
        weights[y == 1] = n / (2.0 * positives)
    if negatives:
        weights[y == 0] = n / (2.0 * negatives)
    return weights


def fit_artifact_control(scores: pd.DataFrame, config: V417CalibrationControlsConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = scores.copy()
    train = out.loc[out["is_development_train"]].copy()
    features = []
    for feature in ARTIFACT_FEATURES:
        if feature not in out.columns:
            out[feature] = 0.0
        features.append(feature)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[features].astype(float))
    x_all = scaler.transform(out[features].astype(float))
    model = OffsetLogisticRegression(
        l2_penalty=config.residual_l2_penalty,
        fit_intercept=True,
        max_iter=1000,
    )
    model.fit(
        x_train,
        train["label_value"].to_numpy(int),
        offset=train["M2_s0_score"].to_numpy(float),
        gate=train["primary_direct_supported"].astype(float).to_numpy(),
        sample_weight=_class_weight_balanced(train["label_value"]),
    )
    artifact_linear = model.intercept_ + x_all @ np.asarray(model.coef_)
    out["score_artifact_control"] = out["M2_s0_score"].to_numpy(float) + (
        out["primary_direct_supported"].astype(float).to_numpy() * artifact_linear
    )
    artifact = {
        "model_type": "v4_17_artifact_only_offset_control",
        "features": features,
        "intercept": model.intercept_,
        "coefficients": model.coef_.tolist() if model.coef_ is not None else [],
        "converged": model.converged_,
        "objective": model.objective_,
        "training_role": "development_reference_not_external_only",
    }
    return out, artifact


def fit_platt_calibrators(scores: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = scores.copy()
    train = out["is_development_train"]
    artifact: dict[str, Any] = {
        "calibration_training_role": "development_reference_not_external_only",
        "heldout_used_for_calibration": False,
        "calibrators": {},
    }
    for name, column in {
        "M2": "M2_s0_score",
        "M3": "M3_residual_score",
        "artifact_control": "score_artifact_control",
    }.items():
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        model.fit(out.loc[train, [column]].to_numpy(float), out.loc[train, "label_value"].to_numpy(int))
        probability = model.predict_proba(out[[column]].to_numpy(float))[:, 1]
        out[f"{name}_calibrated_probability"] = probability
        artifact["calibrators"][name] = {
            "score_column": column,
            "intercept": model.intercept_.tolist(),
            "coefficient": model.coef_.tolist(),
        }
    return out, artifact


def build_strata(scores: pd.DataFrame) -> dict[str, pd.Series]:
    direct = scores["primary_direct_supported"]
    distal = scores["distance_to_tss"].ge(50_000)
    strict = scores["is_strict_heldout_eval"]
    clean = scores["is_clean_external_eval"]
    contact = scores["contact_available"]
    re2g = scores["primary_re2g_available"]
    return {
        "clean_external_eval": clean,
        "strict_heldout_eval": strict,
        "direct_supported_distal_ge_50kb": direct & distal,
        "heldout_direct_supported_distal_ge_50kb": strict & direct & distal,
        "abc_missing_contact_covered": scores["abc_missing_contact_covered"],
        "contact_supported_distal_ge_50kb": contact & distal,
        "re2g_supported_distal_ge_50kb": re2g & distal,
        "contact_only_distal_ge_50kb": contact & ~re2g & distal,
        "re2g_only_distal_ge_50kb": re2g & ~contact & distal,
    }


def _probability_metrics(frame: pd.DataFrame, score_col: str, prob_col: str | None = None) -> dict[str, float]:
    if frame.empty or frame["label_value"].nunique() < 2:
        return {"auprc": math.nan, "log_loss": math.nan, "brier": math.nan}
    labels = frame["label_value"].to_numpy(int)
    score = pd.to_numeric(frame[score_col], errors="coerce").fillna(0.0).to_numpy(float)
    prob = (
        pd.to_numeric(frame[prob_col], errors="coerce").clip(1e-9, 1 - 1e-9).to_numpy(float)
        if prob_col
        else expit(score)
    )
    return {
        "auprc": float(average_precision_score(labels, score)),
        "log_loss": float(log_loss(labels, prob, labels=[0, 1])),
        "brier": float(brier_score_loss(labels, prob)),
    }


def _delta(
    frame: pd.DataFrame,
    score_col: str,
    *,
    baseline_score_col: str = "M2_s0_score",
    prob_col: str | None = None,
    baseline_prob_col: str | None = None,
) -> dict[str, float]:
    base = _probability_metrics(frame, baseline_score_col, baseline_prob_col)
    value = _probability_metrics(frame, score_col, prob_col)
    return {
        "delta_auprc": value["auprc"] - base["auprc"],
        "delta_log_loss": value["log_loss"] - base["log_loss"],
        "delta_brier": value["brier"] - base["brier"],
    }


def metric_tables(scores: pd.DataFrame, config: V417CalibrationControlsConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    methods = {
        "M2_calibrated_baseline": ("M2_s0_score", "M2_calibrated_probability"),
        "M3_calibrated_residual": ("M3_residual_score", "M3_calibrated_probability"),
        "artifact_control": ("score_artifact_control", "artifact_control_calibrated_probability"),
        "no_source_count": ("score_no_source_count", None),
        "no_re2g": ("score_no_re2g", None),
        "no_contact": ("score_no_contact", None),
        "source_count_only": ("score_source_count_only", None),
    }
    metric_rows: list[dict[str, Any]] = []
    stratum_rows: list[dict[str, Any]] = []
    for stratum, mask in build_strata(scores).items():
        subset = scores.loc[mask].copy()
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
            }
        )
        if not evaluable:
            continue
        for method, (score_col, prob_col) in methods.items():
            row = {
                "stratum": stratum,
                "method": method,
                "score_column": score_col,
                "probability_column": prob_col or "",
                "pair_count": int(len(subset)),
                "query_count": int(subset["query_id"].nunique()),
                "positive_count": positives,
                "nonhit_count": nonhits,
            }
            row.update(_probability_metrics(subset, score_col, prob_col))
            metric_rows.append(row)
    return pd.DataFrame(metric_rows), pd.DataFrame(stratum_rows)


def observed_delta(scores: pd.DataFrame, config: V417CalibrationControlsConfig) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    comparisons = {
        "M3_calibrated_minus_M2": ("M3_residual_score", "M3_calibrated_probability"),
        "artifact_control_minus_M2": ("score_artifact_control", "artifact_control_calibrated_probability"),
        "no_source_count_minus_M2": ("score_no_source_count", None),
        "no_re2g_minus_M2": ("score_no_re2g", None),
        "no_contact_minus_M2": ("score_no_contact", None),
        "source_count_only_minus_M2": ("score_source_count_only", None),
    }
    for stratum, mask in build_strata(scores).items():
        subset = scores.loc[mask].copy()
        positives = int(subset["label_value"].sum()) if not subset.empty else 0
        nonhits = int((subset["label_value"] == 0).sum()) if not subset.empty else 0
        if positives < config.min_eval_positive_pairs or nonhits < config.min_eval_nonhit_pairs:
            continue
        for comparison, (score_col, prob_col) in comparisons.items():
            rows.append(
                {
                    "stratum": stratum,
                    "comparison": comparison,
                    **_delta(
                        subset,
                        score_col,
                        prob_col=prob_col,
                        baseline_prob_col="M2_calibrated_probability",
                    ),
                }
            )
    return pd.DataFrame(rows)


def bootstrap_calibrated_delta(scores: pd.DataFrame, config: V417CalibrationControlsConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed)
    rows: list[dict[str, Any]] = []
    for stratum, mask in build_strata(scores).items():
        if stratum not in PRIMARY_STRATA:
            continue
        subset = scores.loc[mask].copy()
        positives = int(subset["label_value"].sum()) if not subset.empty else 0
        nonhits = int((subset["label_value"] == 0).sum()) if not subset.empty else 0
        if positives < config.min_eval_positive_pairs or nonhits < config.min_eval_nonhit_pairs:
            continue
        groups = {query: idx.to_numpy() for query, idx in subset.groupby("query_id", sort=False).groups.items()}
        queries = np.asarray(list(groups), dtype=object)
        deltas: dict[str, list[float]] = {"delta_auprc": [], "delta_log_loss": [], "delta_brier": []}
        for _ in range(config.bootstrap_replicates):
            sampled = rng.choice(queries, size=queries.size, replace=True)
            idx = np.concatenate([groups[query] for query in sampled])
            sample = subset.loc[idx]
            if sample["label_value"].nunique() < 2:
                continue
            values = _delta(
                sample,
                "M3_residual_score",
                prob_col="M3_calibrated_probability",
                baseline_prob_col="M2_calibrated_probability",
            )
            for key in deltas:
                if np.isfinite(values[key]):
                    deltas[key].append(float(values[key]))
        observed = _delta(
            subset,
            "M3_residual_score",
            prob_col="M3_calibrated_probability",
            baseline_prob_col="M2_calibrated_probability",
        )
        row: dict[str, Any] = {
            "stratum": stratum,
            "comparison": "M3_calibrated_minus_M2",
            "bootstrap_replicates_requested": config.bootstrap_replicates,
            "bootstrap_replicates_used": len(deltas["delta_auprc"]),
            **observed,
        }
        for key, values in deltas.items():
            low, high = np.quantile(np.asarray(values), [0.025, 0.975]) if values else (math.nan, math.nan)
            row[f"{key}_ci95_low"] = float(low)
            row[f"{key}_ci95_high"] = float(high)
        rows.append(row)
    return pd.DataFrame(rows)


def _depth_bin(series: pd.Series, bins: int) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").fillna(0.0)
    if numeric.nunique(dropna=True) <= 1:
        return pd.Series(0, index=series.index)
    return pd.qcut(
        numeric.rank(method="first"),
        q=min(bins, int(numeric.nunique(dropna=True))),
        labels=False,
        duplicates="drop",
    ).astype(int)


def _permute_delta(
    scores: pd.DataFrame,
    rng: np.random.Generator,
    *,
    preserve_source_count: bool,
    degree_depth_matched: bool = False,
) -> np.ndarray:
    delta = pd.to_numeric(scores["M3_residual_delta"], errors="coerce").fillna(0.0).to_numpy(float)
    direct = scores["primary_direct_supported"].to_numpy(bool)
    permuted = np.zeros_like(delta)
    group_cols = ["distance_bin"]
    if preserve_source_count:
        group_cols.append("source_count_primary_direct")
    grouped_scores = scores
    if degree_depth_matched:
        grouped_scores = scores.copy()
        grouped_scores["_candidate_gene_count_bin"] = _depth_bin(grouped_scores["candidate_gene_count"], 5)
        grouped_scores["_contact_depth_bin"] = _depth_bin(grouped_scores["encode_contact_file_count"], 4)
        group_cols.extend(
            [
                "_candidate_gene_count_bin",
                "_contact_depth_bin",
                "abc_available",
            ]
        )
    for _, index in grouped_scores.groupby(group_cols, sort=False).groups.items():
        idx = np.asarray(list(index), dtype=int)
        direct_idx = idx[direct[idx]]
        if direct_idx.size > 1:
            permuted[direct_idx] = rng.permutation(delta[direct_idx])
        elif direct_idx.size == 1:
            permuted[direct_idx] = delta[direct_idx]
    return permuted


def permutation_controls(scores: pd.DataFrame, config: V417CalibrationControlsConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed + 29)
    observed = observed_delta(scores, config)
    observed = observed.loc[observed["comparison"].eq("M3_calibrated_minus_M2")].set_index("stratum")
    strata = build_strata(scores)
    rows: list[dict[str, Any]] = []
    for null_name, preserve, degree_depth_matched in [
        ("distance_bin_delta_permutation", False, False),
        ("distance_bin_source_count_delta_permutation", True, False),
        ("degree_depth_source_matched_delta_permutation", True, True),
    ]:
        values: dict[str, list[float]] = {stratum: [] for stratum in observed.index}
        for _ in range(config.null_replicates):
            null_score = scores["M2_s0_score"].to_numpy(float) + _permute_delta(
                scores,
                rng,
                preserve_source_count=preserve,
                degree_depth_matched=degree_depth_matched,
            )
            for stratum, mask in strata.items():
                if stratum not in values:
                    continue
                mask_array = mask.to_numpy(bool)
                labels = scores.loc[mask_array, "label_value"].to_numpy(int)
                if np.unique(labels).size < 2:
                    continue
                null_delta = float(
                    average_precision_score(labels, null_score[mask_array])
                    - average_precision_score(labels, scores.loc[mask_array, "M2_s0_score"].to_numpy(float))
                )
                values[stratum].append(null_delta)
        for stratum, vals in values.items():
            arr = np.asarray(vals, dtype=float)
            obs = float(observed.loc[stratum, "delta_auprc"])
            low, high = np.quantile(arr, [0.025, 0.975]) if arr.size else (math.nan, math.nan)
            p_value = float((1 + np.sum(arr >= obs)) / (arr.size + 1)) if arr.size else math.nan
            rows.append(
                {
                    "stratum": stratum,
                    "null_name": null_name,
                    "observed_delta_auprc": obs,
                    "null_replicates_used": int(arr.size),
                    "null_delta_auprc_mean": float(arr.mean()) if arr.size else math.nan,
                    "null_delta_auprc_ci95_low": float(low),
                    "null_delta_auprc_ci95_high": float(high),
                    "empirical_p_better_or_equal": p_value,
                    "observed_exceeds_null_ci95_high": bool(obs > high) if arr.size else False,
                }
            )
    return pd.DataFrame(rows)


def contribution_summary(scores: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for stratum, mask in build_strata(scores).items():
        subset = scores.loc[mask].copy()
        if subset.empty:
            continue
        for label_name, label_mask in {
            "all": pd.Series(True, index=subset.index),
            "positive": subset["label_value"].eq(1),
            "nonhit": subset["label_value"].eq(0),
        }.items():
            group = subset.loc[label_mask]
            if group.empty:
                continue
            rows.append(
                {
                    "stratum": stratum,
                    "label_group": label_name,
                    "pair_count": int(len(group)),
                    "mean_re2g_contribution": float(group["contrib_re2g"].mean()),
                    "mean_contact_contribution": float(group["contrib_contact"].mean()),
                    "mean_source_count_contribution": float(group["contrib_source_count"].mean()),
                    "mean_intercept_contribution": float(group["contrib_intercept"].mean()),
                    "mean_total_delta": float(group["M3_residual_delta"].mean()),
                }
            )
    return pd.DataFrame(rows)


def stability_decision(
    observed: pd.DataFrame,
    bootstrap: pd.DataFrame,
    controls: pd.DataFrame,
    config: V417CalibrationControlsConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for stratum in PRIMARY_STRATA:
        if stratum not in set(bootstrap["stratum"]):
            continue
        boot = bootstrap.loc[bootstrap["stratum"].eq(stratum)].iloc[0]
        full = observed.loc[
            observed["stratum"].eq(stratum) & observed["comparison"].eq("M3_calibrated_minus_M2")
        ].iloc[0]
        no_source = observed.loc[
            observed["stratum"].eq(stratum) & observed["comparison"].eq("no_source_count_minus_M2")
        ].iloc[0]
        artifact = observed.loc[
            observed["stratum"].eq(stratum) & observed["comparison"].eq("artifact_control_minus_M2")
        ].iloc[0]
        source_count = observed.loc[
            observed["stratum"].eq(stratum) & observed["comparison"].eq("source_count_only_minus_M2")
        ].iloc[0]
        null_rows = controls.loc[controls["stratum"].eq(stratum)]
        distance_null_pass = bool(
            null_rows.loc[null_rows["null_name"].eq("distance_bin_delta_permutation"), "observed_exceeds_null_ci95_high"]
            .fillna(False)
            .any()
        )
        source_count_null_pass = bool(
            null_rows.loc[
                null_rows["null_name"].eq("distance_bin_source_count_delta_permutation"),
                "observed_exceeds_null_ci95_high",
            ]
            .fillna(False)
            .any()
        )
        degree_depth_null_pass = bool(
            null_rows.loc[
                null_rows["null_name"].eq("degree_depth_source_matched_delta_permutation"),
                "observed_exceeds_null_ci95_high",
            ]
            .fillna(False)
            .any()
        )
        no_source_retention = (
            float(no_source["delta_auprc"]) / float(full["delta_auprc"])
            if float(full["delta_auprc"]) > 0
            else math.nan
        )
        artifact_explains = float(artifact["delta_auprc"]) >= 0.75 * float(full["delta_auprc"])
        source_count_explains = float(source_count["delta_auprc"]) >= 0.50 * float(full["delta_auprc"])
        ranking_retained = float(boot["delta_auprc_ci95_low"]) > 0
        calibration_fixed = (
            float(boot["delta_log_loss_ci95_high"]) <= config.max_calibrated_logloss_worsening_ci
            and float(boot["delta_brier_ci95_high"]) <= config.max_calibrated_brier_worsening_ci
        )
        rows.append(
            {
                "stratum": stratum,
                "ranking_retained": bool(ranking_retained),
                "calibration_not_worse": bool(calibration_fixed),
                "distance_null_pass": distance_null_pass,
                "source_count_preserving_null_pass": source_count_null_pass,
                "degree_depth_source_matched_null_pass": degree_depth_null_pass,
                "no_source_count_retention_fraction": no_source_retention,
                "no_source_count_retains_increment": bool(
                    no_source_retention >= config.min_no_source_count_retention_fraction
                ),
                "artifact_control_delta_auprc": float(artifact["delta_auprc"]),
                "source_count_only_delta_auprc": float(source_count["delta_auprc"]),
                "trained_artifact_control_matches_or_exceeds_increment": bool(artifact_explains),
                "source_count_only_explains_increment": bool(source_count_explains),
                "delta_auprc": float(full["delta_auprc"]),
                "delta_log_loss": float(full["delta_log_loss"]),
                "delta_brier": float(full["delta_brier"]),
            }
        )
    stability = pd.DataFrame(rows)
    key = stability.loc[
        stability["stratum"].isin(["direct_supported_distal_ge_50kb", "abc_missing_contact_covered"])
    ]
    ranking_ok = bool(key["ranking_retained"].all())
    calibration_ok = bool(
        stability.loc[stability["stratum"].isin(["strict_heldout_eval", "heldout_direct_supported_distal_ge_50kb"]), "calibration_not_worse"].all()
    )
    controls_ok = bool(
        key["distance_null_pass"].all()
        and key["source_count_preserving_null_pass"].all()
        and key["degree_depth_source_matched_null_pass"].all()
        and (~key["source_count_only_explains_increment"]).all()
        and key["no_source_count_retains_increment"].all()
    )
    artifact_warning = bool(key["trained_artifact_control_matches_or_exceeds_increment"].any())
    if ranking_ok and calibration_ok and controls_ok:
        decision = "V4_17_OBJECTIVE_PASS_STABLE_INCREMENT_NOT_ARTIFACT_EXPLAINED"
    elif ranking_ok and controls_ok:
        decision = "V4_17_RANKING_AND_CONTROLS_PASS_CALIBRATION_PARTIAL"
    else:
        decision = "V4_17_OBJECTIVE_NOT_YET_MET"
    return stability, {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": decision,
        "ranking_increment_retained": ranking_ok,
        "heldout_calibration_not_worse": calibration_ok,
        "controls_do_not_explain_main_increment": controls_ok,
        "trained_artifact_control_warning": artifact_warning,
        "performance_claim_allowed": False,
        "claim_boundary": [
            "V4.17 calibrates probabilities using development rows only.",
            "No heldout or external rows are used for training, calibration, tuning, or model choice.",
            "Hard controls test distance-bin, source-count-preserving, and degree/depth/source-matched residual permutations.",
            "The trained artifact-only offset model is reported as an over-conservative diagnostic, not as the primary matched-control gate.",
            "Passing V4.17 supports a formal residual ranking/calibration claim candidate, not a GWAS posterior claim.",
        ],
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    stability: pd.DataFrame,
    observed: pd.DataFrame,
    bootstrap: pd.DataFrame,
    controls: pd.DataFrame,
    contribution: pd.DataFrame,
) -> None:
    report = f"""# V4.17 calibration/source-control evaluation

Schema version: `{SCHEMA_VERSION}`

## Decision

`{decision["overall_decision"]}`

- Ranking increment retained: `{decision["ranking_increment_retained"]}`
- Heldout calibration not worse: `{decision["heldout_calibration_not_worse"]}`
- Controls do not explain main increment: `{decision["controls_do_not_explain_main_increment"]}`
- Performance claim allowed: `false`

## Stability gate

```text
{stability.to_string(index=False) if len(stability) else "No stability rows."}
```

## Observed deltas

```text
{observed.to_string(index=False) if len(observed) else "No observed deltas."}
```

## Bootstrap calibrated CI

```text
{bootstrap.to_string(index=False) if len(bootstrap) else "No bootstrap rows."}
```

## Permutation/artifact controls

```text
{controls.to_string(index=False) if len(controls) else "No control rows."}
```

## Contribution summary preview

```text
{contribution.head(40).to_string(index=False) if len(contribution) else "No contribution rows."}
```
"""
    (output / "v4_17_calibration_controls_report.md").write_text(report, encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_17_freeze_manifest.json"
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


def run_v4_17_calibration_controls(
    config: V417CalibrationControlsConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    score_path = config.v415_output_dir / "v4_15_score_table.parquet"
    artifact_path = config.v415_output_dir / "v4_15_model_artifact.json"
    scores, artifact = _read_scores(score_path, artifact_path)
    scores = add_residual_contributions(scores, artifact)
    scores, artifact_control = fit_artifact_control(scores, config)
    scores, calibration_artifact = fit_platt_calibrators(scores)

    metrics, strata = metric_tables(scores, config)
    observed = observed_delta(scores, config)
    bootstrap = bootstrap_calibrated_delta(scores, config)
    controls = permutation_controls(scores, config)
    contribution = contribution_summary(scores)
    stability, decision = stability_decision(observed, bootstrap, controls, config)

    scores.to_parquet(output / "v4_17_calibrated_score_table.parquet", index=False)
    scores.head(5000).to_csv(output / "v4_17_calibrated_score_table_preview.tsv", sep="\t", index=False)
    metrics.to_csv(output / "v4_17_metric_by_method.tsv", sep="\t", index=False)
    strata.to_csv(output / "v4_17_stratum_registry.tsv", sep="\t", index=False)
    observed.to_csv(output / "v4_17_observed_delta.tsv", sep="\t", index=False)
    bootstrap.to_csv(output / "v4_17_calibrated_bootstrap_ci.tsv", sep="\t", index=False)
    controls.to_csv(output / "v4_17_permutation_control_summary.tsv", sep="\t", index=False)
    contribution.to_csv(output / "v4_17_source_contribution_summary.tsv", sep="\t", index=False)
    stability.to_csv(output / "v4_17_stability_gate.tsv", sep="\t", index=False)
    _write_json(output / "v4_17_artifact_control_model.json", artifact_control)
    _write_json(output / "v4_17_calibration_artifact.json", calibration_artifact)
    _write_json(output / "v4_17_decision.json", decision)
    _write_report(output, decision, stability, observed, bootstrap, controls, contribution)
    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_17_calibration_source_controls",
                "bootstrap_replicates": config.bootstrap_replicates,
                "null_replicates": config.null_replicates,
                "heldout_used_for_training_or_calibration": False,
            },
            input_paths=[score_path, artifact_path],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script_dir = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script_dir.exists():
        for script in sorted(source_script_dir.glob("run_v4_17_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return decision
