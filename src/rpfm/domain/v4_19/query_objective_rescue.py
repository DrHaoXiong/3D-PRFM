from __future__ import annotations

import json
import hashlib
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
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler

from rpfm.domain.v4_18.query_artifact_validation import (
    PRIMARY_STRATA,
    _evaluable,
    _fast_query_metric_means,
    _permute_delta_within_query_groups,
    _query_groups,
    _query_metric_rows,
    build_strata,
)
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.19.0"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260701"
)
DEFAULT_V417_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630"
)

DIRECT_FEATURES = [
    "primary_re2g_available",
    "primary_re2g_score",
    "nasser_contact_available",
    "nasser_contact_score",
    "encode_contact_available",
    "encode_contact_score",
]
ARTIFACT_FEATURES = [
    "M2_s0_score",
    "source_count_primary_direct",
    "candidate_gene_count",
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
class V419QueryObjectiveRescueConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v417_output_dir: Path = DEFAULT_V417_DIR
    random_seed: int = 20260701
    bootstrap_replicates: int = 500
    null_replicates: int = 300
    l2_penalty: float = 1.0
    max_iter: int = 1000
    min_eval_queries: int = 50
    min_eval_positive_queries: int = 20
    min_eval_positive_pairs: int = 20
    min_eval_nonhit_pairs: int = 200
    min_improvement_ci_low: float = 0.0


def read_scores(config: V419QueryObjectiveRescueConfig) -> pd.DataFrame:
    path = config.v417_output_dir / "v4_17_calibrated_score_table.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    scores = pd.read_parquet(path)
    required = {
        "dataset_id",
        "query_id",
        "gene_id",
        "label_status",
        "label_value",
        "distance_bin",
        "distance_to_tss",
        "is_development_train",
        "is_clean_external_eval",
        "is_strict_heldout_eval",
        "primary_direct_supported",
        "contact_available",
        "primary_re2g_available",
        "abc_missing_contact_covered",
        "M2_s0_score",
        "M3_residual_score",
        "M3_residual_delta",
    }.union(DIRECT_FEATURES, ARTIFACT_FEATURES)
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


def artifact_matrix(scores: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    numeric = scores[ARTIFACT_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)
    distance = pd.get_dummies(scores["distance_bin"].astype(str), prefix="distance_bin", dtype=float)
    matrix = pd.concat([numeric, distance], axis=1)
    return matrix.to_numpy(float), list(matrix.columns)


def feature_matrix(scores: pd.DataFrame, features: list[str]) -> np.ndarray:
    return scores[features].apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float).to_numpy(float)


def residualize_features(
    features: np.ndarray,
    artifacts: np.ndarray,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    design = np.column_stack([np.ones(artifacts.shape[0]), artifacts])
    coefficients = np.linalg.lstsq(design[train_mask], features[train_mask], rcond=None)[0]
    return features - design @ coefficients, coefficients


@dataclass
class QuerySoftmaxResidualModel:
    l2_penalty: float = 1.0
    max_iter: int = 1000
    fit_intercept: bool = True
    coef_: np.ndarray | None = None
    intercept_: float = 0.0
    converged_: bool = False
    objective_: float | None = None
    train_query_count_: int = 0
    train_row_count_: int = 0

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        *,
        offset: np.ndarray,
        gate: np.ndarray,
        query_ids: pd.Series,
        train_mask: np.ndarray,
    ) -> "QuerySoftmaxResidualModel":
        x = np.asarray(features, dtype=float)
        y = np.asarray(labels, dtype=float)
        o = np.asarray(offset, dtype=float)
        g = np.asarray(gate, dtype=float)
        train_frame = pd.DataFrame({"query_id": query_ids, "train": train_mask})
        groups: list[np.ndarray] = []
        for _, idx in train_frame.loc[train_frame["train"]].groupby("query_id", sort=False).groups.items():
            arr = np.asarray(list(idx), dtype=int)
            yy = y[arr]
            if yy.max() == 1 and yy.min() == 0:
                groups.append(arr)
        if not groups:
            raise ValueError("No train queries with both positive and assayed non-hit labels")
        self.train_query_count_ = len(groups)
        self.train_row_count_ = int(sum(len(group) for group in groups))
        n_features = x.shape[1]
        n_params = n_features + int(self.fit_intercept)

        def unpack(params: np.ndarray) -> tuple[float, np.ndarray]:
            if self.fit_intercept:
                return float(params[0]), params[1:]
            return 0.0, params

        def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
            intercept, beta = unpack(params)
            z = o + g * (intercept + x @ beta)
            loss = 0.0
            grad = np.zeros(n_params, dtype=float)
            for group in groups:
                zz = z[group]
                yy = y[group]
                gg = g[group]
                xx = x[group]
                positive = yy == 1
                lse_all = logsumexp(zz)
                lse_pos = logsumexp(zz[positive])
                loss += float(lse_all - lse_pos)
                p_all = np.exp(zz - lse_all)
                p_pos = np.zeros_like(zz)
                p_pos[positive] = np.exp(zz[positive] - lse_pos)
                common = (p_all - p_pos) * gg
                if self.fit_intercept:
                    grad[0] += float(common.sum())
                    grad[1:] += xx.T @ common
                else:
                    grad += xx.T @ common
            loss += 0.5 * self.l2_penalty * float(beta @ beta)
            if self.fit_intercept:
                grad[1:] += self.l2_penalty * beta
            else:
                grad += self.l2_penalty * beta
            return loss, grad

        result = minimize(
            fun=lambda params: objective(params)[0],
            x0=np.zeros(n_params, dtype=float),
            jac=lambda params: objective(params)[1],
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        intercept, beta = unpack(result.x)
        self.intercept_ = intercept
        self.coef_ = beta
        self.converged_ = bool(result.success)
        self.objective_ = float(result.fun)
        return self

    def residual_delta(self, features: np.ndarray, gate: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("model is not fitted")
        return np.asarray(gate, dtype=float) * (self.intercept_ + np.asarray(features, dtype=float) @ self.coef_)


def fit_query_models(
    scores: pd.DataFrame,
    config: V419QueryObjectiveRescueConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = scores.copy()
    train = out["is_development_train"].to_numpy(bool)
    labels = out["label_value"].to_numpy(int)
    offset = out["M2_s0_score"].to_numpy(float)
    gate = out["primary_direct_supported"].astype(float).to_numpy()
    artifacts, artifact_names = artifact_matrix(out)

    direct_raw = feature_matrix(out, DIRECT_FEATURES)
    direct_residual, residualizer_coef = residualize_features(direct_raw, artifacts, train)
    direct_scaler = StandardScaler()
    direct_scaled = direct_scaler.fit(direct_residual[train]).transform(direct_residual)
    direct_model = QuerySoftmaxResidualModel(
        l2_penalty=config.l2_penalty,
        max_iter=config.max_iter,
    ).fit(
        direct_scaled,
        labels,
        offset=offset,
        gate=gate,
        query_ids=out["query_id"],
        train_mask=train,
    )
    direct_delta = direct_model.residual_delta(direct_scaled, gate)
    out["V419_query_delta"] = direct_delta
    out["V419_query_score"] = offset + direct_delta

    artifact_scaler = StandardScaler()
    artifact_scaled = artifact_scaler.fit(artifacts[train]).transform(artifacts)
    artifact_model = QuerySoftmaxResidualModel(
        l2_penalty=config.l2_penalty,
        max_iter=config.max_iter,
    ).fit(
        artifact_scaled,
        labels,
        offset=offset,
        gate=gate,
        query_ids=out["query_id"],
        train_mask=train,
    )
    artifact_delta = artifact_model.residual_delta(artifact_scaled, gate)
    out["V419_artifact_query_delta"] = artifact_delta
    out["V419_artifact_query_score"] = offset + artifact_delta

    no_direct = ~out["primary_direct_supported"].to_numpy(bool)
    if not np.allclose(out.loc[no_direct, "V419_query_score"], out.loc[no_direct, "M2_s0_score"]):
        raise ValueError("V4.19 no-direct gate invariant failed")

    training_key_columns = [
        column for column in ("dataset_id", "assay_context", "query_id") if column in out.columns
    ]
    training_query_keys = sorted(
        out.loc[train, training_key_columns]
        .astype("string")
        .fillna("<NA>")
        .agg("|".join, axis=1)
        .unique()
    )
    training_query_fingerprint = hashlib.sha256(
        "\n".join(training_query_keys).encode("utf-8")
    ).hexdigest()

    artifact = {
        "schema_version": SCHEMA_VERSION,
        "model_type": "v4_19_query_softmax_residual",
        "training_role": "development_reference_not_external_only",
        "heldout_used_for_training_or_tuning": False,
        "score_generation_mode": "frozen_model_holdout",
        "model_training_query_fingerprint": training_query_fingerprint,
        "model_training_query_key_columns": training_key_columns,
        "model_training_query_count_fingerprint": len(training_query_keys),
        "calibration_or_evaluation_labels_used_for_model_fit": False,
        "direct_features": DIRECT_FEATURES,
        "artifact_residualization_features": artifact_names,
        "direct_residualizer_coefficients": residualizer_coef.tolist(),
        "direct_scaler_mean": direct_scaler.mean_.tolist(),
        "direct_scaler_scale": direct_scaler.scale_.tolist(),
        "direct_model_intercept": direct_model.intercept_,
        "direct_model_coefficients": direct_model.coef_.tolist() if direct_model.coef_ is not None else [],
        "direct_model_converged": direct_model.converged_,
        "direct_model_objective": direct_model.objective_,
        "direct_model_train_query_count": direct_model.train_query_count_,
        "direct_model_train_row_count": direct_model.train_row_count_,
        "artifact_model_features": artifact_names,
        "artifact_model_intercept": artifact_model.intercept_,
        "artifact_model_coefficients": (
            artifact_model.coef_.tolist() if artifact_model.coef_ is not None else []
        ),
        "artifact_model_converged": artifact_model.converged_,
        "artifact_model_objective": artifact_model.objective_,
        "artifact_model_train_query_count": artifact_model.train_query_count_,
        "artifact_model_train_row_count": artifact_model.train_row_count_,
        "l2_penalty": config.l2_penalty,
    }
    return out, artifact


def query_metric_tables(
    scores: pd.DataFrame,
    config: V419QueryObjectiveRescueConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    methods = {
        "M2_baseline": "M2_s0_score",
        "V417_pair_logistic": "M3_residual_score",
        "V419_query_softmax": "V419_query_score",
        "V419_artifact_query": "V419_artifact_query_score",
    }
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
            "evaluable": _evaluable(subset, config),  # type: ignore[arg-type]
        }
        stratum_rows.append(row)
        if not row["evaluable"]:
            continue
        per_method: dict[str, pd.DataFrame] = {}
        for method, score_col in methods.items():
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


def bootstrap_query_delta(scores: pd.DataFrame, config: V419QueryObjectiveRescueConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed)
    rows: list[dict[str, Any]] = []
    for stratum, mask in build_strata(scores).items():
        if stratum not in PRIMARY_STRATA:
            continue
        subset = scores.loc[mask].copy()
        if not _evaluable(subset, config):  # type: ignore[arg-type]
            continue
        base = _query_metric_rows(subset, "M2_s0_score").set_index("query_id")
        rescue = _query_metric_rows(subset, "V419_query_score").set_index("query_id")
        joined = rescue.join(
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
                boot[key].append(float((sample[value_col] - sample[f"{value_col}_baseline"]).mean()))
        row: dict[str, Any] = {
            "stratum": stratum,
            "comparison": "V419_query_softmax_minus_M2",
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


def query_fixed_null_controls(scores: pd.DataFrame, config: V419QueryObjectiveRescueConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed + 19)
    delta_summary = query_metric_tables(scores, config)[1]
    observed = delta_summary.loc[
        delta_summary["comparison"].eq("V419_query_softmax_minus_M2")
    ].set_index("stratum")
    rows: list[dict[str, Any]] = []
    for stratum, mask in build_strata(scores).items():
        if stratum not in observed.index:
            continue
        subset = scores.loc[mask].copy().reset_index(drop=True)
        if not _evaluable(subset, config):  # type: ignore[arg-type]
            continue
        labels = subset["label_value"].to_numpy(int)
        base_score = subset["M2_s0_score"].to_numpy(float)
        v419_delta = subset["V419_query_delta"].to_numpy(float)
        direct = subset["primary_direct_supported"].to_numpy(bool)
        groups = _query_groups(subset)
        base_means = _fast_query_metric_means(labels, base_score, groups)
        null_values: dict[str, list[float]] = {
            "delta_top1": [],
            "delta_top3": [],
            "delta_mrr": [],
            "delta_query_auprc": [],
        }
        for _ in range(config.null_replicates):
            null_score = base_score + _permute_delta_within_query_groups(
                v419_delta,
                direct,
                groups,
                rng,
            )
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
                    "null_name": "query_fixed_v419_delta_permutation",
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


def build_decision(
    delta: pd.DataFrame,
    bootstrap: pd.DataFrame,
    nulls: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for stratum in PRIMARY_STRATA:
        boot_row = bootstrap.loc[bootstrap["stratum"].eq(stratum)]
        if boot_row.empty:
            continue
        boot = boot_row.iloc[0]
        artifact_row = delta.loc[
            delta["stratum"].eq(stratum) & delta["comparison"].eq("V419_artifact_query_minus_M2")
        ]
        artifact_delta = float(artifact_row.iloc[0]["delta_mrr"]) if not artifact_row.empty else math.nan
        null_key = nulls.loc[
            nulls["stratum"].eq(stratum)
            & nulls["metric"].isin(["delta_mrr", "delta_query_auprc"])
        ]
        null_pass = bool(len(null_key) and null_key["observed_exceeds_null_ci95_high"].all())
        mrr_positive = bool(float(boot["delta_mrr_ci95_low"]) > 0)
        query_auprc_positive = bool(float(boot["delta_query_auprc_ci95_low"]) > 0)
        artifact_not_better = bool(
            math.isnan(artifact_delta) or artifact_delta < float(boot["delta_mrr"])
        )
        rows.append(
            {
                "stratum": stratum,
                "delta_top1": float(boot["delta_top1"]),
                "delta_top3": float(boot["delta_top3"]),
                "delta_mrr": float(boot["delta_mrr"]),
                "delta_query_auprc": float(boot["delta_query_auprc"]),
                "delta_mrr_ci95_low": float(boot["delta_mrr_ci95_low"]),
                "delta_query_auprc_ci95_low": float(boot["delta_query_auprc_ci95_low"]),
                "mrr_positive_ci": mrr_positive,
                "query_auprc_positive_ci": query_auprc_positive,
                "query_fixed_null_pass": null_pass,
                "artifact_query_delta_mrr": artifact_delta,
                "artifact_query_not_better_than_primary": artifact_not_better,
            }
        )
    stability = pd.DataFrame(rows)
    key = stability.loc[
        stability["stratum"].isin(["direct_supported_distal_ge_50kb", "abc_missing_contact_covered"])
    ]
    positive_key = bool(
        len(key)
        and (
            key["mrr_positive_ci"].any()
            or key["query_auprc_positive_ci"].any()
            or (key["delta_mrr"] > 0).any()
        )
    )
    null_ok = bool(len(key) and key["query_fixed_null_pass"].all())
    artifact_ok = bool(len(key) and key["artifact_query_not_better_than_primary"].all())
    if positive_key and null_ok and artifact_ok:
        decision = "V4_19_QUERY_OBJECTIVE_RESCUE_GO"
    elif positive_key:
        decision = "V4_19_PARTIAL_QUERY_SIGNAL_BUT_CONTROLS_INCOMPLETE"
    else:
        decision = "V4_19_NO_GO_QUERY_OBJECTIVE_DID_NOT_RESCUE"
    return stability, {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": decision,
        "query_objective_positive_key_stratum": positive_key,
        "query_fixed_null_controls_pass": null_ok,
        "artifact_query_control_not_better": artifact_ok,
        "performance_claim_allowed": False,
        "claim_boundary": [
            "V4.19 trains only on development rows from the frozen V4.17 table.",
            "No heldout or external rows are used for model fitting, tuning, or selection.",
            "The primary model uses query-softmax loss with direct features residualized against artifact covariates.",
            "V4.19 is an objective-rescue diagnostic, not a manuscript performance claim.",
        ],
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    stability: pd.DataFrame,
    metric: pd.DataFrame,
    delta: pd.DataFrame,
    bootstrap: pd.DataFrame,
    nulls: pd.DataFrame,
) -> None:
    report = f"""# V4.19 query-level objective rescue

Schema version: `{SCHEMA_VERSION}`

## Decision

`{decision["overall_decision"]}`

- Query objective positive in key stratum: `{decision["query_objective_positive_key_stratum"]}`
- Query-fixed null controls pass: `{decision["query_fixed_null_controls_pass"]}`
- Artifact query control not better: `{decision["artifact_query_control_not_better"]}`
- Performance claim allowed: `false`

## Stability gate

```text
{stability.to_string(index=False) if len(stability) else "No stability rows."}
```

## Query metric by method

```text
{metric.to_string(index=False) if len(metric) else "No metric rows."}
```

## Query delta summary

```text
{delta.to_string(index=False) if len(delta) else "No delta rows."}
```

## Bootstrap CI

```text
{bootstrap.to_string(index=False) if len(bootstrap) else "No bootstrap rows."}
```

## Query-fixed nulls

```text
{nulls.to_string(index=False) if len(nulls) else "No null rows."}
```
"""
    (output / "v4_19_query_objective_rescue_report.md").write_text(report, encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_19_freeze_manifest.json"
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


def run_v4_19_query_objective_rescue(
    config: V419QueryObjectiveRescueConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    scores = read_scores(config)
    scores, artifact = fit_query_models(scores, config)
    metric, delta, stratum_registry = query_metric_tables(scores, config)
    bootstrap = bootstrap_query_delta(scores, config)
    nulls = query_fixed_null_controls(scores, config)
    stability, decision = build_decision(delta, bootstrap, nulls)

    scores.to_parquet(output / "v4_19_score_table.parquet", index=False)
    scores.head(5000).to_csv(output / "v4_19_score_table_preview.tsv", sep="\t", index=False)
    metric.to_csv(output / "v4_19_query_metric_by_method.tsv", sep="\t", index=False)
    delta.to_csv(output / "v4_19_query_delta_summary.tsv", sep="\t", index=False)
    stratum_registry.to_csv(output / "v4_19_query_stratum_registry.tsv", sep="\t", index=False)
    bootstrap.to_csv(output / "v4_19_query_bootstrap_ci.tsv", sep="\t", index=False)
    nulls.to_csv(output / "v4_19_query_fixed_null_controls.tsv", sep="\t", index=False)
    stability.to_csv(output / "v4_19_stability_gate.tsv", sep="\t", index=False)
    _write_json(output / "v4_19_model_artifact.json", artifact)
    _write_json(output / "v4_19_decision.json", decision)
    _write_report(output, decision, stability, metric, delta, bootstrap, nulls)
    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_19_query_objective_rescue",
                "bootstrap_replicates": config.bootstrap_replicates,
                "null_replicates": config.null_replicates,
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
        for script in sorted(source_script_dir.glob("run_v4_19_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return decision
