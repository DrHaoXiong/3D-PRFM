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
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.16.0"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_16_formal_residual_evaluation_20260630"
)
DEFAULT_V415_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_15_nonclaiming_evaluation_scaffold_20260630"
)

METHODS = {
    "M0_distance": "M0_distance_score",
    "M1_ABC": "M1_abc_score",
    "M2_s0_calibrated": "M2_s0_score",
    "M3_gated_direct_residual": "M3_residual_score",
}
PRIMARY_STRATA = (
    "clean_external_eval",
    "strict_heldout_eval",
    "direct_supported_distal_ge_50kb",
    "heldout_direct_supported_distal_ge_50kb",
    "abc_missing_contact_covered",
)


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
class V416FormalEvaluationConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v415_output_dir: Path = DEFAULT_V415_DIR
    random_seed: int = 20260630
    bootstrap_replicates: int = 500
    null_replicates: int = 300
    min_eval_positive_pairs: int = 20
    min_eval_nonhit_pairs: int = 200
    max_global_auprc_worsening: float = 0.005
    max_global_logloss_worsening: float = 0.02
    null_alpha: float = 0.05


def _read_scores(path: Path) -> pd.DataFrame:
    scores = pd.read_parquet(path)
    required = {
        "query_id",
        "gene_id",
        "label_status",
        "label_value",
        "distance_bin",
        "distance_to_tss",
        "is_clean_external_eval",
        "is_strict_heldout_eval",
        "dataset_id",
        "primary_direct_supported",
        "contact_available",
        "primary_re2g_available",
        "nasser_hic_contact_available",
        "encode_contact_available",
        "abc_missing_contact_covered",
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
    delta = pd.to_numeric(out["M3_residual_delta"], errors="coerce").fillna(0.0)
    no_direct = ~out["primary_direct_supported"].fillna(False).astype(bool)
    if not np.allclose(delta.loc[no_direct].to_numpy(float), 0.0, atol=1e-12):
        raise ValueError("V4.15 score table violates no-direct residual gate invariant")
    return out


def build_strata(scores: pd.DataFrame) -> dict[str, pd.Series]:
    direct = scores["primary_direct_supported"].fillna(False).astype(bool)
    distal = pd.to_numeric(scores["distance_to_tss"], errors="coerce").ge(50_000)
    strict_heldout = scores["is_strict_heldout_eval"].fillna(False).astype(bool)
    clean_external = scores["is_clean_external_eval"].fillna(False).astype(bool)
    contact = scores["contact_available"].fillna(False).astype(bool)
    re2g = scores["primary_re2g_available"].fillna(False).astype(bool)
    nasser = scores["nasser_hic_contact_available"].fillna(False).astype(bool)
    encode = scores["encode_contact_available"].fillna(False).astype(bool)
    return {
        "clean_external_eval": clean_external,
        "strict_heldout_eval": strict_heldout,
        "gasperini_external": scores["dataset_id"].astype(str).eq("gasperini_2019_at_scale"),
        "direct_supported_distal_ge_50kb": direct & distal,
        "heldout_direct_supported_distal_ge_50kb": strict_heldout & direct & distal,
        "abc_missing_contact_covered": scores["abc_missing_contact_covered"].fillna(False).astype(bool),
        "contact_supported_distal_ge_50kb": contact & distal,
        "re2g_supported_distal_ge_50kb": re2g & distal,
        "nasser_contact_supported_distal_ge_50kb": nasser & distal,
        "encode_contact_supported_distal_ge_50kb": encode & distal,
        "contact_only_distal_ge_50kb": contact & ~re2g & distal,
        "re2g_only_distal_ge_50kb": re2g & ~contact & distal,
    }


def _metrics(frame: pd.DataFrame, score_col: str) -> dict[str, float]:
    if frame.empty or frame["label_value"].nunique() < 2:
        return {"auprc": math.nan, "auroc": math.nan, "log_loss": math.nan, "brier": math.nan}
    labels = frame["label_value"].astype(int).to_numpy()
    score = pd.to_numeric(frame[score_col], errors="coerce").fillna(0.0).to_numpy(float)
    prob = expit(score)
    return {
        "auprc": float(average_precision_score(labels, score)),
        "auroc": float(roc_auc_score(labels, score)),
        "log_loss": float(log_loss(labels, prob, labels=[0, 1])),
        "brier": float(brier_score_loss(labels, prob)),
    }


def _top_metrics(frame: pd.DataFrame, score_col: str) -> dict[str, float]:
    top1: list[int] = []
    top3: list[int] = []
    mrr: list[float] = []
    for _, group in frame.groupby("query_id", sort=False):
        if int(group["label_value"].sum()) == 0:
            continue
        ordered = group.sort_values(score_col, ascending=False, kind="stable").reset_index(drop=True)
        positive_positions = np.flatnonzero(ordered["label_value"].to_numpy(int) == 1)
        if positive_positions.size == 0:
            continue
        rank = int(positive_positions[0]) + 1
        top1.append(int(rank == 1))
        top3.append(int(rank <= 3))
        mrr.append(1.0 / rank)
    return {
        "top1": float(np.mean(top1)) if top1 else math.nan,
        "top3": float(np.mean(top3)) if top3 else math.nan,
        "mrr": float(np.mean(mrr)) if mrr else math.nan,
    }


def method_metrics(
    scores: pd.DataFrame,
    *,
    config: V416FormalEvaluationConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    strata = build_strata(scores)
    metric_rows: list[dict[str, Any]] = []
    stratum_rows: list[dict[str, Any]] = []
    for stratum, mask in strata.items():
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
                "is_primary_stratum": stratum in PRIMARY_STRATA,
                "reason": "" if evaluable else "below_min_eval_positive_or_nonhit_count",
            }
        )
        if not evaluable:
            continue
        for method, score_col in METHODS.items():
            row = {
                "stratum": stratum,
                "method": method,
                "score_column": score_col,
                "pair_count": int(len(subset)),
                "query_count": int(subset["query_id"].nunique()),
                "positive_count": positives,
                "nonhit_count": nonhits,
            }
            row.update(_metrics(subset, score_col))
            row.update(_top_metrics(subset, score_col))
            metric_rows.append(row)
    return pd.DataFrame(metric_rows), pd.DataFrame(stratum_rows)


def _metric_delta(frame: pd.DataFrame, score_col: str, baseline_col: str = "M2_s0_score") -> dict[str, float]:
    base = _metrics(frame, baseline_col)
    obs = _metrics(frame, score_col)
    top_base = _top_metrics(frame, baseline_col)
    top_obs = _top_metrics(frame, score_col)
    return {
        "delta_auprc": float(obs["auprc"] - base["auprc"]),
        "delta_auroc": float(obs["auroc"] - base["auroc"]),
        "delta_log_loss": float(obs["log_loss"] - base["log_loss"]),
        "delta_brier": float(obs["brier"] - base["brier"]),
        "delta_top1": float(top_obs["top1"] - top_base["top1"]),
        "delta_top3": float(top_obs["top3"] - top_base["top3"]),
        "delta_mrr": float(top_obs["mrr"] - top_base["mrr"]),
    }


def _basic_metric_delta(
    labels: np.ndarray,
    baseline_scores: np.ndarray,
    candidate_scores: np.ndarray,
) -> dict[str, float]:
    labels = labels.astype(int)
    if labels.size == 0 or np.unique(labels).size < 2:
        return {"delta_auprc": math.nan, "delta_log_loss": math.nan, "delta_brier": math.nan}
    base_prob = expit(baseline_scores)
    candidate_prob = expit(candidate_scores)
    return {
        "delta_auprc": float(
            average_precision_score(labels, candidate_scores)
            - average_precision_score(labels, baseline_scores)
        ),
        "delta_log_loss": float(
            log_loss(labels, candidate_prob, labels=[0, 1])
            - log_loss(labels, base_prob, labels=[0, 1])
        ),
        "delta_brier": float(
            brier_score_loss(labels, candidate_prob) - brier_score_loss(labels, base_prob)
        ),
    }


def _basic_metric_delta_frame(
    frame: pd.DataFrame,
    score_col: str,
    baseline_col: str = "M2_s0_score",
) -> dict[str, float]:
    return _basic_metric_delta(
        frame["label_value"].to_numpy(int),
        pd.to_numeric(frame[baseline_col], errors="coerce").fillna(0.0).to_numpy(float),
        pd.to_numeric(frame[score_col], errors="coerce").fillna(0.0).to_numpy(float),
    )


def observed_delta_table(scores: pd.DataFrame, config: V416FormalEvaluationConfig) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    strata = build_strata(scores)
    for stratum, mask in strata.items():
        subset = scores.loc[mask].copy()
        positives = int(subset["label_value"].sum()) if not subset.empty else 0
        nonhits = int((subset["label_value"] == 0).sum()) if not subset.empty else 0
        if positives < config.min_eval_positive_pairs or nonhits < config.min_eval_nonhit_pairs:
            continue
        rows.append({"stratum": stratum, "comparison": "M3_minus_M2", **_metric_delta(subset, "M3_residual_score")})
    return pd.DataFrame(rows)


def bootstrap_delta(scores: pd.DataFrame, config: V416FormalEvaluationConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed)
    rows: list[dict[str, Any]] = []
    strata = build_strata(scores)
    for stratum, mask in strata.items():
        if stratum not in PRIMARY_STRATA:
            continue
        subset = scores.loc[mask].copy()
        positives = int(subset["label_value"].sum()) if not subset.empty else 0
        nonhits = int((subset["label_value"] == 0).sum()) if not subset.empty else 0
        if positives < config.min_eval_positive_pairs or nonhits < config.min_eval_nonhit_pairs:
            continue
        groups = {query: idx.to_numpy() for query, idx in subset.groupby("query_id", sort=False).groups.items()}
        queries = np.asarray(list(groups), dtype=object)
        if queries.size < 2:
            continue
        deltas: dict[str, list[float]] = {
            "delta_auprc": [],
            "delta_log_loss": [],
            "delta_brier": [],
        }
        for _ in range(config.bootstrap_replicates):
            sampled = rng.choice(queries, size=queries.size, replace=True)
            idx = np.concatenate([groups[query] for query in sampled])
            sample = subset.loc[idx]
            if sample["label_value"].nunique() < 2:
                continue
            values = _basic_metric_delta_frame(sample, "M3_residual_score")
            for key in deltas:
                if np.isfinite(values[key]):
                    deltas[key].append(float(values[key]))
        observed = _metric_delta(subset, "M3_residual_score")
        row: dict[str, Any] = {
            "stratum": stratum,
            "comparison": "M3_minus_M2",
            "bootstrap_replicates_requested": config.bootstrap_replicates,
            "bootstrap_replicates_used": len(deltas["delta_auprc"]),
            **observed,
        }
        for key, values in deltas.items():
            if values:
                low, high = np.quantile(np.asarray(values), [0.025, 0.975])
                row[f"{key}_ci95_low"] = float(low)
                row[f"{key}_ci95_high"] = float(high)
            else:
                row[f"{key}_ci95_low"] = math.nan
                row[f"{key}_ci95_high"] = math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _permute_residual_by_distance(scores: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    delta = pd.to_numeric(scores["M3_residual_delta"], errors="coerce").fillna(0.0).to_numpy(float).copy()
    permuted = np.zeros_like(delta)
    direct = scores["primary_direct_supported"].fillna(False).astype(bool).to_numpy()
    for _, index in scores.groupby("distance_bin", sort=False).groups.items():
        idx = np.asarray(list(index), dtype=int)
        direct_idx = idx[direct[idx]]
        if direct_idx.size > 1:
            permuted[direct_idx] = rng.permutation(delta[direct_idx])
        elif direct_idx.size == 1:
            permuted[direct_idx] = delta[direct_idx]
    return permuted


def permutation_null(scores: pd.DataFrame, config: V416FormalEvaluationConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(config.random_seed + 17)
    strata = build_strata(scores)
    observed = observed_delta_table(scores, config).set_index("stratum")
    null_values: dict[str, dict[str, list[float]]] = {
        stratum: {"delta_auprc": [], "delta_log_loss": [], "delta_brier": []}
        for stratum in observed.index
    }
    for replicate in range(config.null_replicates):
        null_score = scores["M2_s0_score"].to_numpy(float) + _permute_residual_by_distance(scores, rng)
        for stratum, mask in strata.items():
            if stratum not in observed.index:
                continue
            mask_array = mask.to_numpy(bool)
            if not mask_array.any():
                continue
            labels = scores.loc[mask_array, "label_value"].to_numpy(int)
            if np.unique(labels).size < 2:
                continue
            delta = _basic_metric_delta(
                labels,
                scores.loc[mask_array, "M2_s0_score"].to_numpy(float),
                null_score[mask_array],
            )
            for key in null_values[stratum]:
                if np.isfinite(delta[key]):
                    null_values[stratum][key].append(float(delta[key]))
    summary_rows: list[dict[str, Any]] = []
    long_rows: list[dict[str, Any]] = []
    for stratum, values_by_metric in null_values.items():
        obs = observed.loc[stratum]
        row: dict[str, Any] = {
            "stratum": stratum,
            "null_replicates_requested": config.null_replicates,
        }
        for metric, values in values_by_metric.items():
            arr = np.asarray(values, dtype=float)
            row[f"{metric}_null_replicates_used"] = int(arr.size)
            if arr.size:
                row[f"{metric}_null_mean"] = float(arr.mean())
                row[f"{metric}_null_ci95_low"] = float(np.quantile(arr, 0.025))
                row[f"{metric}_null_ci95_high"] = float(np.quantile(arr, 0.975))
                if metric == "delta_log_loss" or metric == "delta_brier":
                    row[f"{metric}_empirical_p_better_or_equal"] = float((1 + np.sum(arr <= obs[metric])) / (arr.size + 1))
                else:
                    row[f"{metric}_empirical_p_better_or_equal"] = float((1 + np.sum(arr >= obs[metric])) / (arr.size + 1))
            else:
                row[f"{metric}_null_mean"] = math.nan
                row[f"{metric}_null_ci95_low"] = math.nan
                row[f"{metric}_null_ci95_high"] = math.nan
                row[f"{metric}_empirical_p_better_or_equal"] = math.nan
            for replicate, value in enumerate(values):
                long_rows.append({"stratum": stratum, "metric": metric, "replicate": replicate, "null_delta": value})
        summary_rows.append(row)
    return pd.DataFrame(summary_rows), pd.DataFrame(long_rows)


def source_stability_table(delta: pd.DataFrame, bootstrap: pd.DataFrame, null_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    bootstrap_columns = [
        "stratum",
        "delta_auprc_ci95_low",
        "delta_auprc_ci95_high",
        "delta_log_loss_ci95_low",
        "delta_log_loss_ci95_high",
        "delta_brier_ci95_low",
        "delta_brier_ci95_high",
        "delta_mrr_ci95_low",
        "delta_mrr_ci95_high",
    ]
    for column in bootstrap_columns:
        if column not in bootstrap.columns:
            bootstrap[column] = math.nan
    merged = delta.merge(
        bootstrap[bootstrap_columns],
        on="stratum",
        how="left",
    ).merge(null_summary, on="stratum", how="left")
    for item in merged.to_dict(orient="records"):
        ranking_ci_pass = float(item.get("delta_auprc_ci95_low", math.nan)) > 0
        ranking_null_pass = (
            float(item.get("delta_auprc", math.nan))
            > float(item.get("delta_auprc_null_ci95_high", math.inf))
            and float(item.get("delta_auprc_empirical_p_better_or_equal", math.inf)) <= 0.05
        )
        logloss_ci_pass = float(item.get("delta_log_loss_ci95_high", math.nan)) < 0
        brier_ci_pass = float(item.get("delta_brier_ci95_high", math.nan)) < 0
        calibration_stable = logloss_ci_pass and brier_ci_pass
        mrr_not_worse = float(item.get("delta_mrr", -math.inf)) >= -0.02
        rows.append(
            {
                "stratum": item["stratum"],
                "is_primary_stratum": item["stratum"] in PRIMARY_STRATA,
                "delta_auprc": item.get("delta_auprc"),
                "delta_auprc_ci95_low": item.get("delta_auprc_ci95_low"),
                "delta_auprc_ci95_high": item.get("delta_auprc_ci95_high"),
                "delta_auprc_null_ci95_high": item.get("delta_auprc_null_ci95_high"),
                "delta_auprc_null_p": item.get("delta_auprc_empirical_p_better_or_equal"),
                "delta_log_loss": item.get("delta_log_loss"),
                "delta_log_loss_ci95_high": item.get("delta_log_loss_ci95_high"),
                "delta_brier": item.get("delta_brier"),
                "delta_brier_ci95_high": item.get("delta_brier_ci95_high"),
                "delta_mrr": item.get("delta_mrr"),
                "delta_mrr_ci95_low": item.get("delta_mrr_ci95_low", math.nan),
                "stable_ranking_increment": bool(ranking_ci_pass and ranking_null_pass and mrr_not_worse),
                "stable_calibrated_probability_increment": bool(calibration_stable),
                "ranking_ci_pass": bool(ranking_ci_pass),
                "ranking_null_pass": bool(ranking_null_pass),
                "mrr_not_materially_worse": bool(mrr_not_worse),
            }
        )
    return pd.DataFrame(rows)


def build_decision(stability: pd.DataFrame, delta: pd.DataFrame) -> dict[str, Any]:
    primary = stability.loc[stability["is_primary_stratum"].fillna(False)].copy()
    stable_ranking = primary.loc[primary["stable_ranking_increment"].fillna(False)]
    stable_calibrated = primary.loc[primary["stable_calibrated_probability_increment"].fillna(False)]
    clean = delta.loc[delta["stratum"].eq("clean_external_eval")]
    global_noninferior = True
    if not clean.empty:
        row = clean.iloc[0]
        global_noninferior = bool(row["delta_auprc"] >= -0.005 and row["delta_log_loss"] <= 0.02)
    if len(stable_ranking) >= 2 and global_noninferior:
        if len(stable_calibrated) >= 1:
            decision = "V4_16_STABLE_RANKING_INCREMENT_WITH_PARTIAL_CALIBRATION_SUPPORT"
        else:
            decision = "V4_16_STABLE_RANKING_INCREMENT_CALIBRATION_NOT_STABLE"
    elif len(stable_ranking) >= 1:
        decision = "V4_16_PARTIAL_RANKING_INCREMENT_NOT_YET_STABLE"
    else:
        decision = "V4_16_NO_STABLE_INCREMENT"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": decision,
        "performance_claim_allowed": False,
        "stable_ranking_increment": bool(len(stable_ranking) >= 2 and global_noninferior),
        "stable_calibrated_probability_increment": bool(len(stable_calibrated) >= 1),
        "global_noninferior_clean_external": global_noninferior,
        "stable_ranking_strata": stable_ranking["stratum"].tolist(),
        "stable_calibrated_strata": stable_calibrated["stratum"].tolist(),
        "formal_claim_boundary": [
            "This sprint evaluates stability of a frozen V4.15 score table.",
            "It does not retrain, tune, recalibrate, or select models.",
            "AUPRC/ranking and calibrated probability metrics are interpreted separately.",
            "Stable ranking increment is not equivalent to a calibrated posterior claim.",
        ],
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    stability: pd.DataFrame,
    metrics: pd.DataFrame,
    bootstrap: pd.DataFrame,
    null_summary: pd.DataFrame,
) -> None:
    primary_stability = stability.loc[stability["is_primary_stratum"].fillna(False)]
    primary_metrics = metrics.loc[
        metrics["stratum"].isin(PRIMARY_STRATA)
        & metrics["method"].isin(["M2_s0_calibrated", "M3_gated_direct_residual"])
    ]
    report = f"""# V4.16 formal residual evaluation

Schema version: `{SCHEMA_VERSION}`

## Decision

`{decision["overall_decision"]}`

- Stable ranking increment: `{decision["stable_ranking_increment"]}`
- Stable calibrated probability increment: `{decision["stable_calibrated_probability_increment"]}`
- Performance claim allowed: `false`

## Stable strata

Ranking: `{", ".join(decision["stable_ranking_strata"]) or "none"}`

Calibration: `{", ".join(decision["stable_calibrated_strata"]) or "none"}`

## Primary stability table

```text
{primary_stability.to_string(index=False) if len(primary_stability) else "No primary stability rows."}
```

## Primary metrics

```text
{primary_metrics.to_string(index=False) if len(primary_metrics) else "No primary metric rows."}
```

## Bootstrap CI

```text
{bootstrap.to_string(index=False) if len(bootstrap) else "No bootstrap rows."}
```

## Distance-bin permutation null summary

```text
{null_summary.to_string(index=False) if len(null_summary) else "No null summary rows."}
```

## Interpretation

- If the decision reports stable ranking increment but not stable calibrated probability increment, the method has evidence for ranking utility only.
- This does not support a calibrated posterior or full probability claim.
- Any manuscript claim still requires a separate frozen claim table and a final external review of leakage/provenance.
"""
    (output / "v4_16_formal_evaluation_report.md").write_text(report, encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_16_freeze_manifest.json"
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


def run_v4_16_formal_evaluation(
    config: V416FormalEvaluationConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    scores = _read_scores(config.v415_output_dir / "v4_15_score_table.parquet")
    metrics, strata = method_metrics(scores, config=config)
    delta = observed_delta_table(scores, config)
    bootstrap = bootstrap_delta(scores, config)
    null_summary, null_long = permutation_null(scores, config)
    stability = source_stability_table(delta, bootstrap, null_summary)
    decision = build_decision(stability, delta)

    metrics.to_csv(output / "v4_16_metric_by_method.tsv", sep="\t", index=False)
    strata.to_csv(output / "v4_16_stratum_registry.tsv", sep="\t", index=False)
    delta.to_csv(output / "v4_16_observed_delta.tsv", sep="\t", index=False)
    bootstrap.to_csv(output / "v4_16_query_bootstrap_ci.tsv", sep="\t", index=False)
    null_summary.to_csv(output / "v4_16_distance_bin_permutation_null_summary.tsv", sep="\t", index=False)
    null_long.to_parquet(output / "v4_16_distance_bin_permutation_null_long.parquet", index=False)
    stability.to_csv(output / "v4_16_stability_table.tsv", sep="\t", index=False)
    _write_json(output / "v4_16_stability_decision.json", decision)
    _write_report(output, decision, stability, metrics, bootstrap, null_summary)
    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_16_formal_residual_evaluation",
                "input": "frozen_v4_15_score_table",
                "primary_strata": list(PRIMARY_STRATA),
                "bootstrap_replicates": config.bootstrap_replicates,
                "null_replicates": config.null_replicates,
                "no_training": True,
            },
            input_paths=[config.v415_output_dir / "v4_15_score_table.parquet"],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script_dir = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script_dir.exists():
        for script in sorted(source_script_dir.glob("run_v4_16_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return decision
