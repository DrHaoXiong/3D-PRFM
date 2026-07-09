from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rpfm.domain.v3_1 import (
    _json_safe,
    _safe_auprc,
    _safe_brier,
    _safe_log_loss,
    _sigmoid,
    now_utc,
)
from rpfm.domain.v3_2 import (
    AUDIT_MODE_DEFAULTS,
    V32IdentifiabilityConfig,
    _load_model_b_scores,
)
from rpfm.domain.v3_3 import _load_primary_contacts
from rpfm.learning import OffsetLogisticRegression
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_3b_intact_hic_residual_feasibility_20260629"
)
DEFAULT_V3_1_ROOT = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628"
)
DEFAULT_SELECTED_CONTACT_PAIRS = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_3_source_aware_contact_gating_final_20260629/"
    "v3_3_selected_primary_contact_pairs.parquet"
)
SCHEMA_VERSION = "3.3b.0"


@dataclass(frozen=True)
class V33BFeasibilityConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v3_1_root: Path = DEFAULT_V3_1_ROOT
    selected_contact_pairs: Path = DEFAULT_SELECTED_CONTACT_PAIRS
    seed: int = 20260629
    audit_mode: str = "standard"
    bootstrap_replicates: int = 50
    null_replicates: int = 20
    n_folds: int = 5
    l2_penalty: float = 1.0
    low_baseline_probability_threshold: float = 0.50
    min_primary_positive_count: int = 100
    min_primary_nonhit_count: int = 200
    max_log_loss_delta: float = 0.0
    max_brier_delta: float = 0.0
    min_practical_delta_auprc: float = 0.005


def _resolve_config(config: V33BFeasibilityConfig) -> V33BFeasibilityConfig:
    mode = str(config.audit_mode)
    if mode not in AUDIT_MODE_DEFAULTS:
        raise ValueError(f"unsupported V3.3b audit_mode: {mode}")
    if mode == "custom":
        return config
    defaults = AUDIT_MODE_DEFAULTS[mode]
    return replace(
        config,
        bootstrap_replicates=int(defaults["bootstrap_replicates"]),
        null_replicates=int(defaults["null_replicates"]),
    )


def _load_scores(config: V33BFeasibilityConfig) -> pd.DataFrame:
    v32_config = V32IdentifiabilityConfig(
        v3_1_root=config.v3_1_root,
        rescued_contact_pairs=None,
    )
    return _load_model_b_scores(v32_config)


def _selected_contact_feature(scores: pd.DataFrame, contacts: pd.DataFrame) -> pd.DataFrame:
    frame = scores.copy()
    if contacts.empty:
        frame["selected_contact_score_sum"] = 0.0
        frame["selected_contact_loop_count"] = 0.0
    else:
        summary = (
            contacts.groupby(["variant_id", "gene_id"], sort=False)
            .agg(
                selected_contact_score_sum=("loop_score_sum", "sum"),
                selected_contact_loop_count=("loop_count", "sum"),
                selected_contact_resources=(
                    "resource_id",
                    lambda x: ";".join(sorted(set(map(str, x)))),
                ),
            )
            .reset_index()
        )
        frame = frame.merge(summary, on=["variant_id", "gene_id"], how="left")
        frame["selected_contact_score_sum"] = pd.to_numeric(
            frame.selected_contact_score_sum,
            errors="coerce",
        ).fillna(0.0)
        frame["selected_contact_loop_count"] = pd.to_numeric(
            frame.selected_contact_loop_count,
            errors="coerce",
        ).fillna(0.0)
        frame["selected_contact_resources"] = frame.selected_contact_resources.fillna("")
    frame["selected_contact_log1p"] = np.log1p(
        frame.selected_contact_score_sum.clip(lower=0.0)
    )
    frame["selected_contact_gate"] = frame.selected_contact_log1p.gt(0.0).astype(float)
    frame["source_covered_query"] = (
        frame.groupby("query_id", sort=False)
        .selected_contact_gate.transform("max")
        .gt(0.0)
    )
    frame["candidate_count"] = frame.groupby("query_id", sort=False).gene_id.transform("nunique")
    frame["multi_gene_query"] = frame.candidate_count.gt(1)
    frame["baseline_probability_pair"] = _sigmoid(frame.baseline_calibrated_score.to_numpy(float))
    frame["low_baseline_confidence_query"] = (
        frame.groupby("query_id", sort=False).baseline_probability_pair.transform("max").lt(0.50)
    )
    return frame


def _fold_assignments(query_ids: pd.Series, n_folds: int, seed: int) -> dict[str, int]:
    unique = np.asarray(sorted(query_ids.astype(str).unique()), dtype=object)
    if len(unique) < 2:
        return {str(value): 0 for value in unique}
    folds = min(n_folds, len(unique))
    rng = np.random.default_rng(seed)
    shuffled = unique.copy()
    rng.shuffle(shuffled)
    return {str(query): int(index % folds) for index, query in enumerate(shuffled)}


def _standardize(train: pd.Series, values: pd.Series) -> tuple[np.ndarray, float, float]:
    train_values = pd.to_numeric(train, errors="coerce").fillna(0.0).to_numpy(float)
    value_array = pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(float)
    mean = float(np.mean(train_values))
    scale = float(np.std(train_values))
    if scale <= 0 or not np.isfinite(scale):
        scale = 1.0
    return ((value_array - mean) / scale).reshape(-1, 1), mean, scale


def _fit_oof_residual(
    frame: pd.DataFrame,
    config: V33BFeasibilityConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    values = frame.copy()
    values["fold"] = values.query_id.astype(str).map(
        _fold_assignments(values.query_id, config.n_folds, config.seed)
    )
    values["v3_3b_final_score"] = values.baseline_calibrated_score.astype(float)
    values["v3_3b_residual_delta"] = 0.0
    rows: list[dict[str, Any]] = []
    for fold in sorted(values.fold.unique()):
        train_mask = ~values.fold.eq(fold)
        test_mask = values.fold.eq(fold)
        train = values.loc[train_mask].copy()
        test = values.loc[test_mask].copy()
        if train.label.nunique() < 2 or train.selected_contact_gate.sum() == 0:
            rows.append(
                {
                    "fold": int(fold),
                    "status": "skipped_insufficient_training_classes_or_gate",
                    "train_pair_count": int(len(train)),
                    "test_pair_count": int(len(test)),
                    "coefficient": 0.0,
                    "intercept": 0.0,
                    "converged": False,
                }
            )
            continue
        x_train, mean, scale = _standardize(
            train.selected_contact_log1p,
            train.selected_contact_log1p,
        )
        x_test = ((test.selected_contact_log1p.to_numpy(float) - mean) / scale).reshape(-1, 1)
        model = OffsetLogisticRegression(
            l2_penalty=config.l2_penalty,
            fit_intercept=True,
            max_iter=1000,
        ).fit(
            x_train,
            train.label.astype(int).to_numpy(),
            offset=train.baseline_calibrated_score.to_numpy(float),
            gate=train.selected_contact_gate.to_numpy(float),
        )
        final = model.decision_function(
            x_test,
            offset=test.baseline_calibrated_score.to_numpy(float),
            gate=test.selected_contact_gate.to_numpy(float),
        )
        values.loc[test_mask, "v3_3b_final_score"] = final
        values.loc[test_mask, "v3_3b_residual_delta"] = (
            final - test.baseline_calibrated_score.to_numpy(float)
        )
        rows.append(
            {
                "fold": int(fold),
                "status": "fit",
                "train_pair_count": int(len(train)),
                "test_pair_count": int(len(test)),
                "train_positive_count": int(train.label.sum()),
                "train_selected_contact_positive_count": int(
                    (train.selected_contact_gate.gt(0.0) & train.label.eq(1)).sum()
                ),
                "coefficient": float(model.coef_[0]) if model.coef_ is not None else 0.0,
                "intercept": float(model.intercept_),
                "feature_mean": mean,
                "feature_scale": scale,
                "converged": bool(model.converged_),
            }
        )
    no_gate = values.selected_contact_gate.eq(0.0)
    values.loc[no_gate, "v3_3b_final_score"] = values.loc[no_gate, "baseline_calibrated_score"]
    values.loc[no_gate, "v3_3b_residual_delta"] = 0.0
    return values, pd.DataFrame(rows)


def _query_softmax(frame: pd.DataFrame, score_col: str) -> pd.Series:
    scores = pd.to_numeric(frame[score_col], errors="coerce").fillna(-1e300)
    group = frame.query_id.astype(str)
    shifted = scores - scores.groupby(group, sort=False).transform("max")
    weights = np.exp(shifted.clip(lower=-745, upper=709))
    denom = pd.Series(weights, index=frame.index).groupby(group, sort=False).transform("sum")
    return (pd.Series(weights, index=frame.index) / denom).fillna(0.0)


def _topk_recall(frame: pd.DataFrame, score_col: str, k: int) -> float:
    hits = 0
    total = 0
    for _, group in frame.groupby("query_id", sort=False):
        if int(group.label.sum()) == 0:
            continue
        scored = group.sort_values(score_col, ascending=False)
        hits += int(scored.head(k).label.astype(int).max() == 1)
        total += 1
    return float(hits / total) if total else math.nan


def _mrr(frame: pd.DataFrame, score_col: str) -> float:
    values = []
    for _, group in frame.groupby("query_id", sort=False):
        if int(group.label.sum()) == 0:
            continue
        ranked = group.sort_values(score_col, ascending=False).reset_index(drop=True)
        positives = np.flatnonzero(ranked.label.astype(int).to_numpy() == 1)
        if positives.size:
            values.append(1.0 / float(positives[0] + 1))
    return float(np.mean(values)) if values else math.nan


def _rank_metrics(frame: pd.DataFrame, score_col: str) -> dict[str, float]:
    if frame.empty or int(frame.label.sum()) == 0:
        return {"top1": math.nan, "top3": math.nan, "mrr": math.nan}
    ordered = frame.sort_values(["query_id", score_col], ascending=[True, False]).copy()
    ordered["_rank"] = ordered.groupby("query_id", sort=False).cumcount() + 1
    positives = ordered.loc[ordered.label.astype(int).eq(1)]
    first_positive = positives.groupby("query_id", sort=False)["_rank"].min()
    if first_positive.empty:
        return {"top1": math.nan, "top3": math.nan, "mrr": math.nan}
    ranks = first_positive.to_numpy(float)
    return {
        "top1": float(np.mean(ranks <= 1)),
        "top3": float(np.mean(ranks <= 3)),
        "mrr": float(np.mean(1.0 / ranks)),
    }


def _strata(scored: pd.DataFrame, config: V33BFeasibilityConfig) -> dict[str, pd.DataFrame]:
    query_selected = scored.source_covered_query
    return {
        "all_pairs_diagnostic": scored,
        "selected_source_pairs": scored.loc[scored.selected_contact_gate.gt(0.0)],
        "selected_source_queries": scored.loc[query_selected],
        "distal_selected_source_pairs": scored.loc[
            scored.selected_contact_gate.gt(0.0) & scored.is_distal
        ],
        "multi_gene_selected_queries": scored.loc[query_selected & scored.multi_gene_query],
        "low_baseline_confidence_selected_queries": scored.loc[
            query_selected
            & scored.groupby("query_id", sort=False).baseline_probability_pair.transform("max").lt(
                config.low_baseline_probability_threshold
            )
        ],
    }


def _metric_rows(scored: pd.DataFrame, config: V33BFeasibilityConfig) -> pd.DataFrame:
    values = scored.copy()
    values["baseline_query_probability"] = _query_softmax(values, "baseline_calibrated_score")
    values["v3_3b_query_probability"] = _query_softmax(values, "v3_3b_final_score")
    rows: list[dict[str, Any]] = []
    for stratum, frame in _strata(values, config).items():
        if frame.empty:
            continue
        baseline_auprc = _safe_auprc(frame.label, frame.baseline_calibrated_score)
        final_auprc = _safe_auprc(frame.label, frame.v3_3b_final_score)
        baseline_log_loss = _safe_log_loss(frame.label, frame.baseline_calibrated_score)
        final_log_loss = _safe_log_loss(frame.label, frame.v3_3b_final_score)
        baseline_brier = _safe_brier(frame.label, frame.baseline_calibrated_score)
        final_brier = _safe_brier(frame.label, frame.v3_3b_final_score)
        baseline_rank = _rank_metrics(frame, "baseline_calibrated_score")
        final_rank = _rank_metrics(frame, "v3_3b_final_score")
        rows.append(
            {
                "stratum": stratum,
                "pair_count": int(len(frame)),
                "query_count": int(frame.query_id.nunique()),
                "positive_pair_count": int(frame.label.sum()),
                "assayed_nonhit_pair_count": int(frame.label_status.eq("assayed_nonhit").sum()),
                "baseline_auprc": baseline_auprc,
                "v3_3b_auprc": final_auprc,
                "delta_auprc": final_auprc - baseline_auprc
                if np.isfinite(final_auprc) and np.isfinite(baseline_auprc)
                else math.nan,
                "baseline_log_loss": baseline_log_loss,
                "v3_3b_log_loss": final_log_loss,
                "delta_log_loss": final_log_loss - baseline_log_loss
                if np.isfinite(final_log_loss) and np.isfinite(baseline_log_loss)
                else math.nan,
                "baseline_brier": baseline_brier,
                "v3_3b_brier": final_brier,
                "delta_brier": final_brier - baseline_brier
                if np.isfinite(final_brier) and np.isfinite(baseline_brier)
                else math.nan,
                "baseline_top1": baseline_rank["top1"],
                "v3_3b_top1": final_rank["top1"],
                "baseline_top3": baseline_rank["top3"],
                "v3_3b_top3": final_rank["top3"],
                "baseline_mrr": baseline_rank["mrr"],
                "v3_3b_mrr": final_rank["mrr"],
            }
        )
    result = pd.DataFrame(rows)
    if not result.empty:
        result["delta_top1"] = result.v3_3b_top1 - result.baseline_top1
        result["delta_top3"] = result.v3_3b_top3 - result.baseline_top3
        result["delta_mrr"] = result.v3_3b_mrr - result.baseline_mrr
    return result


def _per_query_table(scored: pd.DataFrame) -> pd.DataFrame:
    group = scored.groupby("query_id", sort=False)
    result = group.agg(
        pair_count=("gene_id", "size"),
        positive_pair_count=("label", "sum"),
        selected_contact_pair_count=("selected_contact_gate", "sum"),
        source_covered_query=("source_covered_query", "max"),
        distal_query=("is_distal", "max"),
        multi_gene_query=("multi_gene_query", "max"),
        low_baseline_confidence_query=("low_baseline_confidence_query", "max"),
        max_abs_residual_delta=("v3_3b_residual_delta", lambda x: float(np.abs(x).max())),
    ).reset_index()

    def top_and_positive_rank(score_col: str, prefix: str) -> pd.DataFrame:
        ordered = scored.sort_values(["query_id", score_col], ascending=[True, False]).copy()
        ordered["_rank"] = ordered.groupby("query_id", sort=False).cumcount() + 1
        top = (
            ordered.drop_duplicates("query_id", keep="first")[["query_id", "gene_id"]]
            .rename(columns={"gene_id": f"{prefix}_top_gene"})
            .reset_index(drop=True)
        )
        positive_rank = (
            ordered.loc[ordered.label.astype(int).eq(1)]
            .groupby("query_id", sort=False)["_rank"]
            .min()
            .rename(f"{prefix}_positive_rank")
            .reset_index()
        )
        return top.merge(positive_rank, on="query_id", how="left")

    baseline = top_and_positive_rank("baseline_calibrated_score", "baseline")
    final = top_and_positive_rank("v3_3b_final_score", "v3_3b")
    result = result.merge(baseline, on="query_id", how="left").merge(
        final,
        on="query_id",
        how="left",
    )
    result["top_gene_changed"] = result.baseline_top_gene.astype(str).ne(
        result.v3_3b_top_gene.astype(str)
    )
    return result


def _bootstrap(
    scored: pd.DataFrame,
    metrics: pd.DataFrame,
    config: V33BFeasibilityConfig,
) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)
    rows = []
    strata = _strata(scored, config)
    for stratum, frame in strata.items():
        if frame.empty or frame.query_id.nunique() < 2:
            continue
        queries = frame.query_id.astype(str).drop_duplicates().to_numpy()
        groups = {
            query: np.flatnonzero(frame.query_id.astype(str).to_numpy() == query)
            for query in queries
        }
        deltas_auprc: list[float] = []
        deltas_mrr: list[float] = []
        for _ in range(config.bootstrap_replicates):
            sampled = rng.choice(queries, size=len(queries), replace=True)
            pieces = [groups[query] for query in sampled]
            idx = np.concatenate(pieces)
            sample = frame.iloc[idx].copy()
            sample["query_id"] = np.concatenate(
                [
                    np.repeat(f"bootstrap_{sample_index}:{query}", len(groups[query]))
                    for sample_index, query in enumerate(sampled)
                ]
            )
            if sample.label.nunique() < 2:
                continue
            baseline_auprc = _safe_auprc(sample.label, sample.baseline_calibrated_score)
            final_auprc = _safe_auprc(sample.label, sample.v3_3b_final_score)
            if np.isfinite(baseline_auprc) and np.isfinite(final_auprc):
                deltas_auprc.append(final_auprc - baseline_auprc)
            baseline_rank = _rank_metrics(sample, "baseline_calibrated_score")
            final_rank = _rank_metrics(sample, "v3_3b_final_score")
            if np.isfinite(baseline_rank["mrr"]) and np.isfinite(final_rank["mrr"]):
                deltas_mrr.append(final_rank["mrr"] - baseline_rank["mrr"])
        metric = metrics.loc[metrics.stratum.eq(stratum)]
        point_delta = float(metric.delta_auprc.iloc[0]) if not metric.empty else math.nan
        point_mrr = float(metric.delta_mrr.iloc[0]) if not metric.empty else math.nan
        low, high = (
            np.quantile(np.asarray(deltas_auprc), [0.025, 0.975])
            if deltas_auprc
            else (math.nan, math.nan)
        )
        mrr_low, mrr_high = (
            np.quantile(np.asarray(deltas_mrr), [0.025, 0.975])
            if deltas_mrr
            else (math.nan, math.nan)
        )
        rows.append(
            {
                "stratum": stratum,
                "comparison": "v3_3b_vs_baseline",
                "point_delta_auprc": point_delta,
                "ci95_low_delta_auprc": float(low) if np.isfinite(low) else math.nan,
                "ci95_high_delta_auprc": float(high) if np.isfinite(high) else math.nan,
                "point_delta_mrr": point_mrr,
                "ci95_low_delta_mrr": float(mrr_low) if np.isfinite(mrr_low) else math.nan,
                "ci95_high_delta_mrr": float(mrr_high) if np.isfinite(mrr_high) else math.nan,
                "valid_auprc_bootstrap_replicates": len(deltas_auprc),
                "valid_mrr_bootstrap_replicates": len(deltas_mrr),
            }
        )
    return pd.DataFrame(rows)


def _null_controls(scored: pd.DataFrame, config: V33BFeasibilityConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)
    rows = []
    base_feature = scored.selected_contact_log1p.to_numpy(float)
    for replicate in range(config.null_replicates):
        for control in ("distance_bin_feature_permutation", "query_gate_permutation"):
            altered = scored.copy()
            if control == "distance_bin_feature_permutation":
                permuted = base_feature.copy()
                for _, index in altered.groupby("distance_bin", sort=False).indices.items():
                    idx = np.asarray(index, dtype=int)
                    permuted[idx] = rng.permutation(permuted[idx])
                altered["selected_contact_log1p"] = permuted
                altered["selected_contact_gate"] = (permuted > 0).astype(float)
            else:
                gates = altered.groupby("query_id", sort=False).selected_contact_gate.max()
                shuffled = pd.Series(rng.permutation(gates.to_numpy()), index=gates.index)
                altered["selected_contact_gate"] = (
                    altered.query_id.astype(str).map(shuffled).fillna(0.0)
                )
                altered.loc[altered.selected_contact_gate.eq(0.0), "selected_contact_log1p"] = 0.0
            control_scored, _ = _fit_oof_residual(altered, config)
            metrics = _metric_rows(control_scored, config)
            for row in metrics.itertuples(index=False):
                rows.append(
                    {
                        "replicate": replicate,
                        "control": control,
                        "stratum": row.stratum,
                        "delta_auprc": row.delta_auprc,
                        "delta_log_loss": row.delta_log_loss,
                        "delta_brier": row.delta_brier,
                        "delta_mrr": row.delta_mrr,
                    }
                )
    return pd.DataFrame(rows)


def _decision(
    metrics: pd.DataFrame,
    bootstrap: pd.DataFrame,
    nulls: pd.DataFrame,
    scored: pd.DataFrame,
    folds: pd.DataFrame,
    config: V33BFeasibilityConfig,
) -> dict[str, Any]:
    primary = metrics.loc[metrics.stratum.eq("selected_source_pairs")]
    primary_boot = bootstrap.loc[bootstrap.stratum.eq("selected_source_pairs")]
    primary_null = nulls.loc[nulls.stratum.eq("selected_source_pairs")]
    no_contact_exact = bool(
        np.allclose(
            scored.loc[scored.selected_contact_gate.eq(0.0), "baseline_calibrated_score"],
            scored.loc[scored.selected_contact_gate.eq(0.0), "v3_3b_final_score"],
            atol=0.0,
        )
    )
    if primary.empty:
        decision = "NO_GO_NO_PRIMARY_STRATUM"
        reasons = ["selected_source_pairs_stratum_missing"]
    else:
        row = primary.iloc[0]
        reasons = []
        if int(row.positive_pair_count) < config.min_primary_positive_count:
            reasons.append("primary_positive_count_below_threshold")
        if int(row.assayed_nonhit_pair_count) < config.min_primary_nonhit_count:
            reasons.append("primary_nonhit_count_below_threshold")
        if (
            not np.isfinite(row.delta_auprc)
            or float(row.delta_auprc) < config.min_practical_delta_auprc
        ):
            reasons.append("primary_delta_auprc_below_practical_threshold")
        if (
            np.isfinite(row.delta_log_loss)
            and float(row.delta_log_loss) > config.max_log_loss_delta
        ):
            reasons.append("primary_log_loss_worse_than_baseline")
        if np.isfinite(row.delta_brier) and float(row.delta_brier) > config.max_brier_delta:
            reasons.append("primary_brier_worse_than_baseline")
        if not no_contact_exact:
            reasons.append("no_contact_rows_changed")
        ci_pass = bool(
            not primary_boot.empty
            and np.isfinite(primary_boot.ci95_low_delta_auprc.iloc[0])
            and float(primary_boot.ci95_low_delta_auprc.iloc[0]) > 0.0
        )
        if not ci_pass:
            reasons.append("primary_bootstrap_ci_does_not_exclude_zero")
        null_max = (
            float(primary_null.delta_auprc.max())
            if not primary_null.empty and primary_null.delta_auprc.notna().any()
            else math.nan
        )
        if (
            np.isfinite(null_max)
            and np.isfinite(row.delta_auprc)
            and float(row.delta_auprc) <= null_max
        ):
            reasons.append("primary_gain_not_above_null_controls")
        if not reasons:
            decision = "GO_V3_3B_FEASIBILITY"
        elif (
            np.isfinite(row.delta_auprc)
            and float(row.delta_auprc) > 0.0
            and no_contact_exact
            and "primary_gain_not_above_null_controls" not in reasons
        ):
            decision = "PARTIAL_GO_POSITIVE_BUT_NOT_CLAIMABLE"
        else:
            decision = "NO_GO_V3_3B"
    return {
        "schema_version": SCHEMA_VERSION,
        "phase": "V3.3b intact-HiC-gated residual feasibility",
        "decision": decision,
        "audit_mode": config.audit_mode,
        "bootstrap_replicates": int(config.bootstrap_replicates),
        "null_replicates": int(config.null_replicates),
        "failure_reasons": reasons,
        "no_contact_rows_exact_baseline": no_contact_exact,
        "fold_count": int(folds.fold.nunique()) if not folds.empty else 0,
        "folds_converged": bool(folds.converged.fillna(False).all())
        if not folds.empty
        else False,
        "claim_boundary": {
            "not_a_paper_performance_claim": True,
            "only_selected_intact_hic_source": True,
            "no_gwas_performance_claim": True,
            "single_feature_offset_residual_only": True,
        },
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    metrics: pd.DataFrame,
    bootstrap: pd.DataFrame,
    nulls: pd.DataFrame,
    runtime: pd.DataFrame,
) -> None:
    text = f"""# 3D-RPFM V3.3b intact-HiC-gated residual feasibility

Decision: `{decision["decision"]}`

This sprint tests whether the V3.3-selected intact Hi-C contact source can
support a narrow, source-covered residual model. It is not a paper-level
performance claim.

## Decision

```json
{json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True)}
```

## Metrics by stratum

```text
{metrics.to_string(index=False)}
```

## Grouped bootstrap

```text
{bootstrap.to_string(index=False)}
```

## Null controls

```text
{nulls.to_string(index=False)}
```

## Runtime profile

```text
{runtime.to_string(index=False)}
```
"""
    (output / "v3_3b_feasibility_report.md").write_text(text, encoding="utf-8")


def run_v3_3b_intact_hic_residual_feasibility(
    config: V33BFeasibilityConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    config = _resolve_config(config)
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    runtime_rows: list[dict[str, Any]] = []

    def mark(stage: str, func: Any) -> Any:
        start = time.perf_counter()
        result = func()
        runtime_rows.append({"stage": stage, "seconds": time.perf_counter() - start})
        return result

    scores = mark("load_scores", lambda: _load_scores(config))
    contacts = mark(
        "load_selected_contacts",
        lambda: _load_primary_contacts(
            type(
                "_Cfg",
                (),
                {"primary_contact_pairs": config.selected_contact_pairs},
            )()
        ),
    )
    frame = mark("build_selected_contact_feature", lambda: _selected_contact_feature(scores, contacts))
    scored, folds = mark("fit_oof_residual", lambda: _fit_oof_residual(frame, config))
    metrics = mark("metric_rows", lambda: _metric_rows(scored, config))
    per_query = mark("per_query_table", lambda: _per_query_table(scored))
    bootstrap = mark("grouped_bootstrap", lambda: _bootstrap(scored, metrics, config))
    nulls = mark("null_controls", lambda: _null_controls(scored, config))
    decision = mark("decision", lambda: _decision(metrics, bootstrap, nulls, scored, folds, config))
    runtime = pd.DataFrame(runtime_rows)

    scored.to_parquet(output / "v3_3b_scored_pairs.parquet", index=False)
    scored.to_csv(output / "v3_3b_scored_pairs.tsv", sep="\t", index=False)
    folds.to_csv(output / "v3_3b_fold_models.tsv", sep="\t", index=False)
    metrics.to_csv(output / "v3_3b_metric_by_stratum.tsv", sep="\t", index=False)
    per_query.to_csv(output / "v3_3b_per_query.tsv", sep="\t", index=False)
    bootstrap.to_csv(output / "v3_3b_grouped_bootstrap.tsv", sep="\t", index=False)
    nulls.to_csv(output / "v3_3b_null_control_metrics.tsv", sep="\t", index=False)
    runtime.to_csv(output / "v3_3b_runtime_profile.tsv", sep="\t", index=False)
    (output / "v3_3b_decision.json").write_text(
        json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "model_type": "v3_3b_single_source_offset_residual_feasibility",
        "selected_contact_pairs": str(config.selected_contact_pairs),
        "feature": "selected_contact_log1p",
        "gate": "selected_contact_gate",
        "offset": "baseline_calibrated_score",
        "l2_penalty": config.l2_penalty,
        "fold_models": folds.to_dict("records"),
        "not_for_deployment": True,
    }
    (output / "v3_3b_model_artifact.json").write_text(
        json.dumps(_json_safe(artifact), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_report(output, decision, metrics, bootstrap, nulls, runtime)
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v3_3b_intact_hic_residual_feasibility",
                "v3_1_root": str(config.v3_1_root),
                "selected_contact_pairs": str(config.selected_contact_pairs),
                "audit_mode": config.audit_mode,
                "bootstrap_replicates": config.bootstrap_replicates,
                "null_replicates": config.null_replicates,
                "seed": config.seed,
            },
            input_paths=[
                config.v3_1_root / "models" / "contact_context_primary" / "oof_scores.parquet",
                config.v3_1_root / "models" / "contact_context_primary" / "heldout_scores.parquet",
                config.selected_contact_pairs,
            ],
            random_seed=config.seed,
        ),
        output / "provenance.json",
    )
    script = (
        Path(__file__).resolve().parents[3]
        / "workflow"
        / "scripts"
        / "run_v3_3b_intact_hic_residual_feasibility.py"
    )
    if script.exists():
        scripts = output / "scripts"
        scripts.mkdir(exist_ok=True)
        shutil.copy2(script, scripts / script.name)
    freeze_path = output / "v3_3b_freeze_manifest.json"
    freeze = {
        "schema_version": SCHEMA_VERSION,
        "freeze_id": "v3_3b_intact_hic_residual_feasibility_20260629",
        "created_at_utc": now_utc(),
        "files": [
            {
                "relative_path": path.relative_to(output).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in sorted(output.rglob("*"))
            if path.is_file() and path != freeze_path
        ],
    }
    freeze_path.write_text(
        json.dumps(_json_safe(freeze), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return decision
