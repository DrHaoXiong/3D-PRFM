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
from sklearn.metrics import average_precision_score

from rpfm.domain.v4_18.query_artifact_validation import build_strata
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.20.0"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_20_decomposition_gate_20260701"
)
DEFAULT_V417_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630"
)
DEFAULT_V419_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260701"
)

PRIMARY_STRATA = (
    "clean_external_eval",
    "strict_heldout_eval",
    "direct_supported_distal_ge_50kb",
    "heldout_direct_supported_distal_ge_50kb",
    "abc_missing_contact_covered",
)

SCORE_COLUMNS = {
    "M2_baseline": "M2_s0_score",
    "V417_pair_residual": "M3_residual_score",
    "V419_query_softmax": "V419_query_score",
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
class V420DecompositionGateConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v417_output_dir: Path = DEFAULT_V417_DIR
    v419_output_dir: Path = DEFAULT_V419_DIR
    target_coverages: tuple[float, ...] = (0.80, 0.90, 0.95)
    min_concentrated_queries: int = 50
    min_concentrated_positive_queries: int = 20
    useful_set_fraction: float = 0.50
    useful_set_max_size: int = 5
    weak_baseline_gap_quantile: float = 0.50


def read_scores(config: V420DecompositionGateConfig) -> pd.DataFrame:
    v417_path = config.v417_output_dir / "v4_17_calibrated_score_table.parquet"
    if not v417_path.exists():
        raise FileNotFoundError(v417_path)
    scores = pd.read_parquet(v417_path)
    v419_path = config.v419_output_dir / "v4_19_score_table.parquet"
    if v419_path.exists():
        v419 = pd.read_parquet(v419_path)
        score_cols = [column for column in ["V419_query_score", "V419_query_delta"] if column in v419.columns]
        merge_key = None
        for candidate_key in ["row_id_v4_15", "denominator_row_id"]:
            if (
                candidate_key in scores.columns
                and candidate_key in v419.columns
                and not scores[candidate_key].duplicated().any()
                and not v419[candidate_key].duplicated().any()
            ):
                merge_key = candidate_key
                break
        if merge_key and score_cols:
            scores = scores.merge(
                v419[[merge_key, *score_cols]],
                on=merge_key,
                how="left",
                validate="one_to_one",
            )
            scores["_v419_alignment_mode"] = f"stable_key:{merge_key}"
        else:
            alignment_keys = [
                column
                for column in ["dataset_id", "source_file", "assay_context", "query_id", "pair_id", "gene_id"]
                if column in scores.columns and column in v419.columns
            ]
            aligned = len(scores) == len(v419) and all(
                scores[column].astype("string").fillna("<NA>").reset_index(drop=True).equals(
                    v419[column].astype("string").fillna("<NA>").reset_index(drop=True)
                )
                for column in alignment_keys
            )
            if aligned and score_cols:
                for column in score_cols:
                    scores[column] = v419[column].to_numpy()
                scores["_v419_alignment_mode"] = "row_order_with_key_validation"
            else:
                scores["_v419_alignment_mode"] = "unavailable_no_valid_key"
    if "V419_query_score" not in scores.columns:
        scores["V419_query_score"] = scores["M2_s0_score"]
        scores["V419_query_delta"] = 0.0
    scores = scores.loc[scores["label_status"].isin(["positive", "assayed_nonhit"])].copy()
    scores["label_value"] = scores["label_value"].astype(int)
    scores["distance_to_tss"] = pd.to_numeric(scores["distance_to_tss"], errors="coerce").abs()
    scores = scores.loc[scores["distance_to_tss"].notna()].reset_index(drop=True)
    scores["V419_query_score"] = pd.to_numeric(
        scores["V419_query_score"], errors="coerce"
    ).fillna(scores["M2_s0_score"])
    scores["V419_query_delta"] = pd.to_numeric(scores["V419_query_delta"], errors="coerce").fillna(0.0)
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
        scores[column] = scores[column].fillna(False).astype(bool)
    scores["_direct_score"] = direct_evidence_score(scores)
    return scores


def direct_evidence_score(scores: pd.DataFrame) -> pd.Series:
    components = []
    for column in ["primary_re2g_score", "nasser_contact_score", "encode_contact_score"]:
        if column in scores.columns:
            components.append(pd.to_numeric(scores[column], errors="coerce").fillna(0.0).clip(lower=0.0))
    if not components:
        return pd.Series(0.0, index=scores.index)
    value = sum(components)
    if "primary_re2g_available" in scores.columns:
        value = value + scores["primary_re2g_available"].astype(float)
    if "contact_available" in scores.columns:
        value = value + 0.25 * scores["contact_available"].astype(float)
    return value.astype(float)


def _rank_summary(group: pd.DataFrame, score_col: str) -> dict[str, Any]:
    ordered = group.sort_values(score_col, ascending=False, kind="mergesort").reset_index(drop=True)
    labels = ordered["label_value"].to_numpy(int)
    positive_positions = np.flatnonzero(labels == 1) + 1
    score_values = ordered[score_col].to_numpy(float)
    top_gap = float(score_values[0] - score_values[1]) if len(score_values) > 1 else math.inf
    return {
        f"{score_col}_top_gene_id": ordered.loc[0, "gene_id"],
        f"{score_col}_top_gene_symbol": ordered.loc[0, "gene_symbol"] if "gene_symbol" in ordered else "",
        f"{score_col}_top_is_positive": bool(labels[0] == 1),
        f"{score_col}_best_positive_rank": int(positive_positions.min()) if positive_positions.size else -1,
        f"{score_col}_top_gap": top_gap,
    }


def _entropy(values: np.ndarray) -> float:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean) & (clean > 0)]
    if clean.size == 0:
        return math.nan
    probs = clean / clean.sum()
    entropy = -float(np.sum(probs * np.log(probs)))
    return entropy / math.log(clean.size) if clean.size > 1 else 0.0


def query_rank_table(scores: pd.DataFrame, config: V420DecompositionGateConfig) -> pd.DataFrame:
    gap_values = []
    for _, group in scores.groupby("query_id", sort=False):
        if group["label_value"].max() < 1 or group["label_value"].min() > 0:
            continue
        gap_values.append(_rank_summary(group, "M2_s0_score")["M2_s0_score_top_gap"])
    finite_gap = np.asarray([gap for gap in gap_values if np.isfinite(gap)], dtype=float)
    weak_gap_threshold = (
        float(np.quantile(finite_gap, config.weak_baseline_gap_quantile))
        if finite_gap.size
        else math.nan
    )
    rows: list[dict[str, Any]] = []
    for query_id, group in scores.groupby("query_id", sort=False):
        if group["label_value"].max() < 1 or group["label_value"].min() > 0:
            continue
        direct = group["_direct_score"].to_numpy(float)
        order = np.argsort(-direct, kind="mergesort")
        direct_sorted = direct[order]
        direct_gap = (
            float(direct_sorted[0] - direct_sorted[1])
            if direct_sorted.size > 1
            else float(direct_sorted[0])
            if direct_sorted.size == 1
            else 0.0
        )
        direct_top_label = int(group.iloc[order[0]]["label_value"]) if direct_sorted.size else 0
        positive_direct_max = float(group.loc[group["label_value"].eq(1), "_direct_score"].max())
        nonhit_direct_max = float(group.loc[group["label_value"].eq(0), "_direct_score"].max())
        base = {
            "query_id": query_id,
            "dataset_id": group["dataset_id"].iloc[0],
            "assay_context": group["assay_context"].iloc[0] if "assay_context" in group else "",
            "candidate_count": int(len(group)),
            "positive_count": int(group["label_value"].sum()),
            "nonhit_count": int((group["label_value"] == 0).sum()),
            "primary_direct_supported_count": int(group["primary_direct_supported"].sum()),
            "contact_supported_count": int(group["contact_available"].sum()),
            "re2g_supported_count": int(group["primary_re2g_available"].sum()),
            "abc_available_count": int(group["abc_available"].sum()),
            "distal_fraction": float(group["distance_to_tss"].ge(50_000).mean()),
            "abc_missing_contact_covered_any": bool(group["abc_missing_contact_covered"].any()),
            "direct_entropy_norm": _entropy(direct),
            "direct_top1_top2_gap": direct_gap,
            "direct_top_gene_is_positive": bool(direct_top_label == 1),
            "positive_direct_max": positive_direct_max,
            "nonhit_direct_max": nonhit_direct_max,
            "positive_direct_margin": positive_direct_max - nonhit_direct_max,
        }
        for score_col in SCORE_COLUMNS.values():
            base.update(_rank_summary(group, score_col))
        base["rank_delta_v417_minus_m2"] = (
            base["M3_residual_score_best_positive_rank"] - base["M2_s0_score_best_positive_rank"]
        )
        base["rank_delta_v419_minus_m2"] = (
            base["V419_query_score_best_positive_rank"] - base["M2_s0_score_best_positive_rank"]
        )
        base["v417_rank_status"] = (
            "improved"
            if base["rank_delta_v417_minus_m2"] < 0
            else "harmed"
            if base["rank_delta_v417_minus_m2"] > 0
            else "unchanged"
        )
        base["v419_rank_status"] = (
            "improved"
            if base["rank_delta_v419_minus_m2"] < 0
            else "harmed"
            if base["rank_delta_v419_minus_m2"] > 0
            else "unchanged"
        )
        base["baseline_weak_by_gap"] = bool(
            np.isfinite(base["M2_s0_score_top_gap"])
            and np.isfinite(weak_gap_threshold)
            and base["M2_s0_score_top_gap"] <= weak_gap_threshold
        )
        base["concentrated_direct_evidence"] = bool(
            base["positive_direct_max"] > 0
            and base["direct_top_gene_is_positive"]
            and base["positive_direct_margin"] > 0
        )
        rows.append(base)
    return pd.DataFrame(rows)


def harm_attribution(rank: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "candidate_count",
        "positive_count",
        "primary_direct_supported_count",
        "contact_supported_count",
        "re2g_supported_count",
        "abc_available_count",
        "distal_fraction",
        "direct_entropy_norm",
        "direct_top1_top2_gap",
        "positive_direct_max",
        "nonhit_direct_max",
        "positive_direct_margin",
        "M2_s0_score_best_positive_rank",
        "M2_s0_score_top_gap",
    ]
    rows: list[dict[str, Any]] = []
    for status_col in ["v417_rank_status", "v419_rank_status"]:
        for status, group in rank.groupby(status_col, dropna=False):
            row: dict[str, Any] = {
                "comparison": status_col.replace("_rank_status", ""),
                "rank_status": status,
                "query_count": int(len(group)),
                "fraction": float(len(group) / len(rank)) if len(rank) else math.nan,
                "direct_top_gene_positive_fraction": float(group["direct_top_gene_is_positive"].mean()),
                "concentrated_direct_fraction": float(group["concentrated_direct_evidence"].mean()),
                "baseline_weak_fraction": float(group["baseline_weak_by_gap"].mean()),
            }
            for col in numeric_cols:
                row[f"mean_{col}"] = float(pd.to_numeric(group[col], errors="coerce").mean())
            rows.append(row)
    return pd.DataFrame(rows)


def _pair_metrics(frame: pd.DataFrame, score_col: str) -> dict[str, float]:
    if frame.empty or frame["label_value"].nunique() < 2:
        return {"pair_auprc": math.nan}
    return {
        "pair_auprc": float(
            average_precision_score(frame["label_value"].to_numpy(int), frame[score_col].to_numpy(float))
        )
    }


def _query_metric_from_rank(rank: pd.DataFrame, score_col: str) -> dict[str, float]:
    top = pd.to_numeric(rank[f"{score_col}_top_is_positive"], errors="coerce")
    best_rank = pd.to_numeric(rank[f"{score_col}_best_positive_rank"], errors="coerce")
    return {
        "query_top1": float(top.mean()) if len(top) else math.nan,
        "query_top3": float(best_rank.le(3).mean()) if len(best_rank) else math.nan,
        "query_mrr": float((1.0 / best_rank.replace(0, np.nan)).mean()) if len(best_rank) else math.nan,
    }


def pair_vs_query_decomposition(scores: pd.DataFrame, rank: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    score_to_rank = {
        "M2_baseline": "M2_s0_score",
        "V417_pair_residual": "M3_residual_score",
        "V419_query_softmax": "V419_query_score",
    }
    strata = build_strata(scores)
    for stratum, mask in strata.items():
        subset = scores.loc[mask].copy()
        query_ids = set(subset["query_id"].unique())
        rank_subset = rank.loc[rank["query_id"].isin(query_ids)].copy()
        if subset["label_value"].sum() < 1 or (subset["label_value"] == 0).sum() < 1 or rank_subset.empty:
            continue
        base_pair = _pair_metrics(subset, "M2_s0_score")["pair_auprc"]
        base_query = _query_metric_from_rank(rank_subset, "M2_s0_score")
        for method, score_col in score_to_rank.items():
            pair = _pair_metrics(subset, score_col)
            query = _query_metric_from_rank(rank_subset, score_col)
            rows.append(
                {
                    "stratum": stratum,
                    "method": method,
                    "pair_count": int(len(subset)),
                    "query_count": int(len(rank_subset)),
                    "positive_pair_count": int(subset["label_value"].sum()),
                    "pair_auprc": pair["pair_auprc"],
                    "delta_pair_auprc_vs_m2": pair["pair_auprc"] - base_pair,
                    "query_top1": query["query_top1"],
                    "delta_query_top1_vs_m2": query["query_top1"] - base_query["query_top1"],
                    "query_top3": query["query_top3"],
                    "delta_query_top3_vs_m2": query["query_top3"] - base_query["query_top3"],
                    "query_mrr": query["query_mrr"],
                    "delta_query_mrr_vs_m2": query["query_mrr"] - base_query["query_mrr"],
                }
            )
    return pd.DataFrame(rows)


def concentrated_evidence_gate(rank: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    strata = {
        "concentrated_direct_all": rank["concentrated_direct_evidence"],
        "concentrated_direct_and_baseline_weak": rank["concentrated_direct_evidence"]
        & rank["baseline_weak_by_gap"],
        "abc_missing_contact_concentrated": rank["concentrated_direct_evidence"]
        & rank["abc_missing_contact_covered_any"],
    }
    for name, mask in strata.items():
        subset = rank.loc[mask].copy()
        rows.append(
            {
                "stratum": name,
                "query_count": int(len(subset)),
                "positive_query_count": int(len(subset)),
                "mean_candidate_count": float(subset["candidate_count"].mean()) if len(subset) else math.nan,
                "v417_improved_fraction": float(subset["v417_rank_status"].eq("improved").mean())
                if len(subset)
                else math.nan,
                "v417_harmed_fraction": float(subset["v417_rank_status"].eq("harmed").mean())
                if len(subset)
                else math.nan,
                "v419_improved_fraction": float(subset["v419_rank_status"].eq("improved").mean())
                if len(subset)
                else math.nan,
                "v419_harmed_fraction": float(subset["v419_rank_status"].eq("harmed").mean())
                if len(subset)
                else math.nan,
                "mean_v417_rank_delta": float(subset["rank_delta_v417_minus_m2"].mean())
                if len(subset)
                else math.nan,
                "mean_v419_rank_delta": float(subset["rank_delta_v419_minus_m2"].mean())
                if len(subset)
                else math.nan,
            }
        )
    return pd.DataFrame(rows)


def _conformal_threshold(calibration: pd.DataFrame, prob_col: str, target: float) -> float:
    positives = calibration.loc[calibration["label_value"].eq(1), prob_col].dropna().to_numpy(float)
    if positives.size == 0:
        return math.nan
    nonconformity = 1.0 - positives
    q_level = min(1.0, math.ceil((positives.size + 1) * target) / positives.size)
    threshold_nonconformity = float(np.quantile(nonconformity, q_level, method="higher"))
    return 1.0 - threshold_nonconformity


def conformal_set_audit(scores: pd.DataFrame, config: V420DecompositionGateConfig) -> pd.DataFrame:
    prob_cols = {
        "M2_baseline": "M2_calibrated_probability",
        "V417_pair_residual": "M3_calibrated_probability",
    }
    rows: list[dict[str, Any]] = []
    calibration = scores.loc[scores["is_development_train"]].copy()
    evaluation_masks = build_strata(scores)
    for method, prob_col in prob_cols.items():
        if prob_col not in scores.columns:
            continue
        for target in config.target_coverages:
            threshold = _conformal_threshold(calibration, prob_col, target)
            for stratum, mask in evaluation_masks.items():
                eval_frame = scores.loc[mask & ~scores["is_development_train"]].copy()
                if eval_frame.empty:
                    continue
                query_rows = []
                for query_id, group in eval_frame.groupby("query_id", sort=False):
                    if group["label_value"].max() < 1 or group["label_value"].min() > 0:
                        continue
                    selected = group.loc[group[prob_col].ge(threshold)]
                    covered = bool(selected["label_value"].eq(1).any()) if len(selected) else False
                    useful_limit = min(
                        config.useful_set_max_size,
                        max(1, math.ceil(config.useful_set_fraction * len(group))),
                    )
                    query_rows.append(
                        {
                            "query_id": query_id,
                            "candidate_count": int(len(group)),
                            "set_size": int(len(selected)),
                            "covered": covered,
                            "abstain_empty": len(selected) == 0,
                            "uninformative_large_set": len(selected) > useful_limit,
                        }
                    )
                q = pd.DataFrame(query_rows)
                if q.empty:
                    continue
                rows.append(
                    {
                        "method": method,
                        "probability_column": prob_col,
                        "target_coverage": target,
                        "threshold": threshold,
                        "stratum": stratum,
                        "query_count": int(len(q)),
                        "empirical_query_coverage": float(q["covered"].mean()),
                        "mean_set_size": float(q["set_size"].mean()),
                        "median_set_size": float(q["set_size"].median()),
                        "mean_set_fraction": float((q["set_size"] / q["candidate_count"]).mean()),
                        "empty_abstention_fraction": float(q["abstain_empty"].mean()),
                        "large_set_abstention_fraction": float(q["uninformative_large_set"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def selective_assignment_audit(rank: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    selectors = {
        "baseline_gap": "M2_s0_score_top_gap",
        "direct_concentration_margin": "positive_direct_margin",
        "residual_abs_shift": "rank_delta_v417_minus_m2",
    }
    for method_name, score_col in {
        "M2_baseline": "M2_s0_score",
        "V417_pair_residual": "M3_residual_score",
        "V419_query_softmax": "V419_query_score",
    }.items():
        correct = rank[f"{score_col}_top_is_positive"].astype(bool)
        for selector_name, selector_col in selectors.items():
            values = pd.to_numeric(rank[selector_col], errors="coerce")
            if selector_name == "residual_abs_shift":
                values = values.abs()
            for fraction in [0.1, 0.2, 0.5, 1.0]:
                n = max(1, int(math.ceil(fraction * len(rank))))
                selected = values.sort_values(ascending=False).index[:n]
                rows.append(
                    {
                        "method": method_name,
                        "selector": selector_name,
                        "selected_fraction": fraction,
                        "selected_query_count": int(len(selected)),
                        "abstention_fraction": float(1.0 - len(selected) / len(rank)) if len(rank) else math.nan,
                        "top1_accuracy_selected": float(correct.loc[selected].mean()) if len(selected) else math.nan,
                        "mean_candidate_count_selected": float(rank.loc[selected, "candidate_count"].mean())
                        if len(selected)
                        else math.nan,
                    }
                )
    return pd.DataFrame(rows)


def fair_denominator_audit(scores: pd.DataFrame, rank: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "denominator_view": "current_v4_17_assayed_panel",
            "available": True,
            "pair_count": int(len(scores)),
            "query_count": int(scores["query_id"].nunique()),
            "positive_pair_count": int(scores["label_value"].sum()),
            "nonhit_pair_count": int((scores["label_value"] == 0).sum()),
            "unassayed_or_masked_pair_count": 0,
            "interpretation": (
                "The loaded V4.17 score table contains positive and assayed non-hit rows only; "
                "a larger unassayed full candidate universe is not present in this artifact."
            ),
        },
        {
            "denominator_view": "full_unassayed_candidate_universe",
            "available": False,
            "pair_count": math.nan,
            "query_count": math.nan,
            "positive_pair_count": math.nan,
            "nonhit_pair_count": math.nan,
            "unassayed_or_masked_pair_count": math.nan,
            "interpretation": (
                "Cannot test whether the E1-to-E2 gap narrows relative to a full unassayed universe "
                "without loading masked/unassayed candidate rows."
            ),
        },
    ]
    direct_only = scores.loc[scores["primary_direct_supported"]]
    if not direct_only.empty:
        rows.append(
            {
                "denominator_view": "direct_supported_assayed_subset",
                "available": True,
                "pair_count": int(len(direct_only)),
                "query_count": int(direct_only["query_id"].nunique()),
                "positive_pair_count": int(direct_only["label_value"].sum()),
                "nonhit_pair_count": int((direct_only["label_value"] == 0).sum()),
                "unassayed_or_masked_pair_count": 0,
                "interpretation": (
                    "Diagnostic subset for direct-supported pairs; not a fair replacement for the full "
                    "assayed denominator because it conditions on evidence availability."
                ),
            }
        )
    rows.append(
        {
            "denominator_view": "rank_table_evaluable_queries",
            "available": True,
            "pair_count": int(rank["candidate_count"].sum()) if len(rank) else 0,
            "query_count": int(len(rank)),
            "positive_pair_count": int(rank["positive_count"].sum()) if len(rank) else 0,
            "nonhit_pair_count": int(rank["nonhit_count"].sum()) if len(rank) else 0,
            "unassayed_or_masked_pair_count": 0,
            "interpretation": "Queries used for within-query ranking have at least one positive and one assayed non-hit.",
        }
    )
    return pd.DataFrame(rows)


def build_decision(
    concentrated: pd.DataFrame,
    conformal: pd.DataFrame,
    fair: pd.DataFrame,
    config: V420DecompositionGateConfig | None = None,
) -> dict[str, Any]:
    config = config or V420DecompositionGateConfig()
    concentrated_row = concentrated.loc[concentrated["stratum"].eq("concentrated_direct_and_baseline_weak")]
    concentrated_ready = bool(
        not concentrated_row.empty
        and int(concentrated_row.iloc[0]["query_count"]) >= config.min_concentrated_queries
        and int(concentrated_row.iloc[0]["positive_query_count"])
        >= config.min_concentrated_positive_queries
        and float(concentrated_row.iloc[0]["v417_improved_fraction"])
        > float(concentrated_row.iloc[0]["v417_harmed_fraction"])
    )
    conformal_pairs = []
    if not conformal.empty and {"target_coverage", "stratum", "method", "mean_set_size"}.issubset(
        conformal.columns
    ):
        for target in sorted(conformal["target_coverage"].dropna().unique()):
            subset = conformal.loc[
                conformal["target_coverage"].eq(target)
                & conformal["stratum"].isin(
                    ["clean_external_eval", "strict_heldout_eval", "abc_missing_contact_covered"]
                )
            ]
            pivot = subset.pivot_table(
                index="stratum", columns="method", values="mean_set_size", aggfunc="first"
            )
            if {"M2_baseline", "V417_pair_residual"}.issubset(pivot.columns):
                conformal_pairs.append(bool((pivot["V417_pair_residual"] < pivot["M2_baseline"]).any()))
    conformal_feasible = any(conformal_pairs)
    full_denominator_available = bool(
        fair.loc[fair["denominator_view"].eq("full_unassayed_candidate_universe"), "available"].fillna(False).any()
    )
    if conformal_feasible:
        decision = "V4_20_SET_VALUED_ASSIGNMENT_FEASIBLE_QUERY_RANKING_STILL_LIMITED"
    elif concentrated_ready:
        decision = "V4_20_COMPETITOR_AWARE_STRATUM_POSSIBLE"
    else:
        decision = "V4_20_NO_QUERY_RANK_RESCUE_SET_VALUED_OR_FALSIFICATION_PATH_ONLY"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": decision,
        "concentrated_evidence_stratum_ready": concentrated_ready,
        "conformal_set_assignment_feasible": conformal_feasible,
        "full_unassayed_denominator_available": full_denominator_available,
        "performance_claim_allowed": False,
        "gate_parameters": {
            "min_concentrated_queries": config.min_concentrated_queries,
            "min_concentrated_positive_queries": config.min_concentrated_positive_queries,
            "useful_set_fraction": config.useful_set_fraction,
            "useful_set_max_size": config.useful_set_max_size,
            "target_coverages": list(config.target_coverages),
        },
        "claim_boundary": [
            "V4.20 is a decomposition gate and does not train or tune a new model.",
            "Query-level ranking, pair-level discrimination, and set-valued coverage are separate estimands.",
            "Conformal coverage is within-distribution over the perturbation denominator; it is not a GWAS truth guarantee.",
            "The full unassayed candidate universe is not available in the V4.17 score artifact.",
        ],
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    concentrated: pd.DataFrame,
    conformal: pd.DataFrame,
    fair: pd.DataFrame,
    pair_query: pd.DataFrame,
    harm: pd.DataFrame,
) -> None:
    report = f"""# V4.20 decomposition gate

Schema version: `{SCHEMA_VERSION}`

## Decision

`{decision["overall_decision"]}`

- Concentrated-evidence stratum ready: `{decision["concentrated_evidence_stratum_ready"]}`
- Conformal set assignment feasible: `{decision["conformal_set_assignment_feasible"]}`
- Full unassayed denominator available: `{decision["full_unassayed_denominator_available"]}`
- Performance claim allowed: `false`

## Concentrated-evidence gate

```text
{concentrated.to_string(index=False) if len(concentrated) else "No concentrated-evidence rows."}
```

## Conformal set-valued assignment audit

```text
{conformal.head(80).to_string(index=False) if len(conformal) else "No conformal rows."}
```

## Fair denominator audit

```text
{fair.to_string(index=False) if len(fair) else "No denominator rows."}
```

## Pair-vs-query decomposition

```text
{pair_query.head(80).to_string(index=False) if len(pair_query) else "No pair/query rows."}
```

## Harm attribution

```text
{harm.to_string(index=False) if len(harm) else "No harm attribution rows."}
```
"""
    (output / "v4_20_decomposition_gate_report.md").write_text(report, encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_20_freeze_manifest.json"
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


def run_v4_20_decomposition_gate(
    config: V420DecompositionGateConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    scores = read_scores(config)
    rank = query_rank_table(scores, config)
    harm = harm_attribution(rank)
    pair_query = pair_vs_query_decomposition(scores, rank)
    concentrated = concentrated_evidence_gate(rank)
    conformal = conformal_set_audit(scores, config)
    selective = selective_assignment_audit(rank)
    fair = fair_denominator_audit(scores, rank)
    decision = build_decision(concentrated, conformal, fair, config)

    rank.to_csv(output / "v4_20_query_rank_table.tsv", sep="\t", index=False)
    harm.to_csv(output / "v4_20_query_harm_attribution.tsv", sep="\t", index=False)
    pair_query.to_csv(output / "v4_20_pair_vs_query_decomposition.tsv", sep="\t", index=False)
    concentrated.to_csv(output / "v4_20_concentrated_evidence_gate.tsv", sep="\t", index=False)
    conformal.to_csv(output / "v4_20_conformal_set_coverage.tsv", sep="\t", index=False)
    selective.to_csv(output / "v4_20_selective_assignment_audit.tsv", sep="\t", index=False)
    fair.to_csv(output / "v4_20_fair_denominator_audit.tsv", sep="\t", index=False)
    _write_json(output / "v4_20_decision.json", decision)
    _write_report(output, decision, concentrated, conformal, fair, pair_query, harm)
    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_20_decomposition_gate",
                "trained_new_model": False,
                "target_coverages": list(config.target_coverages),
            },
            input_paths=[
                config.v417_output_dir / "v4_17_calibrated_score_table.parquet",
                config.v419_output_dir / "v4_19_score_table.parquet",
            ],
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script_dir = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script_dir.exists():
        for script in sorted(source_script_dir.glob("run_v4_20_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return decision
