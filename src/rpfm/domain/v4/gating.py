from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import V4Config
from .schemas import (
    CORE_V4_REGIMES,
    LEGACY_FEATURE_ROLES,
    NEW_RESIDUAL_PRIMARY_ROLES,
    SUPERVISED_LABEL_STATUSES,
)


DISTANCE_BINS = [10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, np.inf]
DISTANCE_BIN_LABELS = ["10-25kb", "25-50kb", "50-100kb", "100-250kb", "250-500kb", "500kb-1Mb", ">1Mb"]


def build_distance_matched_distal_pairs(
    config: V4Config,
    label_registry: pd.DataFrame,
    universe: pd.DataFrame,
    *,
    ratio: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a real distal positive/non-hit distance-matched subset.

    This deliberately returns an empty pair table when matching cannot be done;
    it never aliases the distal stratum to a distance-matched stratum.
    """

    if label_registry.empty:
        empty_summary = pd.DataFrame(
            [
                {
                    "distance_bin": "all",
                    "positive_count": 0,
                    "available_nonhit_count": 0,
                    "matched_nonhit_count": 0,
                    "unmatched_positive_count": 0,
                    "dataset_count": 0,
                    "query_count": 0,
                    "cell_context_count": 0,
                    "matching_ratio": ratio,
                    "matching_status": "NOT_EVALUABLE",
                }
            ]
        )
        return pd.DataFrame(), empty_summary
    frame = label_registry.loc[
        :,
        [
            "pair_id",
            "query_id",
            "gene_id",
            "dataset_id",
            "cell_context",
            "label_status",
            "label_value",
            "is_distal",
            "is_promoter_proximal",
        ],
    ].merge(
        universe.loc[:, ["pair_id", "distance_to_tss", "promoter_proximal_flag"]],
        on="pair_id",
        how="left",
    )
    frame = frame.loc[frame.label_status.isin(SUPERVISED_LABEL_STATUSES)].copy()
    distance = pd.to_numeric(frame.distance_to_tss, errors="coerce").abs()
    frame["distance_abs"] = distance
    frame["distance_bin"] = pd.cut(
        distance,
        bins=DISTANCE_BINS,
        labels=DISTANCE_BIN_LABELS,
        include_lowest=True,
        right=False,
    ).astype(str)
    promoter = frame.is_promoter_proximal.fillna(False).astype(bool) | frame.promoter_proximal_flag.fillna(False).astype(bool)
    eligible = frame.is_distal.fillna(False).astype(bool) & ~promoter & distance.notna() & distance.ge(10_000)
    frame = frame.loc[eligible & frame.distance_bin.ne("nan")].copy()
    rng = np.random.default_rng(config.random_seed)
    selected_rows: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    for bin_name, bin_frame in frame.groupby("distance_bin", sort=False):
        positives = bin_frame.loc[bin_frame.label_status.eq("positive")].copy()
        nonhits = bin_frame.loc[bin_frame.label_status.eq("assayed_nonhit")].copy()
        used_nonhits: set[str] = set()
        matched_positive_ids: list[str] = []
        matched_nonhit_ids: list[str] = []
        for positive in positives.itertuples(index=False):
            pool = nonhits.loc[~nonhits.pair_id.isin(used_nonhits)].copy()
            preferred = pool.loc[
                pool.dataset_id.eq(positive.dataset_id)
                & pool.cell_context.eq(positive.cell_context)
                & pool.query_id.eq(positive.query_id)
            ]
            if preferred.empty:
                preferred = pool.loc[
                    pool.dataset_id.eq(positive.dataset_id)
                    & pool.cell_context.eq(positive.cell_context)
                ]
            if preferred.empty:
                preferred = pool
            if preferred.empty:
                continue
            take = min(ratio, len(preferred))
            sampled_index = rng.choice(preferred.index.to_numpy(), size=take, replace=False)
            sampled = preferred.loc[sampled_index]
            used_nonhits.update(sampled.pair_id.astype(str).tolist())
            matched_positive_ids.append(str(positive.pair_id))
            matched_nonhit_ids.extend(sampled.pair_id.astype(str).tolist())
        ids = set(matched_positive_ids) | set(matched_nonhit_ids)
        subset = bin_frame.loc[bin_frame.pair_id.astype(str).isin(ids)].copy()
        if not subset.empty:
            subset["match_role"] = np.where(subset.label_status.eq("positive"), "positive", "matched_nonhit")
            subset["match_set"] = bin_name
            selected_rows.append(subset)
        summary_rows.append(
            {
                "distance_bin": str(bin_name),
                "positive_count": int(len(positives)),
                "available_nonhit_count": int(len(nonhits)),
                "matched_nonhit_count": int(len(matched_nonhit_ids)),
                "unmatched_positive_count": int(len(positives) - len(set(matched_positive_ids))),
                "dataset_count": int(bin_frame.dataset_id.nunique()),
                "query_count": int(bin_frame.query_id.nunique()),
                "cell_context_count": int(bin_frame.cell_context.nunique()),
                "matching_ratio": ratio,
                "matching_status": "MATCHED" if matched_positive_ids and matched_nonhit_ids else "NOT_EVALUABLE",
            }
        )
    matched = pd.concat(selected_rows, ignore_index=True) if selected_rows else pd.DataFrame()
    summary = pd.DataFrame(summary_rows)
    if summary.empty:
        summary = pd.DataFrame(
            [
                {
                    "distance_bin": "all",
                    "positive_count": 0,
                    "available_nonhit_count": 0,
                    "matched_nonhit_count": 0,
                    "unmatched_positive_count": 0,
                    "dataset_count": 0,
                    "query_count": 0,
                    "cell_context_count": 0,
                    "matching_ratio": ratio,
                    "matching_status": "NOT_EVALUABLE",
                }
            ]
        )
    return matched, summary


def _stratum_status(name: str, subset: pd.DataFrame, *, missing_input: bool = False, placeholder_only: bool = False) -> tuple[str, bool, str, bool]:
    if missing_input:
        return "MISSING_REQUIRED_INPUT", False, "required_input_missing", False
    if placeholder_only:
        return "PLACEHOLDER_ONLY", False, "placeholder_not_claim_eligible", False
    if subset.empty:
        return "EMPTY_NOT_EVALUABLE", False, "no_supervised_pairs_in_stratum", False
    positive_count = int(subset.label_status.eq("positive").sum())
    nonhit_count = int(subset.label_status.eq("assayed_nonhit").sum())
    query_count = int(subset.query_id.nunique())
    if positive_count < 20 or nonhit_count < 50 or query_count < 20:
        return "UNDERPOWERED", False, "positive_nonhit_or_query_count_below_stratum_threshold", False
    return "EVALUABLE", True, "", name not in CORE_V4_REGIMES or True


def build_stratum_registry(
    config: V4Config,
    label_registry: pd.DataFrame,
    universe: pd.DataFrame,
    evidence: pd.DataFrame,
    distance_matched_pairs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    frame = label_registry.merge(
        universe.loc[:, ["pair_id", "abc_available"]],
        on="pair_id",
        how="left",
    ).merge(
        evidence.loc[:, ["pair_id", "contact_available", "variant_effect_available"]],
        on="pair_id",
        how="left",
    )
    frame["direct_supported"] = (
        frame.contact_available.fillna(False).astype(bool)
        | frame.variant_effect_available.fillna(False).astype(bool)
    )
    frame["multi_gene_query"] = frame.candidate_gene_count.gt(1)
    frame["low_baseline_confidence"] = False
    frame["non_nearest_gene_positive"] = frame.label_status.eq("positive") & ~frame.is_nearest_gene
    frame["ABC_overlap"] = frame.abc_available.fillna(False).astype(bool)
    frame["variant_effect_supported"] = frame.variant_effect_available.fillna(False).astype(bool)
    frame["contact_and_variant_effect_supported"] = (
        frame.contact_available.fillna(False).astype(bool)
        & frame.variant_effect_available.fillna(False).astype(bool)
    )
    frame["context_matched"] = frame.contact_available.fillna(False).astype(bool)
    matched_pair_ids = (
        set(distance_matched_pairs.pair_id.astype(str))
        if distance_matched_pairs is not None and not distance_matched_pairs.empty and "pair_id" in distance_matched_pairs.columns
        else set()
    )
    frame["distance_matched_distal"] = frame.pair_id.astype(str).isin(matched_pair_ids)
    frame["context_matched"] = (
        pd.to_numeric(frame.get("context_matched_expression", 0.0), errors="coerce").fillna(0.0).gt(0.0)
        if "context_matched_expression" in frame.columns
        else False
    )
    strata = {
        "all_supervised": frame.label_status.isin(SUPERVISED_LABEL_STATUSES),
        "direct_supported": frame.direct_supported,
        "distal": frame.is_distal,
        "distance_matched_distal": frame.distance_matched_distal,
        "multi_gene_queries": frame.multi_gene_query,
        "low_baseline_confidence": frame.low_baseline_confidence,
        "non_nearest_gene_positive": frame.non_nearest_gene_positive,
        "LD_stable_signals": pd.Series(False, index=frame.index),
        "ABC_overlap": frame.ABC_overlap,
        "variant_effect_supported": frame.variant_effect_supported,
        "contact_and_variant_effect_supported": frame.contact_and_variant_effect_supported,
        "context_matched": frame.context_matched,
    }
    rows = []
    for name, mask in strata.items():
        subset = frame.loc[mask & frame.label_status.isin(SUPERVISED_LABEL_STATUSES)]
        counts = subset.groupby("query_id", sort=False).gene_id.nunique() if not subset.empty else pd.Series(dtype=float)
        missing_input = name == "LD_stable_signals"
        placeholder_only = name == "low_baseline_confidence"
        if name == "context_matched" and subset.empty:
            missing_input = True
        status, evaluable, empty_reason, claim_eligible = _stratum_status(
            name,
            subset,
            missing_input=missing_input,
            placeholder_only=placeholder_only,
        )
        rows.append(
            {
                "stratum": name,
                "stratum_status": status,
                "evaluable": evaluable,
                "empty_reason": empty_reason,
                "claim_eligible": claim_eligible,
                "query_count": int(subset.query_id.nunique()),
                "pair_count": int(len(subset)),
                "positive_count": int(subset.label_status.eq("positive").sum()),
                "assayed_nonhit_count": int(subset.label_status.eq("assayed_nonhit").sum()),
                "positive_rate": float(subset.label_status.eq("positive").mean()) if len(subset) else math.nan,
                "median_candidates_per_query": float(counts.median()) if not counts.empty else 0.0,
                "median_direct_supported_candidates_per_query": float(
                    subset.loc[subset.direct_supported].groupby("query_id").gene_id.nunique().median()
                )
                if bool(subset.direct_supported.any())
                else 0.0,
                "abc_available_fraction": float(subset.abc_available.fillna(False).mean())
                if len(subset)
                else 0.0,
                "variant_effect_available_fraction": float(
                    subset.variant_effect_available.fillna(False).mean()
                )
                if len(subset)
                else 0.0,
                "contact_available_fraction": float(subset.contact_available.fillna(False).mean())
                if len(subset)
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


def compute_identifiability_gates(
    config: V4Config,
    label_registry: pd.DataFrame,
    universe: pd.DataFrame,
    evidence: pd.DataFrame,
    feature_audit: pd.DataFrame,
    stratum_registry: pd.DataFrame,
) -> dict[str, object]:
    supervised = label_registry.loc[label_registry.label_status.isin(SUPERVISED_LABEL_STATUSES)]
    positive_count = int(supervised.label_status.eq("positive").sum())
    nonhit_count = int(supervised.label_status.eq("assayed_nonhit").sum())
    query_count = int(supervised.query_id.nunique())
    denominator_failures = []
    if positive_count < config.min_primary_positive_count:
        denominator_failures.append("positive_count_below_threshold")
    if nonhit_count < config.min_primary_nonhit_count:
        denominator_failures.append("assayed_nonhit_count_below_threshold")
    if query_count < config.min_primary_query_count:
        denominator_failures.append("query_count_below_threshold")
    if config.require_assayed_nonhits and nonhit_count == 0:
        denominator_failures.append("no_explicit_assayed_nonhits")
    if config.allow_missing_as_negative:
        denominator_failures.append("config_allows_missing_as_negative")

    direct = label_registry.loc[:, ["pair_id", "query_id", "label_status"]].merge(
        evidence.loc[:, ["pair_id", "contact_available", "variant_effect_available"]],
        on="pair_id",
        how="left",
    )
    direct["direct_supported"] = (
        direct.contact_available.fillna(False).astype(bool)
        | direct.variant_effect_available.fillna(False).astype(bool)
    )
    direct_sup = direct.loc[direct.direct_supported & direct.label_status.isin(SUPERVISED_LABEL_STATUSES)]
    direct_query_fraction = (
        float(direct.groupby("query_id", sort=False).direct_supported.any().mean())
        if not direct.empty
        else 0.0
    )
    direct_pos = int(direct_sup.label_status.eq("positive").sum())
    direct_nonhit = int(direct_sup.label_status.eq("assayed_nonhit").sum())
    direct_counts = direct_sup.groupby("query_id", sort=False).size()
    direct_failures = []
    if direct_query_fraction < config.min_direct_supported_query_fraction:
        direct_failures.append("direct_supported_query_fraction_below_threshold")
    if direct_pos < config.min_direct_supported_positives:
        direct_failures.append("direct_supported_positives_below_threshold")
    if direct_nonhit < config.min_direct_supported_nonhits:
        direct_failures.append("direct_supported_nonhits_below_threshold")
    if (
        float(direct_counts.median()) if not direct_counts.empty else 0.0
    ) < config.min_median_direct_supported_candidates_per_query:
        direct_failures.append("median_direct_supported_candidates_below_threshold")

    abc_fraction = float(universe.abc_available.mean()) if not universe.empty else 0.0
    abc_failures = []
    if config.require_abc_overlap_for_primary and abc_fraction < config.min_abc_available_fraction:
        abc_failures.append("abc_available_fraction_below_threshold")

    legacy_pass = (
        feature_audit.loc[
            feature_audit.feature_role.isin(LEGACY_FEATURE_ROLES)
            & feature_audit.audit_status.isin(["PASS_LEGACY_REGULATORY_ONLY", "PASS_LEGACY_ACTIVITY_ONLY"]),
            "feature_name",
        ].tolist()
        if not feature_audit.empty and {"feature_role", "audit_status"}.issubset(feature_audit.columns)
        else []
    )
    contact_pass = (
        feature_audit.loc[
            feature_audit.feature_role.eq("contact_support_or_gate")
            & feature_audit.audit_status.eq("PASS_CONTACT_GATE_ONLY"),
            "feature_name",
        ].tolist()
        if not feature_audit.empty and {"feature_role", "audit_status"}.issubset(feature_audit.columns)
        else []
    )
    variant_effect_pass = (
        feature_audit.loc[
            feature_audit.feature_role.eq("new_variant_effect_evidence")
            & feature_audit.audit_status.eq("PASS_NEW_RESIDUAL_PRIMARY"),
            "feature_name",
        ].tolist()
        if not feature_audit.empty and {"feature_role", "audit_status"}.issubset(feature_audit.columns)
        else []
    )
    primary_residual_features = (
        feature_audit.loc[
            feature_audit.feature_role.isin(NEW_RESIDUAL_PRIMARY_ROLES)
            & feature_audit.allowed_in_primary_model_b.fillna(False).astype(bool),
            "feature_name",
        ].tolist()
        if not feature_audit.empty
        else []
    )
    orthogonality_failures = []
    if not primary_residual_features:
        orthogonality_failures.append("no_new_primary_residual_feature_passed_audit")
    if primary_residual_features:
        orthogonality_summary = "PASS_NEW_RESIDUAL_PRIMARY"
    elif legacy_pass:
        orthogonality_summary = "PARTIAL_PASS_LEGACY_FEATURES_ONLY"
    elif contact_pass:
        orthogonality_summary = "PARTIAL_PASS_CONTACT_GATE_ONLY"
    else:
        orthogonality_summary = "FAIL_NO_NEW_RESIDUAL_EVIDENCE"

    primary = stratum_registry.loc[stratum_registry.stratum.eq("direct_supported")]
    power_failures = []
    if primary.empty or int(primary.positive_count.iloc[0]) < config.min_primary_positive_count:
        power_failures.append("primary_stratum_positive_count_below_threshold")
    if primary.empty or int(primary.query_count.iloc[0]) < config.min_primary_query_count:
        power_failures.append("primary_stratum_query_count_below_threshold")
    if primary.empty or (1.0 / math.sqrt(max(float(primary.positive_count.iloc[0]), 1.0))) > config.max_delta_auprc_ci_width:
        power_failures.append("delta_auprc_ci_width_proxy_above_threshold")

    distance_row = stratum_registry.loc[stratum_registry.stratum.eq("distance_matched_distal")]
    distance_status = (
        str(distance_row.stratum_status.iloc[0])
        if not distance_row.empty and "stratum_status" in distance_row.columns
        else "NOT_EVALUABLE"
    )
    core_rows = stratum_registry.loc[stratum_registry.stratum.isin(CORE_V4_REGIMES)]
    core_evaluable = bool(not core_rows.empty and core_rows.evaluable.fillna(False).astype(bool).all())
    gates = {
        "schema_version": "4.0.0",
        "denominator_gate": {
            "passed": not denominator_failures,
            "positive_count": positive_count,
            "assayed_nonhit_count": nonhit_count,
            "query_count": query_count,
            "failure_reasons": denominator_failures,
        },
        "direct_evidence_gate": {
            "passed": not direct_failures,
            "direct_supported_query_fraction": direct_query_fraction,
            "direct_supported_positives": direct_pos,
            "direct_supported_nonhits": direct_nonhit,
            "median_direct_supported_candidates_per_query": float(direct_counts.median())
            if not direct_counts.empty
            else 0.0,
            "failure_reasons": direct_failures,
        },
        "abc_overlap_gate": {
            "passed": not abc_failures,
            "abc_available_fraction": abc_fraction,
            "failure_reasons": abc_failures,
        },
        "abc_residualized_scaffold_available": True,
        "abc_residualized_evaluation_executed": not abc_failures,
        "abc_available_fraction": abc_fraction,
        "abc_residualized_language_allowed": not abc_failures,
        "legacy_annotation_orthogonality_gate": {
            "passed": bool(legacy_pass),
            "passing_legacy_features": legacy_pass,
            "failure_reasons": [] if legacy_pass else ["no_legacy_regulatory_or_activity_feature_passed_audit"],
        },
        "variant_effect_evidence_gate": {
            "passed": bool(variant_effect_pass),
            "passing_variant_effect_features": variant_effect_pass,
            "failure_reasons": [] if variant_effect_pass else ["no_new_variant_effect_feature_passed_audit"],
        },
        "new_residual_evidence_gate": {
            "passed": bool(primary_residual_features),
            "primary_residual_features": primary_residual_features,
            "failure_reasons": [] if primary_residual_features else ["no_new_residual_evidence_feature_passed_audit"],
        },
        "artifact_only_gate": {
            "passed": True,
            "failure_reasons": [],
            "interpretation": "artifact_only_features_are_excluded_from_primary_residual_model",
        },
        "primary_residual_eligibility_gate": {
            "passed": bool(primary_residual_features),
            "primary_residual_features": primary_residual_features,
            "failure_reasons": [] if primary_residual_features else ["new_residual_evidence_gate_failed"],
        },
        "orthogonality_gate": {
            "passed": bool(primary_residual_features),
            "orthogonality_summary": orthogonality_summary,
            "primary_residual_features": primary_residual_features,
            "legacy_passing_features": legacy_pass,
            "contact_gate_only_features": contact_pass,
            "failure_reasons": orthogonality_failures,
        },
        "power_gate": {
            "passed": not power_failures,
            "failure_reasons": power_failures,
        },
        "distance_matched_distal_status": distance_status,
        "core_v4_regimes_evaluable": core_evaluable,
    }
    required_gate_names = (
        "denominator_gate",
        "direct_evidence_gate",
        "abc_overlap_gate",
        "primary_residual_eligibility_gate",
        "power_gate",
    )
    gates["all_identifiability_gates_passed"] = all(bool(gates[name]["passed"]) for name in required_gate_names)
    return gates
