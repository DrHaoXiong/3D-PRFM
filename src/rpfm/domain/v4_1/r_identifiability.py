from __future__ import annotations

import pandas as pd

from .config import V41IdentifiabilityDataRescueConfig


def build_r_identifiability(
    config: V41IdentifiabilityDataRescueConfig,
    pair_frame: pd.DataFrame,
    abc_pair_registry: pd.DataFrame,
    variant_effect_evidence: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if pair_frame.empty:
        audit = pd.DataFrame(
            [
                {
                    "r_identifiability_decision": "FAIL_NO_PAIR_DENOMINATOR",
                    "pair_positive_count": 0,
                    "pair_assayed_nonhit_count": 0,
                    "query_count": 0,
                    "multi_gene_query_fraction": 0.0,
                    "median_candidates_per_query": 0.0,
                    "abc_available_fraction": 0.0,
                    "variant_effect_available_fraction": 0.0,
                    "direct_supported_query_fraction": 0.0,
                    "failure_reasons": "empty_pair_frame",
                }
            ]
        )
        return pd.DataFrame(), audit
    registry = pair_frame.copy()
    if not abc_pair_registry.empty:
        abc = abc_pair_registry.loc[:, ["pair_id", "abc_available", "abc_score", "abc_rank"]].copy()
        registry = registry.drop(columns=[c for c in ("abc_available", "abc_score", "abc_rank") if c in registry.columns])
        registry = registry.merge(abc, on="pair_id", how="left")
    for name in ("abc_available", "re2g_available", "contact_available", "variant_effect_available"):
        if name not in registry.columns:
            registry[name] = False
        registry[name] = registry[name].fillna(False).astype(bool)
    registry["direct_evidence_available"] = registry.contact_available | registry.variant_effect_available
    registry["legacy_annotation_available"] = (
        pd.to_numeric(registry.get("ccre_gene_link", 0.0), errors="coerce").fillna(0.0).gt(0.0)
        | pd.to_numeric(registry.get("enhancer_gene_link", 0.0), errors="coerce").fillna(0.0).gt(0.0)
    )
    registry["legacy_activity_available"] = pd.to_numeric(
        registry.get("enhancer_activity_log1p", 0.0), errors="coerce"
    ).fillna(0.0).gt(0.0)
    registry["gene_degree"] = registry.groupby("gene_id", sort=False).pair_id.transform("size")
    if "promoter_degree" not in registry.columns:
        registry["promoter_degree"] = registry.gene_degree
    if "assay_depth" not in registry.columns:
        registry["assay_depth"] = 0.0
    if "coverage_score" not in registry.columns:
        registry["coverage_score"] = 0.0
    source_meta = (
        registry["contact_source_count"]
        if "contact_source_count" in registry.columns
        else pd.Series(0.0, index=registry.index)
    )
    registry["source_meta_features_available"] = pd.to_numeric(
        source_meta, errors="coerce"
    ).fillna(0.0).gt(0.0)
    supervised = registry.loc[registry.label_status.isin(["positive", "assayed_nonhit"])].copy()
    candidate_counts = supervised.groupby("query_id", sort=False).gene_id.nunique()
    multi_gene_fraction = float(candidate_counts.gt(1).mean()) if not candidate_counts.empty else 0.0
    median_candidates = float(candidate_counts.median()) if not candidate_counts.empty else 0.0
    direct_query_fraction = (
        float(supervised.groupby("query_id", sort=False).direct_evidence_available.any().mean())
        if not supervised.empty
        else 0.0
    )
    variant_effect_fraction = (
        float(supervised.variant_effect_available.mean())
        if not supervised.empty
        else 0.0
    )
    abc_fraction = float(supervised.abc_available.mean()) if not supervised.empty else 0.0
    registry["r_training_eligible"] = (
        registry.label_status.isin(["positive", "assayed_nonhit"])
        & registry.abc_available
        & registry.variant_effect_available
    )
    registry["r_eval_eligible"] = registry.label_status.isin(["positive", "assayed_nonhit"])
    failures = []
    positives = int(supervised.label_status.eq("positive").sum())
    nonhits = int(supervised.label_status.eq("assayed_nonhit").sum())
    queries = int(supervised.query_id.nunique())
    if positives < config.min_pair_positive_count or nonhits < config.min_pair_nonhit_count or queries < config.min_pair_query_count:
        failures.append("pair_denominator_below_threshold")
    if multi_gene_fraction < config.min_multigene_query_fraction:
        failures.append("multi_gene_query_fraction_below_threshold")
    if median_candidates < config.min_median_candidates_per_query:
        failures.append("median_candidates_per_query_below_threshold")
    if abc_fraction < config.min_abc_available_fraction:
        failures.append("abc_overlap_gate_failed")
    if variant_effect_fraction <= 0:
        failures.append("variant_effect_evidence_absent")
    if direct_query_fraction < config.min_direct_supported_query_fraction:
        failures.append("direct_supported_query_fraction_below_threshold")
    if int(supervised.loc[supervised.direct_evidence_available].label_status.eq("assayed_nonhit").sum()) < config.min_direct_supported_nonhits:
        failures.append("direct_supported_nonhits_below_threshold")
    if positives < config.min_pair_positive_count or nonhits < config.min_pair_nonhit_count:
        decision = "FAIL_NO_PAIR_DENOMINATOR"
    elif abc_fraction < config.min_abc_available_fraction:
        decision = "FAIL_NO_ABC_OVERLAP"
    elif variant_effect_fraction <= 0:
        decision = "FAIL_NO_VARIANT_EFFECT_EVIDENCE"
    elif direct_query_fraction < config.min_direct_supported_query_fraction:
        decision = "FAIL_DIRECT_SUPPORTED_MULTIGENE"
    elif failures:
        decision = "FAIL_UNDERPOWERED"
    else:
        decision = "PASS"
    audit = pd.DataFrame(
        [
            {
                "r_identifiability_decision": decision,
                "pair_positive_count": positives,
                "pair_assayed_nonhit_count": nonhits,
                "query_count": queries,
                "multi_gene_query_fraction": multi_gene_fraction,
                "median_candidates_per_query": median_candidates,
                "abc_available_fraction": abc_fraction,
                "variant_effect_available_fraction": variant_effect_fraction,
                "direct_supported_query_fraction": direct_query_fraction,
                "direct_supported_nonhit_count": int(
                    supervised.loc[supervised.direct_evidence_available].label_status.eq("assayed_nonhit").sum()
                ),
                "failure_reasons": ";".join(failures),
            }
        ]
    )
    expected_cols = [
        "pair_id",
        "query_id",
        "variant_id",
        "element_id",
        "gene_id",
        "dataset_id",
        "cell_context",
        "label_status",
        "label_value",
        "assayed_status",
        "candidate_gene_count",
        "distance_to_tss",
        "distance_rank",
        "nearest_tss_flag",
        "promoter_proximal_flag",
        "is_distal",
        "abc_available",
        "abc_score",
        "abc_rank",
        "re2g_available",
        "re2g_score",
        "direct_evidence_available",
        "contact_available",
        "variant_effect_available",
        "variant_effect_score",
        "legacy_annotation_available",
        "legacy_activity_available",
        "gene_degree",
        "promoter_degree",
        "assay_depth",
        "coverage_score",
        "source_meta_features_available",
        "r_training_eligible",
        "r_eval_eligible",
    ]
    for col in expected_cols:
        if col not in registry.columns:
            registry[col] = pd.NA
    return registry.loc[:, expected_cols], audit
