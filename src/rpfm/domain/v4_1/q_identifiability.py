from __future__ import annotations

import pandas as pd

from .config import V41IdentifiabilityDataRescueConfig


def build_q_identifiability(
    config: V41IdentifiabilityDataRescueConfig,
    pair_frame: pd.DataFrame,
    variant_effect_evidence: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if pair_frame.empty:
        audit = pd.DataFrame(
            [
                {
                    "q_identifiability_decision": "FAIL_UNSUPPORTED_DENOMINATOR",
                    "q_positive_count": 0,
                    "q_assayed_nonassignable_count": 0,
                    "q_query_count": 0,
                    "variant_effect_available_fraction": 0.0,
                    "variant_effect_positive_count": 0,
                    "variant_effect_nonhit_count": 0,
                    "failure_reasons": "empty_pair_frame",
                }
            ]
        )
        return pd.DataFrame(), audit
    variant_available_queries = set()
    if not variant_effect_evidence.empty:
        variant_available_queries = set(variant_effect_evidence.loc[variant_effect_evidence.available, "variant_id"].astype(str))
    rows = []
    for query_id, group in pair_frame.groupby("query_id", sort=False):
        supervised_group = group.loc[group.label_status.isin(["positive", "assayed_nonhit"])]
        positive = bool(supervised_group.label_status.eq("positive").any())
        assayed_any = not supervised_group.empty
        all_assayed = bool(len(supervised_group) == len(group))
        variant_available = bool(group.variant_id.astype(str).isin(variant_available_queries).any())
        if positive and assayed_any:
            label = "assignable_positive"
        elif assayed_any and all_assayed and not positive:
            label = "assayed_nonassignable"
        elif not assayed_any:
            label = "unsupported_missing"
        else:
            label = "ambiguous"
        direct_supported = (
            group.contact_available.fillna(False).astype(bool) | group.variant_effect_available.fillna(False).astype(bool)
            if {"contact_available", "variant_effect_available"}.issubset(group.columns)
            else pd.Series(False, index=group.index)
        )
        rows.append(
            {
                "signal_id": "",
                "query_id": str(query_id),
                "variant_id": ";".join(sorted(set(group.variant_id.astype(str)))),
                "element_id": ";".join(sorted(set(group.element_id.astype(str)))),
                "dataset_id": ";".join(sorted(set(group.dataset_id.astype(str)))),
                "cell_context": ";".join(sorted(set(group.cell_context.astype(str)))),
                "alpha_QC_available": False,
                "retained_alpha_mass": pd.NA,
                "ld_stability_available": False,
                "ld_stability_status": "missing_gwas_signal_layer",
                "candidate_gene_count": int(group.gene_id.nunique()),
                "direct_supported_candidate_count": int(direct_supported.sum()),
                "variant_effect_available": variant_available,
                "variant_effect_positive": False,
                "variant_effect_assayed_nonhit": False,
                "any_target_gene_detected": positive,
                "all_candidate_genes_assayed": all_assayed,
                "assignability_label_status": label,
                "q_training_eligible": label in {"assignable_positive", "assayed_nonassignable"} and variant_available,
                "q_calibration_eligible": label in {"assignable_positive", "assayed_nonassignable"} and variant_available,
                "unsupported_reason": "" if variant_available else "no_variant_effect_evidence_for_query",
            }
        )
    registry = pd.DataFrame(rows)
    pos = int(registry.assignability_label_status.eq("assignable_positive").sum())
    nonassign = int(registry.assignability_label_status.eq("assayed_nonassignable").sum())
    query_count = int(registry.query_id.nunique())
    variant_fraction = float(registry.variant_effect_available.mean()) if len(registry) else 0.0
    failures = []
    if pos < config.min_q_positive_count:
        failures.append("q_positive_count_below_threshold")
    if nonassign < config.min_q_assayed_nonassignable_count:
        failures.append("q_assayed_nonassignable_count_below_threshold")
    if query_count < config.min_q_query_count:
        failures.append("q_query_count_below_threshold")
    if variant_fraction < config.min_variant_effect_available_fraction:
        failures.append("variant_effect_available_fraction_below_threshold")
    if not bool(registry.variant_effect_available.any()):
        decision = "FAIL_NO_VARIANT_EFFECT"
    elif nonassign < config.min_q_assayed_nonassignable_count:
        decision = "FAIL_NO_ASSAYED_NONASSIGNABLE"
    elif pos < config.min_q_positive_count:
        decision = "FAIL_INSUFFICIENT_POSITIVES"
    elif failures:
        decision = "FAIL_UNSUPPORTED_DENOMINATOR"
    else:
        decision = "PASS"
    audit = pd.DataFrame(
        [
            {
                "q_identifiability_decision": decision,
                "q_positive_count": pos,
                "q_assayed_nonassignable_count": nonassign,
                "q_query_count": query_count,
                "variant_effect_available_fraction": variant_fraction,
                "variant_effect_positive_count": 0,
                "variant_effect_nonhit_count": 0,
                "failure_reasons": ";".join(failures),
            }
        ]
    )
    return registry, audit
