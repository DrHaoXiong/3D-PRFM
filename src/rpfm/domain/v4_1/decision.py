from __future__ import annotations

from typing import Any

import pandas as pd


def _first(frame: pd.DataFrame, column: str, default: Any = None) -> Any:
    if frame.empty or column not in frame.columns:
        return default
    return frame[column].iloc[0]


def decide_v4_1_data_rescue(
    q_audit: pd.DataFrame,
    r_audit: pd.DataFrame,
    abc_summary: pd.DataFrame,
    distance_summary: pd.DataFrame,
    direct_summary: pd.DataFrame,
    artifact_readiness: pd.DataFrame,
    variant_effect_coverage: pd.DataFrame,
) -> dict[str, Any]:
    q_decision = str(_first(q_audit, "q_identifiability_decision", "DIAGNOSTIC_ONLY"))
    r_decision = str(_first(r_audit, "r_identifiability_decision", "DIAGNOSTIC_ONLY"))
    abc_pass = bool(str(_first(abc_summary, "abc_overlap_gate_status", "FAIL")) == "PASS")
    abc_available_fraction = float(_first(abc_summary, "abc_available_fraction_all", 0.0) or 0.0)
    distance_claim = bool(distance_summary.claim_eligible.fillna(False).astype(bool).any()) if not distance_summary.empty else False
    direct_claim = bool(_first(direct_summary, "claim_eligible", False))
    artifact_ready = (
        bool(artifact_readiness.loc[artifact_readiness.blocking_if_missing].eligible_to_run.all())
        if not artifact_readiness.empty and "blocking_if_missing" in artifact_readiness.columns
        else False
    )
    variant_effect_any = (
        bool(variant_effect_coverage.available_pair_count.fillna(0).astype(int).gt(0).any())
        if not variant_effect_coverage.empty and "available_pair_count" in variant_effect_coverage.columns
        else False
    )
    if (
        q_decision == "PASS"
        and r_decision == "PASS"
        and abc_pass
        and distance_claim
        and direct_claim
        and artifact_ready
        and variant_effect_any
    ):
        decision = "DATA_RESCUE_PASS_READY_FOR_MODELING"
    elif q_decision == "PASS" and r_decision != "PASS":
        decision = "PARTIAL_RESCUE_Q_ONLY"
    elif r_decision == "PASS" and q_decision != "PASS":
        decision = "PARTIAL_RESCUE_R_ONLY"
    elif abc_pass and not variant_effect_any:
        decision = "ABC_OVERLAP_RESCUED_ONLY"
    elif variant_effect_any and not abc_pass:
        decision = "VARIANT_EFFECT_RESCUED_ONLY"
    elif direct_claim and not (abc_pass and variant_effect_any):
        decision = "DIRECT_MULTIGENE_RESCUED_ONLY"
    else:
        decision = "DIAGNOSTIC_ONLY_DATA_NOT_IDENTIFIABLE"
    if (
        abc_available_fraction <= 0.0
        and not variant_effect_any
        and not direct_claim
        and q_decision != "PASS"
        and r_decision != "PASS"
    ):
        decision = "NO_GO_DATA_INSUFFICIENT"
    modeling_allowed = decision == "DATA_RESCUE_PASS_READY_FOR_MODELING"
    return {
        "schema_version": "4.1.0",
        "overall_decision": decision,
        "q_identifiability_decision": q_decision,
        "r_identifiability_decision": r_decision,
        "abc_overlap_gate": "PASS" if abc_pass else "FAIL",
        "distance_matched_distal_claim_eligible": distance_claim,
        "direct_supported_multigene_claim_eligible": direct_claim,
        "variant_effect_evidence_available": variant_effect_any,
        "artifact_control_readiness_sufficient": artifact_ready,
        "residual_model_training_allowed": modeling_allowed,
        "performance_claim_allowed": False,
        "claim_boundary": {
            "allowed_claims": [
                "data-identifiability diagnostic",
                "explicit q_kv and r(g|v) observability audit",
                "ABC/distance/direct-supported benchmark readiness if gates pass",
            ],
            "forbidden_claims": [
                "performance increment from V4.1",
                "causal posterior",
                "variant-effect residual gain when evidence is empty",
                "ABC-residualized evaluation when ABC-overlap gate fails",
                "model training when data-rescue gates fail",
            ],
        },
    }
