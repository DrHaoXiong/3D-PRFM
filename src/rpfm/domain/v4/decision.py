from __future__ import annotations

import math
from typing import Any

import pandas as pd

from .schemas import V4Decision


def _gate_pass(gates: dict[str, Any], name: str) -> bool:
    gate = gates.get(name, {})
    return bool(gate.get("passed", False)) if isinstance(gate, dict) else False


def decide_v4(
    gates: dict[str, Any],
    performance_metrics: pd.DataFrame,
    bootstrap_metrics: pd.DataFrame,
    selective_metrics: pd.DataFrame,
    null_controls: pd.DataFrame,
) -> dict[str, Any]:
    required_gates = (
        "denominator_gate",
        "direct_evidence_gate",
        "abc_overlap_gate",
        "primary_residual_eligibility_gate",
        "power_gate",
    )
    failures = []
    for gate in required_gates:
        if not _gate_pass(gates, gate):
            details = gates.get(gate, {})
            reasons = details.get("failure_reasons", []) if isinstance(details, dict) else []
            failures.append({"gate": gate, "failure_reasons": list(reasons)})
    null_blocked = (
        not null_controls.empty
        and null_controls.blocks_performance_claim.fillna(True).astype(bool).any()
        and not bool(gates.get("all_identifiability_gates_passed", False))
    )
    m5_placeholder = not bool(gates.get("all_identifiability_gates_passed", False))
    performance_go = False
    if not failures and not bootstrap_metrics.empty and not m5_placeholder:
        primary = bootstrap_metrics.loc[bootstrap_metrics.comparison.eq("M5_minus_M2")]
        if not primary.empty:
            row = primary.iloc[0]
            performance_go = (
                float(row.delta_auprc) > 0
                and float(row.ci95_low) > 0
                and float(row.ci95_width) <= float(gates.get("max_delta_auprc_ci_width", math.inf))
            )
    selective_go = False
    if not selective_metrics.empty:
        risk = pd.to_numeric(selective_metrics.selective_risk, errors="coerce")
        comparison_complete = bool(
            "selective_assignment_evaluation_status" in selective_metrics.columns
            and selective_metrics.selective_assignment_evaluation_status.eq("BASELINE_COMPARISON_COMPLETE").all()
        )
        selective_go = bool(risk.notna().any() and risk.min() < 0.5 and not failures and comparison_complete and not m5_placeholder)
    if performance_go:
        decision = V4Decision.PERFORMANCE_GO
    elif selective_go:
        decision = V4Decision.SELECTIVE_ASSIGNMENT_GO
    elif failures:
        decision = V4Decision.DIAGNOSTIC_ONLY
    elif null_blocked:
        decision = V4Decision.FRAMEWORK_ONLY
    else:
        decision = V4Decision.FRAMEWORK_ONLY
    if decision == V4Decision.DIAGNOSTIC_ONLY and _gate_pass(gates, "denominator_gate"):
        framework_fallback = "READY"
    else:
        framework_fallback = "CONDITIONAL"
    legacy_gate = gates.get("legacy_annotation_orthogonality_gate", {})
    variant_gate = gates.get("variant_effect_evidence_gate", {})
    new_gate = gates.get("new_residual_evidence_gate", {})
    performance_rescue_status = (
        "IMPLEMENTED"
        if _gate_pass(gates, "primary_residual_eligibility_gate")
        and _gate_pass(gates, "abc_overlap_gate")
        else "NOT_YET"
    )
    allowed_claims = [
        "signal-conditioned regulatory assignment probability",
        "gate-first identifiability diagnostic",
        "LD-sensitive abstention-aware framework if performance gates fail",
    ]
    forbidden_claims = [
        "globally performance-superior 3D-aware fine-mapping method",
        "fully calibrated causal posterior",
        "true ABC-residualized performance claim when ABC-overlap is zero",
        "variant-effect residual gain when variant-effect evidence is empty",
        "residual model performance when residual training is skipped",
        "GWAS performance claim without GWAS-level truth set",
    ]
    return {
        "schema_version": "4.0.0",
        "overall_decision": decision.value,
        "decision": decision.value,
        "v4_scaffold_diagnostic": "PASS",
        "v4_performance_rescue_implementation": performance_rescue_status,
        "framework_fallback_decision": framework_fallback,
        "failed_gates": failures,
        "performance_go": performance_go,
        "selective_assignment_go": selective_go,
        "null_controls_block_performance_claim": bool(null_blocked),
        "abc_residualized_evaluation_executed": bool(gates.get("abc_residualized_evaluation_executed", False)),
        "abc_residualized_language_allowed": bool(gates.get("abc_residualized_language_allowed", False)),
        "new_residual_evidence_gate": "PASS" if bool(new_gate.get("passed", False)) else "FAIL",
        "legacy_feature_orthogonality_gate": "PASS" if bool(legacy_gate.get("passed", False)) else "FAIL",
        "variant_effect_evidence_gate": "PASS" if bool(variant_gate.get("passed", False)) else "FAIL",
        "distance_matched_distal_status": gates.get("distance_matched_distal_status", "NOT_EVALUABLE"),
        "residual_training_skipped": m5_placeholder,
        "m5_equals_m2_by_construction": m5_placeholder,
        "core_v4_regimes_evaluable": bool(gates.get("core_v4_regimes_evaluable", False)),
        "claim_boundary": {
            "allowed_claims": allowed_claims,
            "forbidden_claims": forbidden_claims,
        },
        "allowed_claims": allowed_claims,
        "forbidden_claims": forbidden_claims,
    }
