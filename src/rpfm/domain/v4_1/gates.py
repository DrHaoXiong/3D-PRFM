from __future__ import annotations

from typing import Any

import pandas as pd


def build_gate_summary(decision: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "gate": "q_identifiability",
                "status": decision.get("q_identifiability_decision", "UNKNOWN"),
                "passed": decision.get("q_identifiability_decision") == "PASS",
            },
            {
                "gate": "r_identifiability",
                "status": decision.get("r_identifiability_decision", "UNKNOWN"),
                "passed": decision.get("r_identifiability_decision") == "PASS",
            },
            {
                "gate": "abc_overlap",
                "status": decision.get("abc_overlap_gate", "UNKNOWN"),
                "passed": decision.get("abc_overlap_gate") == "PASS",
            },
            {
                "gate": "distance_matched_distal",
                "status": "CLAIM_ELIGIBLE"
                if decision.get("distance_matched_distal_claim_eligible")
                else "NOT_CLAIM_ELIGIBLE",
                "passed": bool(decision.get("distance_matched_distal_claim_eligible")),
            },
            {
                "gate": "direct_supported_multigene",
                "status": "CLAIM_ELIGIBLE"
                if decision.get("direct_supported_multigene_claim_eligible")
                else "NOT_CLAIM_ELIGIBLE",
                "passed": bool(decision.get("direct_supported_multigene_claim_eligible")),
            },
            {
                "gate": "artifact_controls",
                "status": "READY" if decision.get("artifact_control_readiness_sufficient") else "NOT_READY",
                "passed": bool(decision.get("artifact_control_readiness_sufficient")),
            },
        ]
    )
