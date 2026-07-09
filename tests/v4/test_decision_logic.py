from __future__ import annotations

import pandas as pd

from rpfm.domain.v4.decision import decide_v4


def test_decision_is_diagnostic_when_gate_fails() -> None:
    decision = decide_v4(
        {
            "denominator_gate": {"passed": False, "failure_reasons": ["x"]},
            "direct_evidence_gate": {"passed": True, "failure_reasons": []},
            "abc_overlap_gate": {"passed": True, "failure_reasons": []},
            "orthogonality_gate": {"passed": True, "failure_reasons": []},
            "power_gate": {"passed": True, "failure_reasons": []},
            "all_identifiability_gates_passed": False,
        },
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame({"blocks_performance_claim": [True]}),
    )
    assert decision["decision"] == "DIAGNOSTIC_ONLY"

