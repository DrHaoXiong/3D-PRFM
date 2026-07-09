from __future__ import annotations

from rpfm.domain.v4.null_controls import build_null_control_metrics


def test_null_controls_block_claim_when_gates_fail() -> None:
    nulls = build_null_control_metrics({"all_identifiability_gates_passed": False})
    assert not nulls.empty
    assert nulls.blocks_performance_claim.all()

