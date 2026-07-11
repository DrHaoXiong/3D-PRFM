"""Contract tests for the frozen V4.23 Track B termination rule.

These tests deliberately specify the claim-safety behavior required by section
5 of the V4.23 pre-registration.  They are kept separate from the numerical
conformal tests because they audit cross-run provenance and decision semantics,
not model performance.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from rpfm.domain.v4_23.conformal_risk_control import (
    PRIMARY_STRATA,
    V423ConformalRiskControlConfig,
    _write_track_b_ledger_entry,
    build_decision,
    read_track_b_ledger,
)


VALID_GUARANTEE = {
    "coverage_guarantee_validated": True,
    "selective_risk_guarantee_validated": True,
    "guarantee_validated": True,
}


def test_exploratory_stratum_cannot_trigger_efficiency_claim_candidate() -> None:
    """Section 3 permits a GO only in a frozen primary stratum."""

    exploratory_pass = pd.DataFrame(
        {
            "stratum": ["contact_only_distal_ge_50kb"],
            "matched_guarantee_efficiency_pass": [True],
        }
    )
    decision = build_decision(
        VALID_GUARANTEE,
        exploratory_pass,
        pd.DataFrame(),
        V423ConformalRiskControlConfig(),
    )
    assert decision["overall_decision"] == (
        "V4_23_VALIDITY_CONFIRMED_NO_EFFICIENCY_INCREMENT_TRACK_B_CONTINUES"
    )
    assert decision["set_efficiency_pass_strata"] == []


def test_manual_exhaustion_flag_without_audited_source_ledger_cannot_terminate() -> None:
    """A CLI boolean is not evidence that all three Track B sources ran."""

    config = V423ConformalRiskControlConfig(
        track_b_source_id="",
        track_b_sources_exhausted=True,
    )
    decision = build_decision(VALID_GUARANTEE, pd.DataFrame(), pd.DataFrame(), config)
    assert decision["overall_decision"] != (
        "V4_23_TRACK_B_TERMINATED_CONVERT_TO_TRACK_A_FRAMEWORK_PAPER"
    )
    assert decision["track_b_sources_exhausted"] is False


def test_track_b_claim_candidate_requires_registered_source_identity() -> None:
    """The frozen K562 table or an arbitrary source cannot count as Track B."""

    primary_pass = pd.DataFrame(
        {
            "stratum": [PRIMARY_STRATA[0]],
            "matched_guarantee_efficiency_pass": [True],
        }
    )
    decision = build_decision(
        VALID_GUARANTEE,
        primary_pass,
        pd.DataFrame(),
        V423ConformalRiskControlConfig(track_b_source_id=""),
    )
    assert decision["overall_decision"] != "V4_23_TRACK_B_EFFICIENCY_CLAIM_CANDIDATE"


def test_ledger_entry_contains_machine_verifiable_termination_checklist(tmp_path) -> None:
    """One overwriteable row cannot prove cross-source exhaustion."""

    config = V423ConformalRiskControlConfig(
        output_dir=tmp_path,
        ledger_dir=tmp_path / "ledger",
        track_b_source_id="sting_beesting_gse171452",
    )
    decision = {
        "overall_decision": "V4_23_VALIDITY_CONFIRMED_NO_EFFICIENCY_INCREMENT_TRACK_B_CONTINUES",
        "guarantee_validated": True,
        "matched_guarantee_efficiency_pass_any_primary_stratum": False,
        "set_efficiency_pass_strata": [],
        "selective_efficiency_pass_strata": [],
    }
    _write_track_b_ledger_entry(tmp_path, decision, config)
    payload = json.loads((tmp_path / "v4_23_track_b_ledger_entry.json").read_text(encoding="utf-8"))

    assert payload["registered_source_checklist"] == {
        "sting_beesting_gse171452": "COMPLETED",
        "independent_multicontext_element_screen": "PENDING",
        "eqtl_catalogue_blood_immune_bridge": "PENDING",
    }
    assert payload["exhaustion_derived_from_checklist"] is False


def test_frozen_primary_strata_cannot_be_changed_in_same_preregistered_sprint() -> None:
    """Changing the claim family requires a new dated pre-registration."""

    with pytest.raises(ValueError, match="primary_strata.*frozen"):
        V423ConformalRiskControlConfig(primary_strata=("post_hoc_promising_stratum",))


def test_cross_run_ledger_derives_exhaustion_only_from_unique_registered_sources(tmp_path) -> None:
    for source in (
        "sting_beesting_gse171452",
        "independent_multicontext_element_screen",
        "eqtl_catalogue_blood_immune_bridge",
    ):
        (tmp_path / f"{source}__abc.json").write_text(
            json.dumps({"track_b_source_id": source, "input_fingerprint": f"hash-{source}"}),
            encoding="utf-8",
        )
    _, summary = read_track_b_ledger(tmp_path)
    assert summary["exhaustion_derived_from_checklist"] is True
    assert summary["ledger_complete_and_unique"] is True

    (tmp_path / "sting_beesting_gse171452__duplicate.json").write_text(
        json.dumps(
            {
                "track_b_source_id": "sting_beesting_gse171452",
                "input_fingerprint": "different-input",
            }
        ),
        encoding="utf-8",
    )
    _, duplicate = read_track_b_ledger(tmp_path)
    assert duplicate["exhaustion_derived_from_checklist"] is False
    assert duplicate["duplicate_source_runs"] == ["sting_beesting_gse171452"]
