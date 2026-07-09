from __future__ import annotations

import pandas as pd

from rpfm.domain.v4_1.abc_overlap_rescue import rescue_abc_overlap
from rpfm.domain.v4_1.artifact_controls import build_artifact_control_readiness
from rpfm.domain.v4_1.config import V41IdentifiabilityDataRescueConfig
from rpfm.domain.v4_1.decision import decide_v4_1_data_rescue
from rpfm.domain.v4_1.denominator_builder import V41BaseTables
from rpfm.domain.v4_1.direct_supported_multigene import build_direct_supported_multigene
from rpfm.domain.v4_1.distance_matching import build_distance_matched_distal
from rpfm.domain.v4_1.q_identifiability import build_q_identifiability
from rpfm.domain.v4_1.r_identifiability import build_r_identifiability
from tests.v4_1.conftest import pair_frame


def test_missing_variant_effect_not_nonhit() -> None:
    frame = pair_frame()
    registry, audit = build_q_identifiability(V41IdentifiabilityDataRescueConfig(), frame, pd.DataFrame())
    assert registry.variant_effect_available.eq(False).all()
    assert not registry.assignability_label_status.eq("assayed_nonassignable").all()
    assert audit.loc[0, "q_identifiability_decision"] == "FAIL_NO_VARIANT_EFFECT"


def test_missing_abc_not_zero(tmp_path) -> None:
    frame = pair_frame()
    labels = frame.loc[:, ["pair_id", "query_id", "element_id", "gene_id", "gene_symbol", "label_status", "cell_context"]]
    tables = V41BaseTables(label_registry=labels, candidate_universe=pd.DataFrame(), evidence=pd.DataFrame())
    summary, registry = rescue_abc_overlap(
        V41IdentifiabilityDataRescueConfig(abc_root=tmp_path),
        tables,
    )
    assert registry.abc_available.eq(False).all()
    assert registry.abc_score.isna().all()
    assert summary.loc[0, "abc_overlap_gate_status"] == "FAIL"


def test_q_requires_assayed_nonassignable() -> None:
    frame = pair_frame()
    frame["variant_effect_available"] = True
    frame["abc_available"] = False
    frame["abc_score"] = 0.0
    ve = pd.DataFrame({"variant_id": frame.variant_id.unique(), "available": True})
    config = V41IdentifiabilityDataRescueConfig(
        min_q_positive_count=1,
        min_q_assayed_nonassignable_count=10,
        min_q_query_count=1,
        min_variant_effect_available_fraction=0.01,
    )
    _registry, audit = build_q_identifiability(config, frame, ve)
    assert audit.loc[0, "q_identifiability_decision"] == "FAIL_NO_ASSAYED_NONASSIGNABLE"


def test_q_fails_without_variant_effect_coverage() -> None:
    _registry, audit = build_q_identifiability(
        V41IdentifiabilityDataRescueConfig(min_q_positive_count=1, min_q_query_count=1),
        pair_frame(),
        pd.DataFrame(),
    )
    assert audit.loc[0, "q_identifiability_decision"] == "FAIL_NO_VARIANT_EFFECT"


def test_r_requires_pair_level_assayed_nonhits() -> None:
    frame = pair_frame().loc[lambda x: x.label_status.eq("positive")].copy()
    registry, audit = build_r_identifiability(
        V41IdentifiabilityDataRescueConfig(min_pair_positive_count=1, min_pair_nonhit_count=1),
        frame,
        pd.DataFrame({"pair_id": frame.pair_id, "abc_available": True, "abc_score": 1.0, "abc_rank": 1}),
        pd.DataFrame(),
    )
    assert not registry.empty
    assert audit.loc[0, "r_identifiability_decision"] == "FAIL_NO_PAIR_DENOMINATOR"


def test_r_fails_without_abc_overlap_for_abc_residualization() -> None:
    frame = pair_frame()
    frame["variant_effect_available"] = True
    frame["abc_available"] = False
    frame["abc_score"] = 0.0
    config = V41IdentifiabilityDataRescueConfig(
        min_pair_positive_count=1,
        min_pair_nonhit_count=1,
        min_pair_query_count=1,
        min_multigene_query_fraction=0.1,
        min_direct_supported_query_fraction=0.0,
        min_direct_supported_nonhits=1,
    )
    _registry, audit = build_r_identifiability(config, frame, pd.DataFrame(), pd.DataFrame())
    assert audit.loc[0, "r_identifiability_decision"] == "FAIL_NO_ABC_OVERLAP"


def test_distance_matched_distal_not_equal_to_distal() -> None:
    frame = pair_frame().loc[lambda x: x.label_status.eq("positive")].copy()
    pairs, summary = build_distance_matched_distal(
        V41IdentifiabilityDataRescueConfig(min_distance_matched_positive_count=1),
        frame,
    )
    assert pairs.empty
    assert set(summary.matching_status) == {"NOT_EVALUABLE"}


def test_direct_supported_multigene_requires_candidate_competition() -> None:
    frame = pair_frame()
    frame = frame.loc[frame.gene_id.eq("g0")].copy()
    registry, summary = build_direct_supported_multigene(V41IdentifiabilityDataRescueConfig(), frame)
    assert registry.top1_metric_interpretable.eq(False).all()
    assert bool(summary.loc[0, "claim_eligible"]) is False


def test_contact_not_primary_causal_evidence() -> None:
    frame = pair_frame()
    assert frame.contact_available.any()
    assert frame.variant_effect_available.eq(False).all()


def test_legacy_features_not_new_variant_effect() -> None:
    frame = pair_frame()
    legacy = frame.ccre_gene_link.gt(0) | frame.enhancer_gene_link.gt(0)
    assert legacy.any()
    assert frame.variant_effect_available.eq(False).all()


def test_artifact_controls_required_for_modeling() -> None:
    frame = pair_frame()
    readiness = build_artifact_control_readiness(frame, pd.DataFrame(), pd.DataFrame())
    blocking = readiness.loc[readiness.blocking_if_missing]
    assert not blocking.eligible_to_run.all()


def test_decision_blocks_modeling_when_identifiability_fails() -> None:
    decision = decide_v4_1_data_rescue(
        pd.DataFrame({"q_identifiability_decision": ["FAIL_NO_VARIANT_EFFECT"]}),
        pd.DataFrame({"r_identifiability_decision": ["FAIL_NO_ABC_OVERLAP"]}),
        pd.DataFrame({"abc_overlap_gate_status": ["FAIL"], "abc_available_fraction_all": [0.01]}),
        pd.DataFrame({"claim_eligible": [True]}),
        pd.DataFrame({"claim_eligible": [False]}),
        pd.DataFrame({"blocking_if_missing": [True], "eligible_to_run": [False]}),
        pd.DataFrame({"available_pair_count": [0]}),
    )
    assert decision["residual_model_training_allowed"] is False
    assert decision["overall_decision"] == "DIAGNOSTIC_ONLY_DATA_NOT_IDENTIFIABLE"
