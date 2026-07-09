from __future__ import annotations

import pandas as pd

from rpfm.domain.v4.candidate_universe import build_candidate_universe
from rpfm.domain.v4.config import V4Config
from rpfm.domain.v4.decision import decide_v4
from rpfm.domain.v4.evaluation import evaluate_methods
from rpfm.domain.v4.evidence_sources import build_evidence_feature_matrix, build_evidence_ingestion_status
from rpfm.domain.v4.gating import (
    build_distance_matched_distal_pairs,
    build_stratum_registry,
    compute_identifiability_gates,
)
from rpfm.domain.v4.label_registry import build_label_registry
from rpfm.domain.v4.null_controls import build_null_control_metrics
from rpfm.domain.v4.residual_model import build_model_scores
from tests.v4.conftest import synthetic_candidates


def _permissive_config() -> V4Config:
    return V4Config(
        min_primary_positive_count=1,
        min_primary_nonhit_count=1,
        min_primary_query_count=1,
        min_direct_supported_query_fraction=0.0,
        min_direct_supported_positives=1,
        min_direct_supported_nonhits=1,
        min_abc_available_fraction=0.0,
        n_bootstrap=3,
    )


def _basic_inputs(config: V4Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidates = synthetic_candidates()
    registry = build_label_registry(config, candidates)
    universe = build_candidate_universe(config, registry, candidates)
    evidence = build_evidence_feature_matrix(config, universe)
    matched, _ = build_distance_matched_distal_pairs(config, registry, universe)
    strata = build_stratum_registry(config, registry, universe, evidence, matched)
    return registry, universe, evidence, strata


def test_legacy_features_do_not_satisfy_new_residual_gate() -> None:
    config = _permissive_config()
    registry, universe, evidence, strata = _basic_inputs(config)
    feature_audit = pd.DataFrame(
        [
            {
                "feature_name": "ccre_gene_link",
                "feature_role": "legacy_regulatory_annotation",
                "audit_status": "PASS_LEGACY_REGULATORY_ONLY",
                "allowed_in_primary_model_b": False,
            }
        ]
    )
    gates = compute_identifiability_gates(config, registry, universe, evidence, feature_audit, strata)
    assert gates["legacy_annotation_orthogonality_gate"]["passed"] is True
    assert gates["new_residual_evidence_gate"]["passed"] is False
    assert gates["primary_residual_eligibility_gate"]["passed"] is False
    assert gates["orthogonality_gate"]["orthogonality_summary"] == "PARTIAL_PASS_LEGACY_FEATURES_ONLY"


def test_variant_effect_gate_fails_when_all_variant_features_zero() -> None:
    config = _permissive_config()
    registry, universe, evidence, strata = _basic_inputs(config)
    feature_audit = pd.DataFrame(
        [
            {
                "feature_name": "motif_disruption_score",
                "feature_role": "new_variant_effect_evidence",
                "audit_status": "FAIL_LOW_COVERAGE",
                "allowed_in_primary_model_b": False,
            }
        ]
    )
    gates = compute_identifiability_gates(config, registry, universe, evidence, feature_audit, strata)
    assert gates["variant_effect_evidence_gate"]["passed"] is False
    assert gates["new_residual_evidence_gate"]["passed"] is False


def test_abc_residualized_evaluation_false_when_abc_overlap_zero() -> None:
    candidates = synthetic_candidates()
    candidates["abc_missing"] = 1
    candidates["abc_score"] = 0.0
    config = V4Config(min_primary_positive_count=1, min_primary_nonhit_count=1, min_primary_query_count=1)
    registry = build_label_registry(config, candidates)
    universe = build_candidate_universe(config, registry, candidates)
    evidence = build_evidence_feature_matrix(config, universe)
    matched, _ = build_distance_matched_distal_pairs(config, registry, universe)
    strata = build_stratum_registry(config, registry, universe, evidence, matched)
    gates = compute_identifiability_gates(config, registry, universe, evidence, pd.DataFrame(), strata)
    assert gates["abc_overlap_gate"]["passed"] is False
    assert gates["abc_residualized_evaluation_executed"] is False
    assert gates["abc_residualized_language_allowed"] is False


def test_distance_matched_distal_not_equal_to_distal_without_matching() -> None:
    candidates = synthetic_candidates().loc[lambda x: x["label"].eq(1)].copy()
    config = _permissive_config()
    registry = build_label_registry(config, candidates)
    universe = build_candidate_universe(config, registry, candidates)
    matched, summary = build_distance_matched_distal_pairs(config, registry, universe)
    distal_ids = set(registry.loc[registry.is_distal, "pair_id"])
    matched_ids = set(matched.pair_id) if not matched.empty else set()
    assert matched_ids != distal_ids
    assert matched.empty
    assert set(summary.matching_status) == {"NOT_EVALUABLE"}


def test_m5_placeholder_when_residual_training_skipped() -> None:
    config = _permissive_config()
    registry, _universe, evidence, _strata = _basic_inputs(config)
    s0_scores = registry.loc[:, ["pair_id"]].copy()
    s0_scores["s0_score"] = 0.0
    scores, artifact = build_model_scores(
        config,
        registry,
        evidence,
        s0_scores,
        {"all_identifiability_gates_passed": False},
    )
    assert scores["residual_training_skipped"].all()
    assert scores["m5_equals_m2_by_construction"].all()
    assert artifact.loc[0, "model"] == "M5_placeholder_equals_M2"


def test_top1_warning_when_median_candidates_leq_one() -> None:
    frame = pd.DataFrame(
        {
            "pair_id": ["q1|g1", "q2|g1"],
            "query_id": ["q1", "q2"],
            "gene_id": ["g1", "g1"],
            "label_status": ["positive", "assayed_nonhit"],
            "label_value": [1, 0],
            "direct_supported": [True, True],
            "M0_distance_score": [0.0, 0.0],
            "M2_s0_score": [0.0, 0.0],
            "M5_score": [0.0, 0.0],
            "M5_status": ["not_run_identifiability_gates_failed", "not_run_identifiability_gates_failed"],
        }
    )
    metrics = evaluate_methods(frame)
    assert metrics.top1_metric_interpretable.eq(False).all()
    assert metrics.top1_warning.str.contains("structurally uninformative").all()


def test_selective_assignment_requires_baseline_comparison_for_go() -> None:
    gates = {
        "denominator_gate": {"passed": True, "failure_reasons": []},
        "direct_evidence_gate": {"passed": True, "failure_reasons": []},
        "abc_overlap_gate": {"passed": True, "failure_reasons": []},
        "primary_residual_eligibility_gate": {"passed": True, "failure_reasons": []},
        "power_gate": {"passed": True, "failure_reasons": []},
        "all_identifiability_gates_passed": True,
    }
    selective = pd.DataFrame(
        {
            "selective_risk": [0.1],
            "selective_assignment_evaluation_status": ["DIAGNOSTIC_ONLY_BASELINE_COMPARISON_INCOMPLETE"],
        }
    )
    decision = decide_v4(gates, pd.DataFrame(), pd.DataFrame(), selective, pd.DataFrame())
    assert decision["selective_assignment_go"] is False


def test_null_controls_distinguish_not_implemented_from_skipped() -> None:
    nulls = build_null_control_metrics({"all_identifiability_gates_passed": False})
    assert {"implemented", "eligible_to_run", "run_status", "skip_reason"}.issubset(nulls.columns)
    assert nulls["implemented"].eq(False).all()
    assert set(nulls["run_status"]) == {"NOT_IMPLEMENTED"}


def test_sting_beesting_status_reported_when_not_loaded() -> None:
    status = build_evidence_ingestion_status(V4Config(benchmark_roots={}, evidence_roots={}))
    sting = status.loc[status.resource_name.eq("STING_seq")].iloc[0]
    assert sting.ingestion_status == "NOT_CONFIGURED"
    assert "records_loaded" in status.columns


def test_decision_schema_contains_scaffold_vs_performance_rescue_status() -> None:
    decision = decide_v4(
        {
            "denominator_gate": {"passed": True, "failure_reasons": []},
            "direct_evidence_gate": {"passed": False, "failure_reasons": ["x"]},
            "abc_overlap_gate": {"passed": False, "failure_reasons": ["abc"]},
            "primary_residual_eligibility_gate": {"passed": False, "failure_reasons": ["new"]},
            "power_gate": {"passed": False, "failure_reasons": ["power"]},
            "legacy_annotation_orthogonality_gate": {"passed": True},
            "variant_effect_evidence_gate": {"passed": False},
            "new_residual_evidence_gate": {"passed": False},
            "distance_matched_distal_status": "NOT_EVALUABLE",
            "all_identifiability_gates_passed": False,
        },
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame({"blocks_performance_claim": [True]}),
    )
    assert decision["v4_scaffold_diagnostic"] == "PASS"
    assert decision["v4_performance_rescue_implementation"] == "NOT_YET"
    assert decision["overall_decision"] == "DIAGNOSTIC_ONLY"
    assert decision["new_residual_evidence_gate"] == "FAIL"
