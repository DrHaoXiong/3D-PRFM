from __future__ import annotations

import pandas as pd

from rpfm.domain.v4_21.matched_coverage_selective_gate import (
    V421MatchedCoverageSelectiveGateConfig,
    build_decision,
    build_selective_risk_frontier,
    build_set_coverage_frontier,
    matched_abstention_reliability,
    matched_coverage_set_efficiency,
    summarize_matched_coverage,
    summarize_selective_risk,
)


def _scores(query_count: int = 12) -> pd.DataFrame:
    rows = []
    for split in ["calibration", "eval"]:
        for q in range(query_count):
            for rank in range(4):
                positive = rank == 0
                eval_split = split == "eval"
                query_id = f"{split}_q{q}"
                baseline_top_nonhit = eval_split and q % 3 == 0
                baseline_nonhit_probability = 0.95 if baseline_top_nonhit and rank == 1 else 0.86
                positive_probability = 0.9 if eval_split else 0.8
                rows.append(
                    {
                        "dataset_id": split,
                        "source_file": "fixture.tsv",
                        "assay_context": "K562",
                        "query_id": query_id,
                        "pair_id": f"{query_id}|g{rank}",
                        "gene_id": f"g{rank}",
                        "gene_symbol": f"G{rank}",
                        "label_status": "positive" if positive else "assayed_nonhit",
                        "label_value": int(positive),
                        "distance_to_tss": 60_000,
                        "distance_bin": "distal_ge_50kb",
                        "is_development_train": split == "calibration",
                        "is_clean_external_eval": split == "eval",
                        "is_strict_heldout_eval": split == "eval",
                        "primary_direct_supported": True,
                        "contact_available": True,
                        "primary_re2g_available": positive,
                        "abc_missing_contact_covered": True,
                        "abc_available": False,
                        "M2_s0_score": 4.0 if (baseline_top_nonhit and rank == 1) else 3.0 - rank,
                        "M3_residual_score": 4.0 if positive else 2.0 - rank,
                        "M2_calibrated_probability": positive_probability
                        if positive
                        else baseline_nonhit_probability
                        if eval_split and rank == 1
                        else 0.1,
                        "M3_calibrated_probability": positive_probability if positive else 0.1,
                    }
                )
    return pd.DataFrame(rows)


def test_matched_coverage_set_efficiency_detects_smaller_residual_sets() -> None:
    config = V421MatchedCoverageSelectiveGateConfig(
        coverage_grid_min=0.8,
        coverage_grid_max=0.9,
        coverage_grid_step=0.1,
        min_query_count=5,
    )
    frontier = build_set_coverage_frontier(_scores(), config)
    matched = matched_coverage_set_efficiency(frontier, config)
    summary = summarize_matched_coverage(matched, config)
    row = summary.loc[summary["stratum"].eq("clean_external_eval")].iloc[0]
    assert row["set_efficiency_pass"]
    assert row["best_relative_set_size_reduction"] > 0


def test_matched_abstention_reliability_detects_more_reliable_residual_assignments() -> None:
    config = V421MatchedCoverageSelectiveGateConfig(
        min_query_count=5,
        retention_fractions=(0.5, 1.0),
        min_top1_delta=0.01,
    )
    frontier = build_selective_risk_frontier(_scores(), config)
    matched = matched_abstention_reliability(frontier)
    summary = summarize_selective_risk(matched, config)
    row = summary.loc[summary["stratum"].eq("clean_external_eval")].iloc[0]
    assert row["selective_reliability_pass"]
    assert row["best_delta_top1_accuracy"] > 0


def test_build_decision_go_requires_set_and_selective_support() -> None:
    config = V421MatchedCoverageSelectiveGateConfig(min_query_count=5)
    set_summary = pd.DataFrame(
        {
            "stratum": ["strict_heldout_eval"],
            "is_primary_stratum": [True],
            "set_efficiency_pass": [True],
        }
    )
    selective_summary = pd.DataFrame(
        {
            "stratum": ["strict_heldout_eval"],
            "is_primary_stratum": [True],
            "selective_reliability_pass": [True],
        }
    )
    decision = build_decision(set_summary, selective_summary, config)
    assert decision["overall_decision"] == "V4_21_GO_FOR_FORMAL_SET_EFFICIENCY_EVALUATION"
    assert decision["method_claim_opportunity"] is True
    assert decision["performance_claim_allowed"] is False


def test_build_decision_no_go_when_both_gates_fail() -> None:
    config = V421MatchedCoverageSelectiveGateConfig(min_query_count=5)
    set_summary = pd.DataFrame(
        {
            "stratum": ["clean_external_eval"],
            "is_primary_stratum": [True],
            "set_efficiency_pass": [False],
        }
    )
    selective_summary = pd.DataFrame(
        {
            "stratum": ["clean_external_eval"],
            "is_primary_stratum": [True],
            "selective_reliability_pass": [False],
        }
    )
    decision = build_decision(set_summary, selective_summary, config)
    assert decision["overall_decision"] == "V4_21_NO_GO_FOR_METHOD_PERFORMANCE_CLAIM"
    assert decision["performance_claim_allowed"] is False
