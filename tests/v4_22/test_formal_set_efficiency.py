from __future__ import annotations

import pandas as pd

from rpfm.domain.v4_22.formal_set_efficiency import (
    RESIDUAL_METHOD,
    V422FormalSetEfficiencyConfig,
    add_permuted_residual_controls,
    bootstrap_selective_reliability,
    bootstrap_set_efficiency,
    build_decision,
    build_query_conformal_set_frontier,
    build_selective_frontier,
    match_selective_frontier,
    match_set_frontier,
    select_selective_candidates,
    select_set_efficiency_candidates,
)


def _scores(query_count: int = 20) -> pd.DataFrame:
    rows = []
    for split in ["development", "evaluation"]:
        for q in range(query_count):
            for rank in range(4):
                positive = rank == 0
                query_id = f"{split}_q{q}"
                evaluation = split == "evaluation"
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
                        "is_development_train": not evaluation,
                        "is_clean_external_eval": evaluation,
                        "is_strict_heldout_eval": evaluation,
                        "primary_direct_supported": True,
                        "contact_available": True,
                        "primary_re2g_available": positive,
                        "abc_missing_contact_covered": True,
                        "abc_available": False,
                        "M2_s0_score": 4.0 if evaluation and rank == 1 else 3.0 - rank,
                        "M3_residual_score": 4.0 if positive else 2.0 - rank,
                        "M2_calibrated_probability": 0.90
                        if positive
                        else 0.95
                        if evaluation and rank == 1
                        else 0.10,
                        "M3_calibrated_probability": 0.90 if positive else 0.10,
                    }
                )
    return pd.DataFrame(rows)


def _config() -> V422FormalSetEfficiencyConfig:
    return V422FormalSetEfficiencyConfig(
        bootstrap_replicates=50,
        coverage_grid_min=0.80,
        coverage_grid_max=0.90,
        coverage_grid_step=0.10,
        min_query_count=5,
        random_seed=7,
    )


def test_query_conformal_set_frontier_supports_smaller_residual_sets() -> None:
    config = _config()
    scores = add_permuted_residual_controls(_scores(), config)
    frontier = build_query_conformal_set_frontier(scores, config)
    matched = match_set_frontier(frontier, config)
    candidates = select_set_efficiency_candidates(matched, config)
    residual = candidates.loc[
        candidates["comparison_method"].eq(RESIDUAL_METHOD)
        & candidates["stratum"].eq("clean_external_eval")
    ].iloc[0]
    assert residual["relative_set_size_reduction"] > 0
    assert bool(residual["observed_set_efficiency_pass"])


def test_set_efficiency_bootstrap_requires_ci_support() -> None:
    config = _config()
    scores = add_permuted_residual_controls(_scores(), config)
    candidates = select_set_efficiency_candidates(
        match_set_frontier(build_query_conformal_set_frontier(scores, config), config),
        config,
    )
    boot = bootstrap_set_efficiency(scores, candidates, config)
    residual = boot.loc[
        boot["comparison_method"].eq(RESIDUAL_METHOD)
        & boot["stratum"].eq("clean_external_eval")
    ].iloc[0]
    assert residual["relative_set_size_reduction_ci_low"] > 0
    assert bool(residual["bootstrap_set_efficiency_pass"])


def test_selective_reliability_bootstrap_detects_retained_assignment_gain() -> None:
    config = _config()
    scores = add_permuted_residual_controls(_scores(), config)
    candidates = select_selective_candidates(
        match_selective_frontier(build_selective_frontier(scores, config)),
        config,
    )
    boot = bootstrap_selective_reliability(scores, candidates, config)
    residual = boot.loc[
        boot["comparison_method"].eq(RESIDUAL_METHOD)
        & boot["stratum"].eq("clean_external_eval")
    ].iloc[0]
    assert residual["delta_top1_accuracy_ci_low"] > 0
    assert bool(residual["bootstrap_selective_pass"])


def test_decision_go_requires_same_stratum_ci_support_without_controls() -> None:
    config = _config()
    set_boot = pd.DataFrame(
        {
            "comparison_method": [RESIDUAL_METHOD],
            "stratum": ["strict_heldout_eval"],
            "bootstrap_set_efficiency_pass": [True],
        }
    )
    selective_boot = pd.DataFrame(
        {
            "comparison_method": [RESIDUAL_METHOD],
            "stratum": ["strict_heldout_eval"],
            "bootstrap_selective_pass": [True],
        }
    )
    decision = build_decision(set_boot, selective_boot, config)
    assert decision["overall_decision"] == "V4_22_GO_SET_EFFICIENCY_CLAIM_CANDIDATE"
    assert decision["method_claim_candidate"] is True
    assert decision["performance_claim_allowed"] is False
