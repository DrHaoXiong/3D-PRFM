from __future__ import annotations

import pandas as pd

from rpfm.domain.v4_20.decomposition_gate import (
    V420DecompositionGateConfig,
    build_decision,
    conformal_set_audit,
    fair_denominator_audit,
    query_rank_table,
)


def _scores() -> pd.DataFrame:
    rows = []
    for q in range(30):
        for rank in range(4):
            positive = rank == 1
            rows.append(
                {
                    "pair_id": f"p{q}_{rank}",
                    "dataset_id": "dev" if q < 15 else "heldout",
                    "assay_context": "K562",
                    "query_id": f"q{q}",
                    "gene_id": f"g{q}_{rank}",
                    "gene_symbol": f"G{q}_{rank}",
                    "label_status": "positive" if positive else "assayed_nonhit",
                    "label_value": int(positive),
                    "distance_to_tss": 60_000,
                    "distance_bin": "distal_ge_50kb",
                    "is_development_train": q < 15,
                    "is_clean_external_eval": q >= 15,
                    "is_strict_heldout_eval": q >= 20,
                    "primary_direct_supported": rank in {0, 1},
                    "contact_available": rank in {0, 1},
                    "primary_re2g_available": positive,
                    "abc_missing_contact_covered": rank in {0, 1},
                    "abc_available": False,
                    "primary_re2g_score": 2.0 if positive else 0.0,
                    "nasser_contact_score": 0.0,
                    "encode_contact_score": 0.0,
                    "M2_s0_score": 2.0 - rank,
                    "M3_residual_score": 3.0 if positive else 2.0 - rank,
                    "V419_query_score": 2.0 - rank,
                    "M2_calibrated_probability": 0.9 if positive else 0.1,
                    "M3_calibrated_probability": 0.95 if positive else 0.05,
                }
            )
    scores = pd.DataFrame(rows)
    scores["_direct_score"] = (
        scores["primary_re2g_score"]
        + scores["primary_re2g_available"].astype(float)
        + 0.25 * scores["contact_available"].astype(float)
    )
    return scores


def test_query_rank_table_finds_concentrated_positive_evidence() -> None:
    rank = query_rank_table(_scores(), V420DecompositionGateConfig())
    assert len(rank) == 30
    assert rank["concentrated_direct_evidence"].all()
    assert (rank["rank_delta_v417_minus_m2"] < 0).all()


def test_conformal_set_audit_uses_development_calibration() -> None:
    audit = conformal_set_audit(_scores(), V420DecompositionGateConfig(target_coverages=(0.9,)))
    assert not audit.empty
    row = audit.loc[
        audit["method"].eq("V417_pair_residual")
        & audit["stratum"].eq("clean_external_eval")
    ].iloc[0]
    assert row["empirical_query_coverage"] == 1.0
    assert row["mean_set_size"] == 1.0


def test_fair_denominator_audit_reports_missing_full_unassayed_universe() -> None:
    scores = _scores()
    rank = query_rank_table(scores, V420DecompositionGateConfig())
    audit = fair_denominator_audit(scores, rank)
    full = audit.loc[audit["denominator_view"].eq("full_unassayed_candidate_universe")].iloc[0]
    assert bool(full["available"]) is False


def test_build_decision_prefers_set_valued_feasible_path() -> None:
    concentrated = pd.DataFrame(
        {
            "stratum": ["concentrated_direct_and_baseline_weak"],
            "query_count": [60],
            "positive_query_count": [60],
            "v417_improved_fraction": [0.6],
            "v417_harmed_fraction": [0.1],
        }
    )
    conformal = pd.DataFrame(
        {
            "target_coverage": [0.9, 0.9],
            "stratum": ["clean_external_eval", "clean_external_eval"],
            "method": ["M2_baseline", "V417_pair_residual"],
            "mean_set_size": [3.0, 2.0],
        }
    )
    fair = pd.DataFrame(
        {
            "denominator_view": ["full_unassayed_candidate_universe"],
            "available": [False],
        }
    )
    decision = build_decision(concentrated, conformal, fair)
    assert decision["overall_decision"] == "V4_20_SET_VALUED_ASSIGNMENT_FEASIBLE_QUERY_RANKING_STILL_LIMITED"
    assert decision["performance_claim_allowed"] is False
