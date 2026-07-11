from __future__ import annotations

import numpy as np
import pandas as pd

from rpfm.domain.v4_23.conformal_risk_control import (
    PRIMARY_METHOD,
    BASELINE_METHOD,
    V423ConformalRiskControlConfig,
    _hoeffding_bentkus_pvalue,
    build_decision,
    build_mondrian_conformal_sets,
    build_selective_risk_control,
    matched_guarantee_selective_efficiency,
    matched_guarantee_set_efficiency,
    select_risk_controlling_lambda,
    summarize_guarantee_validity,
)


def _fixture_scores(query_count: int = 40, seed: int = 0) -> pd.DataFrame:
    """Development (calibration) + evaluation queries drawn from the *same*
    per-method distribution in both splits (required for the conformal
    exchangeability assumption), where the primary query-softmax score
    genuinely separates the true positive from non-hits more reliably (higher
    mean, lower variance, no adversarial "trap" non-hit) than the noisier
    baseline distance/ABC score. This mirrors a real efficiency difference
    without breaking calibration/evaluation exchangeability for either method:
    smaller conformal sets and lower selective abstention for the primary
    method at matched guarantee level.
    """

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for split in ["development", "evaluation"]:
        is_dev = split == "development"
        for q in range(query_count):
            query_id = f"{split}_q{q}"
            baseline_positive = float(rng.normal(2.0, 0.4))
            baseline_nonhits = rng.normal(1.0, 0.4, size=3)
            trap_idx = int(rng.integers(0, 3))
            if rng.random() < 0.35:
                baseline_nonhits[trap_idx] = baseline_positive + float(rng.normal(0.2, 0.2))
            primary_positive = float(rng.normal(3.0, 0.25))
            primary_nonhits = rng.normal(0.5, 0.4, size=3)
            for rank in range(4):
                positive = rank == 0
                if positive:
                    baseline_score = baseline_positive
                    primary_score = primary_positive
                else:
                    baseline_score = float(baseline_nonhits[rank - 1])
                    primary_score = float(primary_nonhits[rank - 1])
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
                        "is_development_train": is_dev,
                        "is_clean_external_eval": not is_dev,
                        "is_strict_heldout_eval": not is_dev,
                        "primary_direct_supported": True,
                        "contact_available": True,
                        "primary_re2g_available": positive,
                        "abc_missing_contact_covered": True,
                        "abc_available": False,
                        "M2_s0_score": baseline_score,
                        "V419_query_score": primary_score,
                    }
                )
    return pd.DataFrame(rows)


def _null_signal_scores(query_count: int = 40, seed: int = 1) -> pd.DataFrame:
    """Same fixture family, but the primary method's score column is an exact
    copy of the baseline column: there is no real efficiency difference to
    detect. Used to check that the matched-guarantee-efficiency gate does not
    fabricate a pass when no signal exists.
    """

    frame = _fixture_scores(query_count=query_count, seed=seed)
    frame["V419_query_score"] = frame["M2_s0_score"]
    return frame


def _config(**overrides: object) -> V423ConformalRiskControlConfig:
    # bootstrap_replicates/lambda_grid_size are lowered from production defaults
    # purely for test runtime; matched_coverage_tolerance/risk_control_delta are
    # loosened relative to production defaults because the fixtures below use a
    # deliberately small (though still >> min_*_query_count) calibration/eval
    # size, and finite-sample split-conformal/LTT coverage realizations have
    # genuine sampling variance at that size -- this is not a bug to work around
    # with a tighter fixture, it is the actual statistical behavior the matched-
    # guarantee-tolerance and Bonferroni budgets in the pre-registration exist to
    # accommodate.
    base: dict[str, object] = dict(
        bootstrap_replicates=150,
        target_coverage=0.85,
        matched_coverage_tolerance=0.08,
        target_selective_risk=0.30,
        risk_control_delta=0.30,
        lambda_grid_size=7,
        family_wise_alpha=0.05,
        min_calibration_query_count=10,
        min_evaluation_query_count=10,
        random_seed=7,
    )
    base.update(overrides)
    return V423ConformalRiskControlConfig(**base)  # type: ignore[arg-type]


def test_hoeffding_bentkus_pvalue_bounds_and_edge_cases() -> None:
    assert _hoeffding_bentkus_pvalue(0.5, 0.2, 100) == 1.0
    assert 0.0 <= _hoeffding_bentkus_pvalue(0.05, 0.2, 50) <= 1.0
    assert _hoeffding_bentkus_pvalue(0.0, 0.0, 10) == 1.0
    small_n = _hoeffding_bentkus_pvalue(0.05, 0.2, 20)
    large_n = _hoeffding_bentkus_pvalue(0.05, 0.2, 2000)
    assert large_n <= small_n


def test_mondrian_conformal_coverage_meets_target_and_is_more_efficient_for_primary() -> None:
    config = _config()
    scores = _fixture_scores(query_count=200, seed=1)
    frontier = build_mondrian_conformal_sets(scores, config)
    stratum_rows = frontier.loc[frontier["stratum"].eq("clean_external_eval")]
    baseline_row = stratum_rows.loc[stratum_rows["method"].eq(BASELINE_METHOD)].iloc[0]
    primary_row = stratum_rows.loc[stratum_rows["method"].eq(PRIMARY_METHOD)].iloc[0]
    assert bool(baseline_row["coverage_guarantee_validated"])
    assert bool(primary_row["coverage_guarantee_validated"])
    assert primary_row["mean_set_size"] < baseline_row["mean_set_size"]


def test_selective_risk_control_selects_lambda_and_respects_guarantee_on_eval() -> None:
    config = _config()
    scores = _fixture_scores(query_count=200, seed=1)
    frontier = build_selective_risk_control(scores, config)
    primary_row = frontier.loc[
        frontier["stratum"].eq("clean_external_eval") & frontier["method"].eq(PRIMARY_METHOD)
    ].iloc[0]
    assert primary_row["status"] == "OK"
    assert np.isfinite(primary_row["lambda_hat"])
    assert bool(primary_row["risk_guarantee_respected_on_eval"])


def test_select_risk_controlling_lambda_returns_no_valid_lambda_when_infeasible() -> None:
    config = _config(target_selective_risk=1e-6, risk_control_delta=1e-6)
    scores = _fixture_scores()
    calibration = scores.loc[scores["is_development_train"]]
    from rpfm.domain.v4_23.conformal_risk_control import _query_score_records

    records = _query_score_records(calibration, "M2_s0_score")
    selection = select_risk_controlling_lambda(records, config)
    assert selection["status"] == "NO_VALID_LAMBDA"
    assert not np.isfinite(selection["lambda_hat"])


def test_matched_guarantee_set_efficiency_detects_real_signal() -> None:
    config = _config()
    scores = _fixture_scores(query_count=200, seed=1)
    result = matched_guarantee_set_efficiency(scores, config)
    row = result.loc[result["stratum"].eq("clean_external_eval")].iloc[0]
    assert row["relative_set_size_reduction"] > 0
    assert bool(row["matched_guarantee_efficiency_pass"])


def test_matched_guarantee_set_efficiency_absent_without_real_signal() -> None:
    config = _config()
    scores = _null_signal_scores(query_count=200, seed=1)
    result = matched_guarantee_set_efficiency(scores, config)
    if not result.empty:
        assert not result["matched_guarantee_efficiency_pass"].any()


def test_matched_guarantee_selective_efficiency_detects_real_signal() -> None:
    config = _config()
    scores = _fixture_scores(query_count=200, seed=1)
    result = matched_guarantee_selective_efficiency(scores, config)
    row = result.loc[result["stratum"].eq("clean_external_eval")].iloc[0]
    assert row["primary_abstention_fraction"] <= row["baseline_abstention_fraction"]
    assert bool(row["matched_guarantee_selective_efficiency_pass"])


def test_matched_guarantee_selective_efficiency_absent_without_real_signal() -> None:
    config = _config()
    scores = _null_signal_scores(query_count=200, seed=1)
    result = matched_guarantee_selective_efficiency(scores, config)
    if not result.empty:
        assert not result["matched_guarantee_selective_efficiency_pass"].any()


def test_build_decision_efficiency_claim_candidate_when_guarantee_and_signal_present() -> None:
    config = _config()
    guarantee_validity = {
        "coverage_guarantee_validated": True,
        "selective_risk_guarantee_validated": True,
        "guarantee_validated": True,
    }
    set_efficiency = pd.DataFrame(
        {"stratum": ["clean_external_eval"], "matched_guarantee_efficiency_pass": [True]}
    )
    selective_efficiency = pd.DataFrame(
        {"stratum": ["clean_external_eval"], "matched_guarantee_selective_efficiency_pass": [False]}
    )
    decision = build_decision(guarantee_validity, set_efficiency, selective_efficiency, config)
    assert decision["overall_decision"] == "V4_23_TRACK_B_EFFICIENCY_CLAIM_CANDIDATE"
    assert decision["performance_claim_allowed"] is False


def test_build_decision_continues_track_b_when_no_increment_and_not_exhausted() -> None:
    config = _config(track_b_sources_exhausted=False)
    guarantee_validity = {
        "coverage_guarantee_validated": True,
        "selective_risk_guarantee_validated": True,
        "guarantee_validated": True,
    }
    empty = pd.DataFrame()
    decision = build_decision(guarantee_validity, empty, empty, config)
    assert decision["overall_decision"] == "V4_23_VALIDITY_CONFIRMED_NO_EFFICIENCY_INCREMENT_TRACK_B_CONTINUES"


def test_build_decision_terminates_track_b_when_sources_exhausted() -> None:
    config = _config(track_b_sources_exhausted=True)
    guarantee_validity = {
        "coverage_guarantee_validated": True,
        "selective_risk_guarantee_validated": True,
        "guarantee_validated": True,
    }
    empty = pd.DataFrame()
    decision = build_decision(guarantee_validity, empty, empty, config)
    assert decision["overall_decision"] == "V4_23_TRACK_B_TERMINATED_CONVERT_TO_TRACK_A_FRAMEWORK_PAPER"


def test_build_decision_flags_invalid_guarantee_regardless_of_efficiency() -> None:
    config = _config()
    guarantee_validity = {
        "coverage_guarantee_validated": False,
        "selective_risk_guarantee_validated": True,
        "guarantee_validated": False,
    }
    set_efficiency = pd.DataFrame(
        {"stratum": ["clean_external_eval"], "matched_guarantee_efficiency_pass": [True]}
    )
    decision = build_decision(guarantee_validity, set_efficiency, pd.DataFrame(), config)
    assert decision["overall_decision"] == "V4_23_GUARANTEE_VALIDITY_NOT_CONFIRMED_INVESTIGATE_IMPLEMENTATION"


def test_summarize_guarantee_validity_requires_all_primary_strata() -> None:
    config = _config()
    coverage_frontier = pd.DataFrame(
        {
            "stratum": ["clean_external_eval", "strict_heldout_eval"],
            "is_primary_stratum": [True, True],
            "coverage_guarantee_validated": [True, False],
        }
    )
    risk_frontier = pd.DataFrame(
        {
            "stratum": ["clean_external_eval"],
            "is_primary_stratum": [True],
            "status": ["OK"],
            "risk_guarantee_respected_on_eval": [True],
        }
    )
    summary = summarize_guarantee_validity(coverage_frontier, risk_frontier, config)
    assert summary["coverage_guarantee_validated"] is False
    assert summary["guarantee_validated"] is False
