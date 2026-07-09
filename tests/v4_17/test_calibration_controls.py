from __future__ import annotations

import numpy as np
import pandas as pd

from rpfm.domain.v4_17.calibration_controls import (
    V417CalibrationControlsConfig,
    _permute_delta,
    add_residual_contributions,
    fit_platt_calibrators,
    stability_decision,
)


def _scores_for_contribution() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "query_id": ["q1", "q1", "q2", "q2"],
            "gene_id": ["g1", "g2", "g3", "g4"],
            "label_value": [1, 0, 1, 0],
            "label_status": ["positive", "assayed_nonhit", "positive", "assayed_nonhit"],
            "distance_bin": ["distal", "distal", "distal", "distal"],
            "primary_direct_supported": [True, True, False, False],
            "primary_re2g_available": [True, False, False, False],
            "primary_re2g_score": [2.0, 0.0, 0.0, 0.0],
            "nasser_hic_contact_available": [False, True, False, False],
            "nasser_contact_score": [0.0, 0.5, 0.0, 0.0],
            "encode_contact_available": [False, False, False, False],
            "encode_contact_score": [0.0, 0.0, 0.0, 0.0],
            "source_count_primary_direct": [2.0, 1.0, 0.0, 0.0],
            "M2_s0_score": [0.0, 0.0, 0.0, 0.0],
            "M3_residual_score": [0.0, 0.0, 0.0, 0.0],
            "M3_residual_delta": [0.0, 0.0, 0.0, 0.0],
        }
    )


def _artifact() -> dict[str, object]:
    features = [
        "primary_re2g_available",
        "primary_re2g_score",
        "nasser_contact_available",
        "nasser_contact_score",
        "encode_contact_available",
        "encode_contact_score",
        "source_count_primary_direct",
    ]
    return {
        "residual_features": features,
        "residual_coefficients": [1.0, 0.5, 0.25, 0.1, 0.0, 0.0, 0.2],
        "residual_scaler_mean": [0.0] * len(features),
        "residual_scaler_scale": [1.0] * len(features),
        "residual_intercept": 0.05,
    }


def test_residual_contribution_ablation_keeps_no_direct_equal_to_baseline() -> None:
    scores = add_residual_contributions(_scores_for_contribution(), _artifact())
    no_direct = ~scores["primary_direct_supported"]
    assert np.allclose(scores.loc[no_direct, "score_no_source_count"], scores.loc[no_direct, "M2_s0_score"])
    assert np.allclose(scores.loc[no_direct, "score_source_count_only"], scores.loc[no_direct, "M2_s0_score"])
    assert scores.loc[0, "contrib_re2g"] > scores.loc[0, "contrib_source_count"]
    assert scores.loc[1, "contrib_contact"] > 0


def test_platt_calibrator_records_no_heldout_calibration_use() -> None:
    scores = pd.DataFrame(
        {
            "is_development_train": [True, True, True, True, False, False],
            "label_value": [1, 0, 1, 0, 1, 0],
            "M2_s0_score": [2.0, -2.0, 1.5, -1.5, 0.5, -0.5],
            "M3_residual_score": [2.5, -2.1, 1.8, -1.7, 0.7, -0.4],
            "score_artifact_control": [2.1, -1.9, 1.4, -1.4, 0.4, -0.6],
        }
    )
    calibrated, artifact = fit_platt_calibrators(scores)
    assert artifact["heldout_used_for_calibration"] is False
    assert artifact["calibration_training_role"] == "development_reference_not_external_only"
    assert "M3_calibrated_probability" in calibrated.columns
    assert calibrated["M3_calibrated_probability"].between(0, 1).all()


def test_permutation_preserves_no_direct_zero_and_can_condition_on_source_count() -> None:
    scores = pd.DataFrame(
        {
            "distance_bin": ["a", "a", "a", "a", "b", "b"],
            "source_count_primary_direct": [1, 1, 2, 2, 0, 0],
            "primary_direct_supported": [True, True, True, True, False, False],
            "M3_residual_delta": [0.1, 0.2, 0.3, 0.4, 9.0, 9.0],
        }
    )
    rng = np.random.default_rng(1)
    permuted = _permute_delta(scores, rng, preserve_source_count=True)
    assert np.all(permuted[~scores["primary_direct_supported"].to_numpy(bool)] == 0.0)
    assert sorted(permuted[:2].tolist()) == [0.1, 0.2]
    assert sorted(permuted[2:4].tolist()) == [0.3, 0.4]


def test_stability_decision_requires_ranking_calibration_and_controls() -> None:
    strata = [
        "clean_external_eval",
        "strict_heldout_eval",
        "direct_supported_distal_ge_50kb",
        "heldout_direct_supported_distal_ge_50kb",
        "abc_missing_contact_covered",
    ]
    observed_rows = []
    for stratum in strata:
        for comparison, delta in {
            "M3_calibrated_minus_M2": 0.10,
            "no_source_count_minus_M2": 0.08,
            "artifact_control_minus_M2": 0.01,
            "source_count_only_minus_M2": 0.01,
        }.items():
            observed_rows.append(
                {
                    "stratum": stratum,
                    "comparison": comparison,
                    "delta_auprc": delta,
                    "delta_log_loss": -0.01,
                    "delta_brier": -0.01,
                }
            )
    observed = pd.DataFrame(observed_rows)
    bootstrap = pd.DataFrame(
        {
            "stratum": strata,
            "delta_auprc_ci95_low": [0.01] * len(strata),
            "delta_log_loss_ci95_high": [0.0] * len(strata),
            "delta_brier_ci95_high": [0.0] * len(strata),
            "delta_auprc": [0.10] * len(strata),
            "delta_log_loss": [-0.01] * len(strata),
            "delta_brier": [-0.01] * len(strata),
        }
    )
    control_rows = []
    for stratum in strata:
        for null_name in [
            "distance_bin_delta_permutation",
            "distance_bin_source_count_delta_permutation",
            "degree_depth_source_matched_delta_permutation",
        ]:
            control_rows.append(
                {
                    "stratum": stratum,
                    "null_name": null_name,
                    "observed_exceeds_null_ci95_high": True,
                }
            )
    stability, decision = stability_decision(
        observed,
        bootstrap,
        pd.DataFrame(control_rows),
        V417CalibrationControlsConfig(),
    )
    assert decision["overall_decision"] == "V4_17_OBJECTIVE_PASS_STABLE_INCREMENT_NOT_ARTIFACT_EXPLAINED"
    assert bool(stability["ranking_retained"].all())
    assert bool(stability["calibration_not_worse"].all())
