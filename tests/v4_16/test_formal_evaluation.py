from __future__ import annotations

import numpy as np
import pandas as pd

from rpfm.domain.v4_16.formal_evaluation import (
    _permute_residual_by_distance,
    build_decision,
    build_strata,
    source_stability_table,
)


def _scores() -> pd.DataFrame:
    rows = []
    for idx in range(12):
        direct = idx % 3 == 0
        rows.append(
            {
                "query_id": f"q{idx // 2}",
                "gene_id": f"g{idx}",
                "label_status": "positive" if idx in {0, 4, 8} else "assayed_nonhit",
                "label_value": int(idx in {0, 4, 8}),
                "distance_bin": "distal_ge_50kb",
                "distance_to_tss": 60_000 + idx,
                "is_clean_external_eval": True,
                "is_strict_heldout_eval": idx >= 8,
                "dataset_id": "heldout" if idx >= 8 else "gasperini_2019_at_scale",
                "primary_direct_supported": direct,
                "contact_available": direct,
                "primary_re2g_available": False,
                "nasser_hic_contact_available": direct,
                "encode_contact_available": False,
                "abc_missing_contact_covered": direct,
                "M2_s0_score": 0.1 * idx,
                "M3_residual_delta": 1.0 if direct else 0.0,
                "M3_residual_score": 0.1 * idx + (1.0 if direct else 0.0),
            }
        )
    return pd.DataFrame(rows)


def test_build_strata_contains_primary_masks() -> None:
    strata = build_strata(_scores())
    assert "clean_external_eval" in strata
    assert "direct_supported_distal_ge_50kb" in strata
    assert int(strata["direct_supported_distal_ge_50kb"].sum()) == 4


def test_distance_bin_permutation_preserves_no_direct_zero_delta() -> None:
    scores = _scores()
    permuted = _permute_residual_by_distance(scores, np.random.default_rng(1))
    assert np.all(permuted[~scores["primary_direct_supported"].to_numpy(bool)] == 0.0)
    assert sorted(permuted[scores["primary_direct_supported"].to_numpy(bool)].tolist()) == [1.0] * 4


def test_decision_separates_ranking_from_calibration() -> None:
    stability = pd.DataFrame(
        {
            "stratum": ["clean_external_eval", "direct_supported_distal_ge_50kb"],
            "is_primary_stratum": [True, True],
            "stable_ranking_increment": [True, True],
            "stable_calibrated_probability_increment": [False, False],
        }
    )
    delta = pd.DataFrame(
        {
            "stratum": ["clean_external_eval"],
            "delta_auprc": [0.01],
            "delta_log_loss": [0.0],
        }
    )
    decision = build_decision(stability, delta)
    assert decision["stable_ranking_increment"] is True
    assert decision["stable_calibrated_probability_increment"] is False
    assert decision["overall_decision"] == "V4_16_STABLE_RANKING_INCREMENT_CALIBRATION_NOT_STABLE"


def test_source_stability_requires_bootstrap_and_null_pass() -> None:
    delta = pd.DataFrame(
        {
            "stratum": ["clean_external_eval"],
            "delta_auprc": [0.05],
            "delta_log_loss": [-0.01],
            "delta_brier": [-0.01],
            "delta_mrr": [0.0],
        }
    )
    bootstrap = pd.DataFrame(
        {
            "stratum": ["clean_external_eval"],
            "delta_auprc_ci95_low": [0.02],
            "delta_auprc_ci95_high": [0.08],
            "delta_log_loss_ci95_low": [-0.02],
            "delta_log_loss_ci95_high": [-0.001],
            "delta_brier_ci95_low": [-0.02],
            "delta_brier_ci95_high": [-0.001],
            "delta_mrr_ci95_low": [-0.005],
            "delta_mrr_ci95_high": [0.01],
        }
    )
    null = pd.DataFrame(
        {
            "stratum": ["clean_external_eval"],
            "delta_auprc_null_ci95_high": [0.01],
            "delta_auprc_empirical_p_better_or_equal": [0.01],
        }
    )
    stability = source_stability_table(delta, bootstrap, null)
    row = stability.iloc[0]
    assert bool(row["stable_ranking_increment"])
    assert bool(row["stable_calibrated_probability_increment"])
