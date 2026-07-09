from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from rpfm.pilot.phase5 import FrozenModelScorer, match_components


def _artifact() -> dict[str, object]:
    return {
        "feature_names": [
            "contact_log1p",
            "enhancer_activity_log1p",
            "promoter_activity_quantile",
            "distance_log1p",
            "contact_coverage",
        ],
        "assignability_feature_names": [
            "max_gene_score",
            "top1_top2_gap",
            "entropy",
            "top_gene_probability",
            "candidate_count",
            "coverage",
            "missingness",
            "assay_quality",
        ],
        "temperature": 1.0,
        "assignment_call_threshold": 0.8,
        "gene_scaler_mean": [0.0] * 5,
        "gene_scaler_scale": [1.0] * 5,
        "gene_coefficients": [1.0] * 5,
        "gene_intercept": 0.0,
        "assignability_scaler_mean": [0.0] * 8,
        "assignability_scaler_scale": [1.0] * 8,
        "assignability_coefficients": [0.0] * 8,
        "assignability_intercept": 0.0,
        "platt_calibrated": False,
    }


def test_frozen_path_adapter_preserves_phase4_feature_contract(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps(_artifact()), encoding="utf-8")
    scorer = FrozenModelScorer(path)
    frame = pd.DataFrame(
        {
            "contact_log1p": [np.log1p(2.0), np.nan],
            "enhancer_activity_log1p": [np.log1p(3.0), np.nan],
            "promoter_activity_log1p": [np.log1p(0.75), np.nan],
            "distance_log1p_abs": [np.log1p(100.0), np.nan],
        }
    )
    adapted = scorer.path_feature_frame(frame)
    assert adapted.loc[0, "promoter_activity_quantile"] == pytest.approx(0.75)
    assert adapted.loc[0, "contact_coverage"] == 1.0
    assert adapted.loc[1].tolist() == [0.0] * 5


def test_assignability_is_continuous_and_threshold_free(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps(_artifact()), encoding="utf-8")
    scorer = FrozenModelScorer(path)
    values = {name: 0.0 for name in scorer.artifact["assignability_feature_names"]}
    assert scorer.assignability(values) == pytest.approx(0.5)
    assert scorer.assignability(values) != scorer.assignment_threshold


def test_component_matching_is_one_to_one_by_alpha_cosine():
    primary = {"p1": {"a": 1.0}, "p2": {"b": 1.0}}
    sensitivity = {"s1": {"b": 1.0}, "s2": {"a": 1.0}}
    matches = match_components(primary, sensitivity)
    assert {(left, right) for left, right, _ in matches} == {("p1", "s2"), ("p2", "s1")}
    assert all(score == pytest.approx(1.0) for _, _, score in matches)
