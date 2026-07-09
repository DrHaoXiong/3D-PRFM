from __future__ import annotations

import math

import numpy as np
import pandas as pd

from rpfm.benchmark.v3 import run_v3_residual_benchmark
from rpfm.inference import LinearScoreModel, V3ResidualModelArtifact, score_v3_candidates
from rpfm.learning import OffsetLogisticRegression


def _model() -> V3ResidualModelArtifact:
    baseline = LinearScoreModel.from_coefficients(
        {
            "distance_log1p_abs": -0.1,
            "abc_score": 1.0,
            "abc_missing": -0.05,
        },
        feature_names=("distance_log1p_abs", "abc_score", "abc_missing"),
    )
    residual = LinearScoreModel.from_coefficients(
        {"contact_log1p": 2.0},
        feature_names=("contact_log1p",),
    )
    return V3ResidualModelArtifact(
        baseline_model=baseline,
        residual_model=residual,
        benchmark_eligibility_flags={"synthetic": True},
    )


def _candidates() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "variant_id": "v1",
                "gene_id": "g1",
                "abs_distance_to_tss": 100,
                "ABC": 0.1,
                "contact_log1p": 0.0,
                "label": 0,
            },
            {
                "variant_id": "v1",
                "gene_id": "g2",
                "abs_distance_to_tss": 1_000,
                "ABC": 0.2,
                "contact_log1p": 1.0,
                "coverage_score": 1.0,
                "assay_quality": 1.0,
                "mapping_confidence": 1.0,
                "context_compatibility": 1.0,
                "label": 1,
            },
            {
                "variant_id": "v2",
                "gene_id": "g3",
                "abs_distance_to_tss": 50,
                "ABC": np.nan,
                "contact_log1p": 0.0,
                "label": 1,
            },
            {
                "variant_id": "v2",
                "gene_id": "g4",
                "abs_distance_to_tss": 5_000,
                "ABC": np.nan,
                "contact_log1p": 0.0,
                "label": 0,
            },
        ]
    )


def test_no_direct_gate_preserves_exact_baseline_score() -> None:
    scored = score_v3_candidates(_candidates(), _model())
    no_direct = scored.loc[scored.direct_gate.eq(0.0)]
    assert not no_direct.empty
    assert (no_direct.final_score == no_direct.baseline_score).all()
    assert no_direct.residual_applied.eq(False).all()


def test_direct_gate_applies_only_gated_residual_delta() -> None:
    scored = score_v3_candidates(_candidates(), _model())
    direct = scored.loc[scored.gene_id.eq("g2")].iloc[0]
    assert direct.direct_gate == 1.0
    assert math.isclose(direct.residual_delta, 2.0)
    assert math.isclose(direct.final_score, direct.baseline_score + 2.0)


def test_v3_softmax_sums_to_one_per_variant_and_is_order_invariant() -> None:
    first = score_v3_candidates(_candidates(), _model())
    second = score_v3_candidates(_candidates().sample(frac=1.0, random_state=7), _model())
    assert np.allclose(first.groupby("variant_id").r_given_variant.sum().to_numpy(), 1.0)
    assert first[["variant_id", "gene_id", "final_score"]].equals(
        second[["variant_id", "gene_id", "final_score"]]
    )


def test_missing_abc_has_indicator_and_is_not_required_to_be_zero_input() -> None:
    scored = score_v3_candidates(_candidates(), _model())
    missing = scored.loc[scored.variant_id.eq("v2")]
    assert missing.abc_missing.eq(1.0).all()
    assert missing.abc_score.eq(0.0).all()


def test_offset_logistic_regression_uses_offset_and_converges() -> None:
    x = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    offset = np.zeros(len(y))
    gate = np.ones(len(y))
    model = OffsetLogisticRegression(l2_penalty=0.01, max_iter=500).fit(
        x,
        y,
        offset=offset,
        gate=gate,
    )
    assert model.converged_
    assert model.coef_ is not None
    assert model.coef_[0] > 0.0
    probabilities = model.predict_proba(x, offset=offset, gate=gate)[:, 1]
    assert probabilities[-1] > probabilities[0]


def test_v3_residual_benchmark_writes_expected_outputs(tmp_path) -> None:
    candidates = _candidates()
    path = tmp_path / "candidates.parquet"
    candidates.to_parquet(path, index=False)
    model = _model()
    model_path = tmp_path / "model.json"
    model.write_json(model_path)
    output = tmp_path / "out"

    decision = run_v3_residual_benchmark(
        path,
        output,
        model_path=model_path,
        bootstrap_replicates=20,
        seed=11,
    )

    assert decision["criteria"]["no_direct_exact_baseline"] is True
    for name in [
        "v3_score_decomposition.parquet",
        "v3_metric_by_method.parquet",
        "v3_grouped_bootstrap.parquet",
        "v3_gate_decision.json",
        "v3_model_artifact.json",
        "v3_residual_feasibility_report.md",
        "provenance.json",
    ]:
        assert (output / name).exists()
