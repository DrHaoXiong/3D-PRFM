from __future__ import annotations

import numpy as np
import pandas as pd

from rpfm.domain.v4_19.query_objective_rescue import (
    V419QueryObjectiveRescueConfig,
    QuerySoftmaxResidualModel,
    build_decision,
    fit_query_models,
    query_metric_tables,
    residualize_features,
)


def _fixture() -> pd.DataFrame:
    rows = []
    for q in range(40):
        for rank in range(4):
            positive = rank == 1
            direct = rank in {0, 1}
            rows.append(
                {
                    "dataset_id": "dev" if q < 30 else "heldout",
                    "query_id": f"q{q}",
                    "gene_id": f"g{q}_{rank}",
                    "label_status": "positive" if positive else "assayed_nonhit",
                    "label_value": int(positive),
                    "distance_bin": "distal",
                    "distance_to_tss": 60_000,
                    "is_development_train": q < 30,
                    "is_clean_external_eval": q >= 30,
                    "is_strict_heldout_eval": q >= 30,
                    "primary_direct_supported": direct,
                    "contact_available": direct,
                    "primary_re2g_available": positive,
                    "abc_missing_contact_covered": direct,
                    "M2_s0_score": 2.0 - rank,
                    "M3_residual_score": 2.0 - rank,
                    "M3_residual_delta": 0.0,
                    "primary_re2g_score": 2.0 if positive else 0.0,
                    "nasser_contact_available": False,
                    "nasser_contact_score": 0.0,
                    "encode_contact_available": False,
                    "encode_contact_score": 0.0,
                    "source_count_primary_direct": int(direct),
                    "candidate_gene_count": 4,
                    "encode_contact_file_count": int(direct),
                    "abc_available": False,
                }
            )
    return pd.DataFrame(rows)


def test_query_softmax_model_learns_positive_direct_feature() -> None:
    scores = _fixture()
    features = scores[["primary_re2g_available", "primary_re2g_score"]].astype(float).to_numpy()
    labels = scores["label_value"].to_numpy(int)
    model = QuerySoftmaxResidualModel(l2_penalty=0.1, max_iter=500).fit(
        features,
        labels,
        offset=scores["M2_s0_score"].to_numpy(float),
        gate=scores["primary_direct_supported"].astype(float).to_numpy(),
        query_ids=scores["query_id"],
        train_mask=scores["is_development_train"].to_numpy(bool),
    )
    assert model.converged_
    assert model.train_query_count_ == 30
    assert model.coef_ is not None
    assert model.coef_[0] > 0


def test_residualize_features_removes_linear_artifact_component() -> None:
    artifact = np.arange(20, dtype=float).reshape(-1, 1)
    features = np.column_stack([2.0 * artifact[:, 0] + 1.0])
    residual, coef = residualize_features(features, artifact, np.ones(20, dtype=bool))
    assert coef.shape == (2, 1)
    assert np.allclose(residual, 0.0, atol=1e-10)


def test_fit_query_models_preserves_no_direct_baseline() -> None:
    scores, artifact = fit_query_models(_fixture(), V419QueryObjectiveRescueConfig())
    no_direct = ~scores["primary_direct_supported"]
    assert np.allclose(scores.loc[no_direct, "V419_query_score"], scores.loc[no_direct, "M2_s0_score"])
    assert artifact["heldout_used_for_training_or_tuning"] is False
    assert artifact["direct_model_train_query_count"] == 30


def test_query_metric_tables_include_v419_comparison() -> None:
    scores, _ = fit_query_models(_fixture(), V419QueryObjectiveRescueConfig())
    _, delta, registry = query_metric_tables(
        scores,
        V419QueryObjectiveRescueConfig(
            min_eval_queries=5,
            min_eval_positive_queries=5,
            min_eval_positive_pairs=5,
            min_eval_nonhit_pairs=10,
        ),
    )
    assert registry["evaluable"].any()
    assert "V419_query_softmax_minus_M2" in set(delta["comparison"])


def test_build_decision_reports_go_when_key_query_metrics_pass() -> None:
    bootstrap = pd.DataFrame(
        {
            "stratum": ["direct_supported_distal_ge_50kb", "abc_missing_contact_covered"],
            "delta_top1": [0.1, 0.0],
            "delta_top3": [0.1, 0.0],
            "delta_mrr": [0.1, 0.0],
            "delta_query_auprc": [0.1, 0.0],
            "delta_mrr_ci95_low": [0.01, 0.0],
            "delta_query_auprc_ci95_low": [0.01, 0.0],
        }
    )
    delta = pd.DataFrame(
        {
            "stratum": ["direct_supported_distal_ge_50kb", "abc_missing_contact_covered"],
            "comparison": ["V419_artifact_query_minus_M2", "V419_artifact_query_minus_M2"],
            "delta_mrr": [0.0, -0.1],
        }
    )
    nulls = pd.DataFrame(
        {
            "stratum": [
                "direct_supported_distal_ge_50kb",
                "direct_supported_distal_ge_50kb",
                "abc_missing_contact_covered",
                "abc_missing_contact_covered",
            ],
            "metric": ["delta_mrr", "delta_query_auprc", "delta_mrr", "delta_query_auprc"],
            "observed_exceeds_null_ci95_high": [True, True, True, True],
        }
    )
    _, decision = build_decision(delta, bootstrap, nulls)
    assert decision["overall_decision"] == "V4_19_QUERY_OBJECTIVE_RESCUE_GO"
