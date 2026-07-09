from __future__ import annotations

import numpy as np
import pandas as pd

from rpfm.domain.v4_18.query_artifact_validation import (
    V418QueryArtifactValidationConfig,
    _query_fixed_permuted_score,
    _query_metric_rows,
    build_decision,
    query_metric_tables,
)


def _scores() -> pd.DataFrame:
    rows = []
    for query in range(30):
        for rank in range(3):
            positive = rank == 0
            direct = rank < 2
            rows.append(
                {
                    "dataset_id": "heldout",
                    "assay_context": "K562",
                    "leakage_role": "strict_heldout",
                    "query_id": f"q{query}",
                    "gene_id": f"g{query}_{rank}",
                    "label_value": int(positive),
                    "label_status": "positive" if positive else "assayed_nonhit",
                    "distance_to_tss": 60_000,
                    "distance_bin": "distal",
                    "is_development_train": False,
                    "is_clean_external_eval": True,
                    "is_strict_heldout_eval": True,
                    "primary_direct_supported": direct,
                    "contact_available": direct,
                    "primary_re2g_available": positive,
                    "abc_missing_contact_covered": direct,
                    "source_count_primary_direct": int(direct),
                    "candidate_gene_count": 3,
                    "encode_contact_file_count": int(direct),
                    "abc_available": False,
                    "M2_s0_score": 1.0 - rank,
                    "M3_residual_score": 2.0 if positive else 0.5 - rank,
                    "M3_residual_delta": 1.0 if positive else 0.0,
                    "score_artifact_control": 1.0 - rank,
                    "score_no_source_count": 2.0 if positive else 0.5 - rank,
                    "score_source_count_only": 1.0 - rank,
                    "score_no_re2g": 1.0 - rank,
                    "score_no_contact": 2.0 if positive else 0.5 - rank,
                }
            )
    return pd.DataFrame(rows)


def test_query_metric_rows_compute_top_metrics() -> None:
    metrics = _query_metric_rows(_scores(), "M3_residual_score")
    assert len(metrics) == 30
    assert metrics["top1"].mean() == 1.0
    assert metrics["top3"].mean() == 1.0
    assert metrics["mrr"].mean() == 1.0


def test_query_metric_tables_report_residual_delta() -> None:
    metrics, delta, registry = query_metric_tables(
        _scores(),
        V418QueryArtifactValidationConfig(
            min_eval_queries=10,
            min_eval_positive_queries=10,
            min_eval_positive_pairs=10,
            min_eval_nonhit_pairs=20,
        ),
    )
    assert not metrics.empty
    assert registry.loc[registry["stratum"].eq("strict_heldout_eval"), "evaluable"].iloc[0]
    row = delta.loc[
        delta["stratum"].eq("strict_heldout_eval")
        & delta["comparison"].eq("M3_residual_minus_M2")
    ].iloc[0]
    assert row["delta_top1"] == 0.0
    assert row["delta_mrr"] == 0.0


def test_query_fixed_permutation_keeps_no_direct_zero() -> None:
    scores = _scores().copy()
    scores.loc[~scores["primary_direct_supported"], "M3_residual_delta"] = 9.0
    permuted_score = _query_fixed_permuted_score(scores, np.random.default_rng(1))
    no_direct = ~scores["primary_direct_supported"].to_numpy(bool)
    assert np.allclose(
        permuted_score[no_direct],
        scores.loc[no_direct, "M2_s0_score"].to_numpy(float),
    )


def test_build_decision_distinguishes_query_level_readiness() -> None:
    bootstrap = pd.DataFrame(
        {
            "stratum": [
                "clean_external_eval",
                "strict_heldout_eval",
                "direct_supported_distal_ge_50kb",
                "heldout_direct_supported_distal_ge_50kb",
                "abc_missing_contact_covered",
            ],
            "delta_mrr_ci95_low": [0.0] * 5,
            "delta_top3_ci95_low": [0.0] * 5,
            "delta_query_auprc_ci95_low": [0.01] * 5,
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
    external = pd.DataFrame(
        {
            "recommended_role": ["strict_external_validation"],
            "positive_pair_count": [30],
            "nonhit_pair_count": [300],
        }
    )
    contact = pd.DataFrame({"contact_supported_positive_pair_count": [30]})
    gwas = pd.DataFrame(
        {
            "requirement": ["fine_mapping_signal_contract", "path_or_candidate_graph"],
            "available": [True, True],
        }
    )
    decision = build_decision(
        pd.DataFrame(),
        bootstrap,
        nulls,
        external,
        contact,
        gwas,
        V418QueryArtifactValidationConfig(),
    )
    assert decision["overall_decision"] == "V4_18_QUERY_LEVEL_AND_ARTIFACT_CONTROLS_PASS"
    assert decision["performance_claim_allowed"] is False
