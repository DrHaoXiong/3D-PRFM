from __future__ import annotations

import numpy as np
import pandas as pd

from rpfm.domain.v4_15.evaluation_scaffold import (
    V415EvaluationScaffoldConfig,
    add_fixed_features,
    build_delta_metrics,
    evaluate_methods,
    fit_baseline_and_residual,
)


def _toy_graph() -> pd.DataFrame:
    rows = []
    for idx in range(12):
        is_pos = idx in {0, 3, 6, 9}
        rows.append(
            {
                "dataset_id": "dev" if idx < 8 else "heldout",
                "leakage_role": "development_reference_not_external"
                if idx < 8
                else "external_heldout_denominator_candidate",
                "query_id": f"q{idx // 2}",
                "pair_id": f"q{idx // 2}|g{idx}",
                "gene_id": f"g{idx}",
                "gene_symbol": f"G{idx}",
                "label_status": "positive" if is_pos else "assayed_nonhit",
                "distance_to_tss": 60_000 + idx * 1000,
                "distance_bin": "distal_ge_50kb",
                "promoter_proximal": False,
                "distal_ge_50kb": True,
                "abc_available": idx % 3 == 0,
                "abc_score_max": 0.5 if idx % 3 == 0 else np.nan,
                "nasser_hic_contact_available": idx % 4 == 0,
                "nasser_hic_contact_max": 0.2 if idx % 4 == 0 else np.nan,
                "encode_contact_available": False,
                "encode_contact_max_score": np.nan,
                "primary_re2g_available": is_pos,
                "primary_re2g_score_max": 0.8 if is_pos else np.nan,
                "primary_direct_supported": is_pos,
                "candidate_gene_count": 2,
                "abc_missing_contact_covered": idx % 4 == 0 and idx % 3 != 0,
                "source_count_primary_direct": int(is_pos) + int(idx % 4 == 0),
            }
        )
    return pd.DataFrame(rows)


def _config() -> V415EvaluationScaffoldConfig:
    return V415EvaluationScaffoldConfig(
        min_train_positive_pairs=2,
        min_train_nonhit_pairs=2,
        min_eval_positive_pairs=1,
        min_eval_nonhit_pairs=1,
        bootstrap_replicates=5,
    )


def test_fit_uses_development_only_and_preserves_no_direct_baseline() -> None:
    graph = add_fixed_features(_toy_graph())
    scores, artifact = fit_baseline_and_residual(graph, config=_config())

    assert artifact["training_pair_count"] == 8
    assert artifact["heldout_used_for_training_or_tuning"] is False
    no_direct = ~scores["primary_direct_supported"]
    assert np.allclose(
        scores.loc[no_direct, "M2_s0_score"],
        scores.loc[no_direct, "M3_residual_score"],
        atol=1e-12,
    )


def test_evaluate_methods_and_delta_metrics_emit_rows() -> None:
    graph = add_fixed_features(_toy_graph())
    scores, _ = fit_baseline_and_residual(graph, config=_config())
    metrics, strata = evaluate_methods(scores, _config())
    delta = build_delta_metrics(metrics)

    assert "strict_heldout_eval" in set(strata["stratum"])
    assert {"M2_s0_calibrated", "M3_baseline_plus_gated_direct_residual"}.issubset(
        set(metrics["method"])
    )
    assert "M3_minus_M2" in set(delta["comparison"])
