from __future__ import annotations

from pathlib import Path

import pandas as pd

from rpfm.domain.v4_9.tapseq_overlap_attribution import (
    V49TapseqAttributionConfig,
    _decision,
    _global_candidate_support,
    _loss_cascade,
    _positive_detail,
    run_v4_9_tapseq_overlap_attribution,
)


def test_global_candidate_support_detects_baseline_only_graph() -> None:
    candidate = pd.DataFrame(
        {
            "pair_id": ["q1|g1", "q1|g2"],
            "query_id": ["q1", "q1"],
            "contact_available": [False, False],
            "variant_effect_available": [False, False],
            "abc_available": [False, False],
            "re2g_available": [False, False],
        }
    )
    support = _global_candidate_support(candidate)
    assert int(support.loc[support.support_column.eq("contact_available"), "supported_pair_count"].iloc[0]) == 0
    decision = _decision(
        support,
        pd.DataFrame(
            {
                "label_status": ["positive"],
                "total_pairs": [1],
                "query_overlap_pairs": [1],
                "pair_overlap_pairs": [1],
                "any_supported_pairs": [0],
                "direct_supported_pairs": [0],
                "no_current_query_overlap_pairs": [0],
                "query_overlap_gene_pair_missing_pairs": [0],
                "pair_overlap_no_support_pairs": [1],
                "support_no_direct_pairs": [0],
            }
        ),
    )
    assert decision["overall_decision"] == "CURRENT_CANDIDATE_GRAPH_BASELINE_ONLY_TAPSEQ_NOT_IDENTIFIABLE"


def test_loss_cascade_separates_query_pair_and_support_loss() -> None:
    overlap = pd.DataFrame(
        {
            "label_status": ["positive", "positive", "positive"],
            "overlaps_current_candidate_query": [False, True, True],
            "overlaps_current_candidate_pair": [False, False, True],
            "any_supported_overlap": [False, False, False],
            "direct_supported_overlap": [False, False, False],
        }
    )
    cascade = _loss_cascade(overlap)
    row = cascade.loc[cascade.label_status.eq("positive")].iloc[0]
    assert int(row.no_current_query_overlap_pairs) == 1
    assert int(row.query_overlap_gene_pair_missing_pairs) == 1
    assert int(row.pair_overlap_no_support_pairs) == 1
    detail = _positive_detail(
        overlap.assign(
            element_id_hg19=["e1", "e2", "e3"],
            query_id=["q1", "q2", "q3"],
            gene_id=["g1", "g2", "g3"],
            gene_symbol=["G1", "G2", "G3"],
            reported_fdr=[0.01, 0.02, 0.03],
            overlapping_candidate_query_count=[0, 1, 1],
            contact_overlap=False,
            variant_effect_overlap=False,
            abc_overlap=False,
            re2g_overlap=False,
        )
    )
    assert detail.loss_category.tolist() == [
        "no_current_query_overlap",
        "query_overlap_gene_pair_missing",
        "pair_overlap_no_support",
    ]


def test_v49_run_writes_outputs(tmp_path: Path) -> None:
    v48 = tmp_path / "v48"
    v48.mkdir()
    overlap = pd.DataFrame(
        {
            "label_status": ["positive", "assayed_nonhit"],
            "element_id_hg19": ["e1", "e1"],
            "query_id": ["q1", "q1"],
            "gene_id": ["g1", "g2"],
            "gene_symbol": ["G1", "G2"],
            "reported_fdr": [0.01, None],
            "overlaps_current_candidate_query": [True, True],
            "overlaps_current_candidate_pair": [True, True],
            "overlapping_candidate_query_count": [1, 1],
            "any_supported_overlap": [False, False],
            "direct_supported_overlap": [False, False],
            "contact_overlap": [False, False],
            "variant_effect_overlap": [False, False],
            "abc_overlap": [False, False],
            "re2g_overlap": [False, False],
        }
    )
    overlap.to_parquet(v48 / "v4_8_tapseq_current_candidate_overlap.parquet", index=False)
    candidate = pd.DataFrame(
        {
            "pair_id": ["q1|g1", "q1|g2"],
            "query_id": ["q1", "q1"],
            "contact_available": [False, False],
            "variant_effect_available": [False, False],
            "abc_available": [False, False],
            "re2g_available": [False, False],
            "candidate_source_flags": ["distance", "distance"],
        }
    )
    candidate_path = tmp_path / "candidate.parquet"
    candidate.to_parquet(candidate_path, index=False)
    out = tmp_path / "out"
    decision = run_v4_9_tapseq_overlap_attribution(
        V49TapseqAttributionConfig(
            v48_output_dir=v48,
            candidate_universe=candidate_path,
            output_dir=out,
        ),
        command=["pytest"],
    )
    assert decision["current_candidate_global_has_any_support"] is False
    for name in [
        "v4_9_global_candidate_support_audit.tsv",
        "v4_9_tapseq_overlap_loss_cascade.tsv",
        "v4_9_positive_loss_detail.tsv",
        "v4_9_current_graph_source_flag_audit.tsv",
        "v4_9_attribution_decision.json",
        "v4_9_tapseq_overlap_support_attribution_report.md",
        "v4_9_freeze_manifest.json",
    ]:
        assert (out / name).exists()

