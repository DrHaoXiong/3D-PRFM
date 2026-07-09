from __future__ import annotations

import pandas as pd

from rpfm.domain.v4_14.direct_evidence_overlap import (
    V414DirectEvidenceOverlapConfig,
    _match_re2g_chunk,
    attach_re2g_support,
    build_gate_decision,
    build_initial_graph,
    finalize_direct_flags,
)


def _labels() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "denominator_row_id": [0, 1, 2],
            "dataset_id": ["heldout", "heldout", "heldout"],
            "leakage_role": ["external_heldout_denominator_candidate"] * 3,
            "query_id": ["chr1:100-200", "chr1:100-200", "chr1:500-600"],
            "pair_id": ["chr1:100-200|ENSG1", "chr1:100-200|ENSG2", "chr1:500-600|ENSG1"],
            "chrom": ["chr1", "chr1", "chr1"],
            "start": [100, 100, 500],
            "end": [200, 200, 600],
            "chrom_grch38": ["chr1", "chr1", "chr1"],
            "start_grch38": [100, 100, 500],
            "end_grch38": [200, 200, 600],
            "gene_id": ["ENSG1", "ENSG2", "ENSG1"],
            "gene_symbol": ["GENE1", "GENE2", "GENE1"],
            "gene_symbol_upper": ["GENE1", "GENE2", "GENE1"],
            "label_status": ["positive", "assayed_nonhit", "assayed_nonhit"],
            "distance_to_tss": [60_000, 60_000, 80_000],
            "distal_ge_10kb": [True, True, True],
            "distal_ge_50kb": [True, True, True],
            "distal_ge_100kb": [False, False, False],
            "candidate_gene_count": [2, 2, 1],
        }
    )


def test_re2g_chunk_requires_interval_and_gene_overlap() -> None:
    chunk = pd.DataFrame(
        {
            "chr": ["chr1", "chr1", "chr1"],
            "start": [120, 120, 700],
            "end": [180, 180, 800],
            "TargetGeneEnsemblID": ["ENSG1", "ENSGX", "ENSG1"],
            "TargetGene": ["GENE1", "OTHER", "GENE1"],
            "Score": [0.9, 0.8, 0.7],
        }
    )

    matches = _match_re2g_chunk(
        chunk,
        _labels(),
        file_accession="ENCFFTEST",
        support_mode="primary_thresholded",
    )

    assert matches["denominator_row_id"].tolist() == [0]
    assert float(matches.iloc[0].evidence_score) == 0.9


def test_abc_only_is_not_primary_direct() -> None:
    graph = build_initial_graph(_labels())
    graph["abc_available"] = [True, True, False]
    graph = finalize_direct_flags(graph)

    assert graph["abc_available"].tolist() == [True, True, False]
    assert graph["primary_direct_supported"].tolist() == [False, False, False]
    assert graph.loc[0, "candidate_tier_v4_14"] == "abc_supported_baseline_overlap"


def test_full_score_re2g_is_sensitivity_only() -> None:
    graph = build_initial_graph(_labels())
    full_matches = pd.DataFrame(
        {
            "denominator_row_id": [0, 1],
            "file_accession": ["FULL", "FULL"],
            "evidence_score": [0.4, 0.3],
        }
    )
    graph = attach_re2g_support(graph, full_matches, support_mode="full_score_sensitivity")
    graph = finalize_direct_flags(graph)

    assert graph["full_score_re2g_available"].tolist() == [True, True, False]
    assert graph["primary_direct_supported"].tolist() == [False, False, False]
    assert graph["sensitivity_direct_supported"].tolist() == [True, True, False]


def test_gate_separates_primary_from_sensitivity() -> None:
    graph = build_initial_graph(_labels())
    graph["primary_re2g_available"] = [False, False, False]
    graph["full_score_re2g_available"] = [True, True, False]
    graph = finalize_direct_flags(graph)

    decision = build_gate_decision(
        graph,
        pd.DataFrame(),
        config=V414DirectEvidenceOverlapConfig(
            min_direct_supported_positive_pairs=1,
            min_direct_supported_nonhit_pairs=1,
            min_direct_supported_query_fraction=0.0,
            min_distal_direct_supported_positives=1,
            min_multigene_direct_supported_queries=1,
        ),
    )

    assert decision["primary_direct_overlap_pass"] is False
    assert decision["full_score_sensitivity_overlap_pass"] is True
    assert decision["overall_decision"] == "V4_14_PRIMARY_FAIL_FULL_SCORE_RE2G_SENSITIVITY_PASS"
