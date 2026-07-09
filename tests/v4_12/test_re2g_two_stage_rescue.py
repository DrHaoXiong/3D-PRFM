from __future__ import annotations

import pandas as pd

from rpfm.domain.v4_12.re2g_two_stage_rescue import (
    _match_evidence_chunk,
    build_decision,
    summarize_support,
)


def _labels() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "query_id": ["chr8:100-200", "chr8:100-200", "chr8:500-600"],
            "pair_id": [
                "chr8:100-200|ENSG1",
                "chr8:100-200|ENSG2",
                "chr8:500-600|ENSG1",
            ],
            "chrom_grch38": ["chr8", "chr8", "chr8"],
            "start_grch38": [100, 100, 500],
            "end_grch38": [200, 200, 600],
            "gene_id": ["ENSG1", "ENSG2", "ENSG1"],
            "gene_symbol": ["GENE1", "GENE2", "GENE1"],
            "label_status": ["positive", "assayed_nonhit", "assayed_nonhit"],
            "candidate_gene_count": [2, 2, 1],
        }
    )


def _graph() -> pd.DataFrame:
    graph = _labels().copy()
    graph["direct_supported_candidate"] = False
    graph["contact_available"] = False
    graph["nasser_abs_distance_min"] = [20_000, 20_000, 1_000]
    return graph


def test_match_evidence_chunk_requires_gene_and_interval_overlap() -> None:
    chunk = pd.DataFrame(
        {
            "chr": ["chr8", "chr8", "chr8"],
            "start": [120, 120, 700],
            "end": [180, 180, 800],
            "TargetGeneEnsemblID": ["ENSG1", "ENSGX", "ENSG1"],
            "Score": [0.9, 0.8, 0.7],
            "ABC.Score.Feature": [0.2, 0.3, 0.4],
            "3DContact.Feature": [0.1, 0.2, 0.3],
            "distanceToTSS.Feature": [20_000, 20_000, 30_000],
        }
    )
    matched = _match_evidence_chunk(
        chunk,
        _labels(),
        file_accession="ENCFFTEST",
        support_mode="primary_thresholded",
    )
    assert matched.pair_id.tolist() == ["chr8:100-200|ENSG1"]
    assert float(matched.iloc[0].re2g_score) == 0.9


def test_summarize_support_combines_existing_direct_and_re2g() -> None:
    graph = _graph()
    graph.loc[graph.pair_id.eq("chr8:100-200|ENSG2"), "direct_supported_candidate"] = True
    matches = pd.DataFrame(
        {
            "pair_id": ["chr8:100-200|ENSG1"],
            "query_id": ["chr8:100-200"],
            "gene_id": ["ENSG1"],
            "label_status": ["positive"],
        }
    )
    _, summary = summarize_support(graph, matches, support_column="primary_re2g_available")
    assert summary["support_positive_pair_count"] == 1
    assert summary["combined_direct_positive_pair_count"] == 1
    assert summary["combined_direct_nonhit_pair_count"] == 1


def test_decision_separates_primary_from_full_sensitivity() -> None:
    primary = {
        "gate_pass": False,
        "combined_direct_positive_pair_count": 35,
        "combined_distal_positive_pair_count": 15,
    }
    full = {
        "gate_pass": True,
        "combined_direct_positive_pair_count": 70,
        "combined_distal_positive_pair_count": 25,
    }
    decision = build_decision(primary, full, full_downloaded=True)
    assert decision["overall_decision"] == "PRIMARY_FAIL_FULL_SCORE_SENSITIVITY_GATE_PASS"
    assert decision["primary_gate_pass"] is False
    assert decision["full_score_sensitivity_gate_pass"] is True
    assert decision["performance_claim_allowed"] is False
