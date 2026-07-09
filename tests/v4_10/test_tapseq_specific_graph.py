from __future__ import annotations

from pathlib import Path

import pandas as pd

from rpfm.domain.v4_10.tapseq_specific_graph import (
    V410TapseqSpecificGraphConfig,
    _match_encode_contacts_to_tapseq,
    _match_nasser_to_tapseq,
    _resource_manifest_frame,
    attach_encode_contact,
    attach_nasser_abc_contact,
    build_distance_strata,
    build_tapseq_candidate_graph,
    finalize_support_flags,
    gate_tapseq_specific_graph,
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
            "gene_symbol_upper": ["GENE1", "GENE2", "GENE1"],
            "label_status": ["positive", "assayed_nonhit", "assayed_nonhit"],
            "candidate_gene_count": [2, 2, 1],
        }
    )


def test_nasser_attachment_requires_interval_and_gene_match() -> None:
    labels = _labels()
    graph = build_tapseq_candidate_graph(labels)
    nasser = pd.DataFrame(
        {
            "chr": ["chr8", "chr8", "chr8"],
            "start": [120, 120, 520],
            "end": [180, 180, 580],
            "TargetGene": ["GENE1", "OTHER", "GENE1"],
            "TargetGeneTSS": [1000, 1000, 1000],
            "activity_base": [2.0, 3.0, 4.0],
            "TargetGenePromoterActivityQuantile": [0.8, 0.7, 0.6],
            "distance": [900, 900, 500],
            "isSelfPromoter": [False, False, False],
            "hic_contact": [0.2, 0.9, 0.0],
            "ABC.Score": [0.3, 0.8, 0.1],
            "CellType": ["K562-Roadmap", "K562-Roadmap", "K562-Roadmap"],
            "context_id": ["K562-Roadmap", "K562-Roadmap", "K562-Roadmap"],
            "target_gene_upper": ["GENE1", "OTHER", "GENE1"],
            "source_path": ["nasser.tsv", "nasser.tsv", "nasser.tsv"],
        }
    )
    matches = _match_nasser_to_tapseq(labels, nasser)
    assert set(matches["gene_symbol_upper"]) == {"GENE1"}
    attached, _ = attach_nasser_abc_contact(graph, matches)
    positive = attached.loc[attached.pair_id.eq("chr8:100-200|ENSG1")].iloc[0]
    nonmatch = attached.loc[attached.pair_id.eq("chr8:100-200|ENSG2")].iloc[0]
    assert bool(positive.abc_available)
    assert bool(positive.nasser_hic_contact_available)
    assert not bool(nonmatch.abc_available)


def test_encode_contact_attachment_uses_element_anchor_and_promoter_anchor() -> None:
    labels = _labels()
    graph = build_tapseq_candidate_graph(labels)
    contacts = pd.DataFrame(
        {
            "chrom1": ["chr8"],
            "start1": [90],
            "end1": [210],
            "chrom2": ["chr8"],
            "start2": [990],
            "end2": [1010],
            "score": [5.0],
            "source_file": ["loop.bedpe.gz"],
        }
    )
    promoters = pd.DataFrame(
        {
            "gene_symbol_upper": ["GENE1", "GENE2"],
            "gene_id": ["ENSG1", "ENSG2"],
            "promoter_chrom": ["chr8", "chr8"],
            "promoter_start": [950, 2000],
            "promoter_end": [1050, 2100],
            "target_gene_tss": [1000, 2050],
            "nasser_tss_contexts": ["K562-Roadmap", "K562-Roadmap"],
        }
    )
    matches = _match_encode_contacts_to_tapseq(labels, contacts, promoters)
    assert matches[["query_id", "gene_id"]].drop_duplicates().to_records(index=False).tolist() == [
        ("chr8:100-200", "ENSG1")
    ]
    attached, _ = attach_encode_contact(graph, matches)
    row = attached.loc[attached.pair_id.eq("chr8:100-200|ENSG1")].iloc[0]
    assert bool(row.encode_contact_available)
    assert int(row.encode_contact_file_count) == 1


def test_gate_keeps_re2g_missing_as_non_evidence() -> None:
    labels = _labels()
    graph = build_tapseq_candidate_graph(labels)
    graph.loc[graph.gene_id.eq("ENSG1"), "nasser_hic_contact_available"] = True
    graph.loc[graph.gene_id.eq("ENSG1"), "abc_available"] = True
    graph = finalize_support_flags(graph)
    graph = build_distance_strata(graph)
    manifest = _resource_manifest_frame([], [], engreitz_file=Path(__file__))
    decision = gate_tapseq_specific_graph(
        graph,
        V410TapseqSpecificGraphConfig(
            min_positive_pairs=1,
            min_assayed_nonhit_pairs=1,
            min_direct_supported_positive_pairs=1,
            min_direct_supported_nonhit_pairs=1,
            min_direct_supported_query_fraction=0.0,
            min_distal_direct_supported_positives=0,
            min_multigene_direct_supported_queries=0,
        ),
        manifest,
    )
    assert decision["re2g_source_status"] == "missing_real_encode_re2g_prediction_file"
    assert "real_encode_re2g_prediction_file_not_available" in decision["failure_reasons"]
    assert not bool(graph["re2g_available"].any())
