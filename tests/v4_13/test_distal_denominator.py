from __future__ import annotations

from pathlib import Path

import pandas as pd

from rpfm.domain.v4_13.distal_denominator import (
    V413DistalDenominatorConfig,
    _attach_distance_flags,
    _standardize_registry,
    build_download_plan,
    build_gate_decision,
    parse_engreitz_file,
    parse_gasperini_file,
    summarize_sources,
)


def test_engreitz_parser_keeps_invalid_connections_out_of_nonhits(tmp_path: Path) -> None:
    path = tmp_path / "engreitz.tsv.gz"
    frame = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1"],
            "chromStart": [100, 300, 500],
            "chromEnd": [200, 400, 600],
            "name": ["a", "b", "c"],
            "EffectSize": [0.5, 0.0, 0.0],
            "measuredGeneSymbol": ["G1", "G2", "G3"],
            "measuredGeneEnsemblId": ["ENSG1.1", "ENSG2", "ENSG3"],
            "Significant": [True, False, False],
            "ValidConnection": [True, True, False],
            "Regulated": [False, False, False],
            "distanceToTSS": [60_000, 70_000, 80_000],
            "pValueAdjusted": [0.01, 0.9, 0.9],
            "CellType": ["K562", "K562", "K562"],
        }
    )
    frame.to_csv(path, sep="\t", index=False, compression="gzip")

    parsed = parse_engreitz_file(
        path,
        dataset_id="engreitz_test",
        leakage_role="external_heldout_denominator_candidate",
    )

    assert parsed["label_status"].tolist() == ["positive", "assayed_nonhit", "unusable"]
    assert parsed.loc[0, "gene_id"] == "ENSG1"
    assert parsed["distal_ge_50kb"].tolist() == [True, True, True]


def test_gasperini_parser_marks_missing_adjusted_p_as_ambiguous(tmp_path: Path) -> None:
    path = tmp_path / "gasperini.txt.gz"
    frame = pd.DataFrame(
        {
            "pairs4merge": ["p1", "p2", "p3"],
            "beta": [-0.3, 0.0, 0.1],
            "pvalue.raw": [0.001, 0.5, 0.2],
            "pvalue.empirical.adjusted": ["0.01", "0.80", "not_applicable"],
            "ENSG": ["ENSG1", "ENSG2", "ENSG3"],
            "gene_short_name": ["G1", "G2", "G3"],
            "gRNA_group": ["e1", "e2", "e3"],
            "target_site.chr": ["chr1", "chr1", "chr1"],
            "target_site.start": [100, 300, 500],
            "target_site.stop": [200, 400, 600],
            "target_gene.chr": ["chr1", "chr1", "chr1"],
            "target_gene.start": [100_000, 100_000, 100_000],
            "target_gene.stop": [100_001, 100_001, 100_001],
            "strand": ["+", "+", "+"],
            "site_type": ["enhancer", "enhancer", "enhancer"],
            "outlier_gene": [False, False, False],
        }
    )
    frame.to_csv(path, sep="\t", index=False, compression="gzip")

    parsed = parse_gasperini_file(path, leakage_role="external_perturbseq_denominator_candidate")

    assert parsed["label_status"].tolist() == ["positive", "assayed_nonhit", "ambiguous"]
    assert "missing_adjusted_p_not_used_as_nonhit" in parsed.loc[2, "reason_codes"]


def _registry_for_gate() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "dataset_id": ["heldout"] * 4,
            "source_file": ["x"] * 4,
            "assay_context": ["K562"] * 4,
            "leakage_role": ["external_heldout_denominator_candidate"] * 4,
            "evidence_level": ["element_gene"] * 4,
            "coordinate_build": ["GRCh38"] * 4,
            "query_id": ["q1", "q2", "q3", "q4"],
            "pair_id": ["q1|g1", "q2|g2", "q3|g3", "q4|g4"],
            "element_id": ["q1", "q2", "q3", "q4"],
            "chrom": ["chr1"] * 4,
            "start": [1, 2, 3, 4],
            "end": [2, 3, 4, 5],
            "gene_id": ["g1", "g2", "g3", "g4"],
            "gene_id_type": ["ensembl_versionless"] * 4,
            "gene_symbol": ["G1", "G2", "G3", "G4"],
            "label_status": ["positive", "positive", "assayed_nonhit", "assayed_nonhit"],
            "effect_size": [1, 1, 0, 0],
            "p_value": [0.01, 0.01, 0.9, 0.9],
            "q_value": [0.01, 0.01, 0.9, 0.9],
            "valid_connection": [True] * 4,
            "distance_to_tss": [60_000, 70_000, 80_000, 90_000],
            "reason_codes": ["synthetic"] * 4,
        }
    )
    return _standardize_registry(_attach_distance_flags(frame))


def test_gate_pass_suppresses_download_branch() -> None:
    registry = _registry_for_gate()
    summary = summarize_sources(registry, pd.DataFrame())
    decision = build_gate_decision(
        registry,
        summary,
        config=V413DistalDenominatorConfig(
            min_distal_positive_pairs=2,
            min_distal_assayed_nonhit_pairs=2,
            min_distal_query_count=4,
        ),
    )
    plan = build_download_plan(str(decision["overall_decision"]))

    assert decision["overall_decision"] == "LOCAL_DISTAL_DENOMINATOR_PASS_NO_NEW_DOWNLOAD"
    assert decision["download_new_data_required"] is False
    assert plan.loc[0, "download_action"] == "not_needed"


def test_gate_fail_emits_discovery_plan_not_large_download() -> None:
    registry = _registry_for_gate().iloc[:1].copy()
    summary = summarize_sources(registry, pd.DataFrame())
    decision = build_gate_decision(
        registry,
        summary,
        config=V413DistalDenominatorConfig(
            min_distal_positive_pairs=2,
            min_distal_assayed_nonhit_pairs=2,
            min_distal_query_count=4,
        ),
    )
    plan = build_download_plan(str(decision["overall_decision"]))

    assert decision["download_new_data_required"] is True
    assert "exact_file_discovery" in plan.loc[0, "download_action"]
    assert "manual_only_not_downloaded" in set(plan["download_action"])
