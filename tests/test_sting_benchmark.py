from __future__ import annotations

import json

import pandas as pd
import pytest

from rpfm.errors import SchemaError
from rpfm.domain import sting


def _label_registry() -> pd.DataFrame:
    return sting.validate_label_registry(
        pd.DataFrame(
            [
                {
                    "dataset": "synthetic",
                    "subdataset": "task1",
                    "query_id": "q1",
                    "query_type": "cCRE",
                    "chr": "1",
                    "start": 1000,
                    "end": 1100,
                    "variant_id": pd.NA,
                    "rsid": pd.NA,
                    "ref": pd.NA,
                    "alt": pd.NA,
                    "cCRE_id": "ccre1",
                    "locus_id": pd.NA,
                    "signal_id": pd.NA,
                    "genome_build": "GRCh38",
                    "cell_context": "erythroid",
                    "perturbation_unit": "CRISPRi_cCRE",
                    "readout_type": "scRNA",
                    "candidate_gene_symbol": "GENE1",
                    "candidate_gene_ensembl": "ENSG000001",
                    "candidate_gene_tss_chr": "1",
                    "candidate_gene_tss": 1200,
                    "distance_to_tss": 150,
                    "label_status": "positive",
                    "effect_direction": "down",
                    "effect_size": -1.0,
                    "p_value": 1e-6,
                    "fdr": 0.01,
                    "assayed_status": "assayed",
                    "evidence_level": "element_gene",
                    "usable_for_ranking": True,
                    "usable_for_abstention": False,
                    "usable_for_calibration": False,
                    "heldout_status": "untouched",
                    "notes": "",
                },
                {
                    "dataset": "synthetic",
                    "subdataset": "task1",
                    "query_id": "q1",
                    "query_type": "cCRE",
                    "chr": "1",
                    "start": 1000,
                    "end": 1100,
                    "variant_id": pd.NA,
                    "rsid": pd.NA,
                    "ref": pd.NA,
                    "alt": pd.NA,
                    "cCRE_id": "ccre1",
                    "locus_id": pd.NA,
                    "signal_id": pd.NA,
                    "genome_build": "GRCh38",
                    "cell_context": "erythroid",
                    "perturbation_unit": "CRISPRi_cCRE",
                    "readout_type": "scRNA",
                    "candidate_gene_symbol": "GENE2",
                    "candidate_gene_ensembl": "ENSG000002",
                    "candidate_gene_tss_chr": "1",
                    "candidate_gene_tss": 5000,
                    "distance_to_tss": 3950,
                    "label_status": "assayed_nonhit",
                    "effect_direction": "",
                    "effect_size": 0.0,
                    "p_value": 0.8,
                    "fdr": 0.9,
                    "assayed_status": "assayed",
                    "evidence_level": "element_gene",
                    "usable_for_ranking": True,
                    "usable_for_abstention": False,
                    "usable_for_calibration": False,
                    "heldout_status": "untouched",
                    "notes": "",
                },
            ]
        )
    )


def test_manifest_marks_raw_tar_as_manual_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sting,
        "fetch_supplement_index",
        lambda supplement_url=sting.DEFAULT_SUPPLEMENT_URL: [
            {"name": "GSE171452_GDO_barcodes.txt.gz", "url": "https://example/a.gz", "size_bytes": 2048},
            {"name": "GSE171452_RAW.tar", "url": "https://example/raw.tar", "size_bytes": 5_000_000_000},
        ],
    )
    manifest = sting.build_resource_manifest()
    raw = manifest.loc[manifest.resource_name.eq("GSE171452_RAW.tar")].iloc[0]
    small = manifest.loc[manifest.resource_name.eq("GSE171452_GDO_barcodes.txt.gz")].iloc[0]
    assert raw.download_status == "manual_only_large_raw_not_downloaded"
    assert small.download_status == "pending_download"
    pmc_table_3 = manifest.loc[
        manifest.resource_id.eq("NIHMS1931649_supplementary_table_3")
    ].iloc[0]
    assert pmc_table_3.source_type == "PMC_supplementary_file"
    assert pmc_table_3.contains_positive_labels == "true"
    assert pmc_table_3.contains_assayed_nonhits == "true"


def test_label_registry_rejects_invalid_label_status() -> None:
    frame = _label_registry()
    frame.loc[0, "label_status"] = "missing_is_negative"
    with pytest.raises(SchemaError):
        sting.validate_label_registry(frame)


def test_candidate_tiers_keep_distance_rescue_out_of_direct_denominator() -> None:
    labels = _label_registry()
    promoters = pd.DataFrame(
        [
            {"chrom": "1", "tss": 1200, "gene_id": "ENSG000001", "hgnc_symbol": "GENE1"},
            {"chrom": "1", "tss": 5000, "gene_id": "ENSG000002", "hgnc_symbol": "GENE2"},
            {"chrom": "1", "tss": 8000, "gene_id": "ENSG000003", "hgnc_symbol": "GENE3"},
        ]
    )
    candidates = sting.build_candidate_universe(labels, promoters, windows=(10_000,))
    direct = candidates.loc[candidates.candidate_tier.eq("direct_supported")]
    distance = candidates.loc[candidates.candidate_tier.eq("distance_rescue")]
    assert direct.empty
    assert not distance.empty
    assert set(distance.candidate_rank_by_distance) <= {1, 2, 3}
    assert candidates.loc[
        candidates.candidate_gene_ensembl.eq("ENSG000003"), "label_status"
    ].iloc[0] == "masked_unassayed"


def test_parse_morris_supplementary_table_3_and_assayed_candidate_fallback(tmp_path) -> None:
    workbook = tmp_path / "NIHMS1931649-supplement-Supplementary_table_3.xlsx"
    with pd.ExcelWriter(workbook) as writer:
        pd.DataFrame(
            [
                {
                    "Library": "v2",
                    "SNP": "1:100_A_G",
                    "SNP Coordinates (hg19)": "1:100",
                    "Top GWAS fine-mapped": "PLT",
                    "Population": "EA",
                    "PIP": 0.9,
                    "All GWAS fine-mapped": "PLT",
                    "n GWAS fine-mapped": 1,
                    "RBC GWAS": 0,
                    "WBC GWAS": 0,
                    "Platelet GWAS": 1,
                    "Functional Score": 7,
                    "Gene": "GENE1",
                    "HGNC Symbol": "GENE1",
                    "Ensembl ID": "ENSG000001.1",
                    "TSS Distance": 1000,
                    "eQTL": 1,
                    "TWAS": 0,
                    "HiChIP": 1,
                    "gRNAs": "SNP-1-1__SNP-1-2",
                    "Z-score": -5.0,
                    "Skew fit p-value": 1e-5,
                    "Cells bearing gRNAs": 100,
                    "Log2 fold-change": -1.0,
                    "Q-value (1 Mb)": 0.01,
                    "Q-value (500 kb)": 0.01,
                    "Q-value (100 kb)": 0.01,
                },
                {
                    "Library": "v2",
                    "SNP": "1:100_A_G",
                    "SNP Coordinates (hg19)": "1:100",
                    "Top GWAS fine-mapped": "PLT",
                    "Population": "EA",
                    "PIP": 0.9,
                    "All GWAS fine-mapped": "PLT",
                    "n GWAS fine-mapped": 1,
                    "RBC GWAS": 0,
                    "WBC GWAS": 0,
                    "Platelet GWAS": 1,
                    "Functional Score": 7,
                    "Gene": "GENE2",
                    "HGNC Symbol": "GENE2",
                    "Ensembl ID": "ENSG000002",
                    "TSS Distance": 10000,
                    "eQTL": 0,
                    "TWAS": 0,
                    "HiChIP": 0,
                    "gRNAs": "SNP-1-1__SNP-1-2",
                    "Z-score": 0.2,
                    "Skew fit p-value": 0.6,
                    "Cells bearing gRNAs": 100,
                    "Log2 fold-change": 0.01,
                    "Q-value (1 Mb)": 0.8,
                    "Q-value (500 kb)": 0.8,
                    "Q-value (100 kb)": 0.8,
                },
            ]
        ).to_excel(writer, sheet_name="Table S3F", startrow=2, index=False)
        pd.DataFrame(
            [
                {
                    "SNP": "2:200_C_T",
                    "GWAS": "WBC",
                    "Population": "EA",
                    "PIP": 0.8,
                    "Gene": "CTRL1",
                    "gRNAs": "SNP-2-1",
                    "Z-score": 0.1,
                    "Skew test P-value": 0.5,
                    "Cells with gRNAs": 80,
                    "Log2 Fold Change": 0.0,
                    "Q-value (1 Mb)": 0.9,
                    "Q-value (500 kb)": 0.9,
                    "Q-value (100 kb)": 0.9,
                }
            ]
        ).to_excel(writer, sheet_name="Table S3G", startrow=2, index=False)
        pd.DataFrame(
            [
                {
                    "Gene": "BEE1",
                    "gRNA": "SNP-3-1",
                    "UMI Threshold (Adaptive)": 1,
                    "Z-score": 3.0,
                    "Skew fit test p-value": 0.001,
                    "Cells with gRNAs": 50,
                    "Log2 Fold Change": 0.5,
                    "SNP": "3:300_G_A",
                    "SNP Coordinates (hg19)": "3:300",
                    "Reference Allele (hg19)": "G",
                    "Alternate Allele (hg19)": "A",
                    "K562 Genotype": "0/1",
                }
            ]
        ).to_excel(writer, sheet_name="Table S3K", startrow=2, index=False)
        pd.DataFrame(
            [
                {
                    "Gene": "BEE1",
                    "gRNAs": "SNP-3-1",
                    "Z-score": 3.0,
                    "Skew fit test p-value": 0.001,
                    "Cells with gRNAs": 50,
                    "Log2 Fold Change": 0.5,
                    "Q-value": 0.02,
                }
            ]
        ).to_excel(writer, sheet_name="Table S3M", startrow=2, index=False)
    labels = sting.parse_label_tables([workbook])
    assert labels.label_status.value_counts().to_dict() == {
        "positive": 2,
        "assayed_nonhit": 2,
    }
    assert labels.evidence_level.isin(["element_gene", "variant_gene"]).all()
    candidates = sting.build_candidate_universe_from_assayed_pairs(labels)
    assert set(candidates.query_id) == set(labels.loc[labels.subdataset.str.contains("S3F"), "query_id"])
    assert not candidates.candidate_tier.eq("direct_supported").any()
    assert candidates.label_status.isin(["positive", "assayed_nonhit"]).all()


def test_ambiguous_gene_symbols_are_flagged(tmp_path) -> None:
    labels = _label_registry()
    labels.loc[0, "candidate_gene_ensembl"] = pd.NA
    labels.loc[0, "candidate_gene_symbol"] = "AMBIG"
    monkey_symbol = {"GENE2": "ENSG000002"}
    monkey_conflicts = {"AMBIG": ("ENSG000010", "ENSG000011")}
    fake_gtf = tmp_path / "fake.gtf"
    fake_gtf.write_text("", encoding="utf-8")
    original = sting.gencode_gene_map
    try:
        sting.gencode_gene_map = lambda path: (monkey_symbol, monkey_conflicts)  # type: ignore[assignment]
        mapped, gene_qc, _ = sting.harmonize_coordinates_and_genes(
            labels, gencode_gtf=fake_gtf
        )
    finally:
        sting.gencode_gene_map = original  # type: ignore[assignment]
    assert gene_qc.loc[0, "mapping_status"] == "ambiguous_symbol"
    assert pd.isna(mapped.loc[0, "candidate_gene_ensembl"])


def test_gate_decision_go_partial_and_no_go() -> None:
    labels = pd.concat([_label_registry()] * 200, ignore_index=True)
    labels.loc[:39, "label_status"] = "positive"
    labels.loc[40:, "label_status"] = "assayed_nonhit"
    candidates = pd.DataFrame({"query_id": labels.query_id, "candidate_window_bp": 1_000_000})
    baselines = pd.DataFrame(
        {
            "inverse_distance": [0.1] * len(candidates),
            "ABC": [0.2] * len(candidates),
        }
    )
    go = sting.gate_benchmark_readiness(labels, candidates, baselines)
    assert go["task1_cCRE_gene_ranking"] == "GO"
    assert go["overall_decision"] == "PARTIAL_GO"

    no_abc = baselines.copy()
    no_abc["ABC"] = pd.NA
    no_go = sting.gate_benchmark_readiness(labels, candidates, no_abc)
    assert no_go["overall_decision"] == "NO_GO"
    assert "ABC_baseline_unavailable" in no_go["main_failure_reasons"]

    empty = sting.gate_benchmark_readiness(
        sting.empty_label_registry(),
        pd.DataFrame(columns=sting.CANDIDATE_COLUMNS),
        pd.DataFrame(columns=sting.BASELINE_COLUMNS),
    )
    assert empty["overall_decision"] == "NO_GO"


def test_attach_nasser_abc_baseline_requires_overlap_and_gene_match(tmp_path) -> None:
    candidates = pd.DataFrame(
        [
            {
                "dataset": "synthetic",
                "subdataset": "task",
                "query_id": "q1",
                "candidate_window_bp": 1_000_000,
                "candidate_gene_ensembl": "ENSG000001",
                "candidate_gene_symbol": "GENE1",
                "candidate_gene_tss_chr": "1",
                "candidate_gene_tss": 1000,
                "distance_to_tss": 0,
                "abs_distance_to_tss": 0,
                "candidate_rank_by_distance": 1,
                "label_status": "positive",
                "assayed_status": "assayed",
                "candidate_tier": "promoter_tss_rescue",
                "tier_reason": "",
                "usable_for_ranking": True,
                "usable_for_abstention": True,
                "usable_for_calibration": False,
                "heldout_status": "untouched",
                "notes": "",
            },
            {
                "dataset": "synthetic",
                "subdataset": "task",
                "query_id": "q1",
                "candidate_window_bp": 1_000_000,
                "candidate_gene_ensembl": "ENSG000002",
                "candidate_gene_symbol": "GENE2",
                "candidate_gene_tss_chr": "1",
                "candidate_gene_tss": 11000,
                "distance_to_tss": 10000,
                "abs_distance_to_tss": 10000,
                "candidate_rank_by_distance": 2,
                "label_status": "assayed_nonhit",
                "assayed_status": "assayed",
                "candidate_tier": "distance_rescue",
                "tier_reason": "",
                "usable_for_ranking": True,
                "usable_for_abstention": True,
                "usable_for_calibration": False,
                "heldout_status": "untouched",
                "notes": "",
            },
        ],
        columns=sting.CANDIDATE_COLUMNS,
    )
    baselines = sting.attach_baselines(candidates)
    liftover_qc = tmp_path / "liftover_qc.tsv"
    pd.DataFrame(
        [{"query_id": "q1", "source_chr": "1", "source_start": 101}]
    ).to_csv(liftover_qc, sep="\t", index=False)
    abc_file = tmp_path / "EnhancerPredictionsFull.txt"
    pd.DataFrame(
        [
            {
                "chr": "chr1",
                "start": 100,
                "end": 120,
                "TargetGene": "GENE1",
                "ABC.Score": 0.42,
                "CellType": "K562-Roadmap",
            },
            {
                "chr": "chr1",
                "start": 100,
                "end": 120,
                "TargetGene": "OTHER",
                "ABC.Score": 0.99,
                "CellType": "K562-Roadmap",
            },
        ]
    ).to_csv(abc_file, sep="\t", index=False)
    manifest = tmp_path / "download_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "biosample": "K562-Roadmap",
                        "path": str(abc_file),
                        "sha256": "synthetic",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    attached, audit = sting.attach_nasser_abc_baseline(
        baselines,
        candidates,
        liftover_qc_path=liftover_qc,
        abc_manifest_path=manifest,
        biosamples=["K562-Roadmap"],
    )
    assert audit["status"] == "attached"
    assert audit["abc_nonmissing_pairs"] == 1
    assert attached.loc[attached.candidate_gene_ensembl.eq("ENSG000001"), "ABC"].iloc[0] == 0.42
    assert pd.isna(attached.loc[attached.candidate_gene_ensembl.eq("ENSG000002"), "ABC"].iloc[0])
    updated = sting.update_candidate_tiers_from_baselines(candidates, attached)
    assert updated.loc[
        updated.candidate_gene_ensembl.eq("ENSG000001"), "candidate_tier"
    ].iloc[0] == "direct_supported"
    assert updated.loc[
        updated.candidate_gene_ensembl.eq("ENSG000002"), "candidate_tier"
    ].iloc[0] == "unsupported_or_unassayed"


def _evaluation_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for query_id, positive_gene, nonhit_gene, unsupported_gene in [
        ("q1", "ENSG000001", "ENSG000002", "ENSG000003"),
        ("q2", "ENSG000004", "ENSG000005", "ENSG000006"),
    ]:
        for gene, symbol, label, tier, distance, rank, abc in [
            (positive_gene, f"{positive_gene}_SYM", "positive", "direct_supported", 10_000, 3, 0.9),
            (nonhit_gene, f"{nonhit_gene}_SYM", "assayed_nonhit", "direct_supported", 100, 1, 0.1),
            (
                unsupported_gene,
                f"{unsupported_gene}_SYM",
                "assayed_nonhit",
                "unsupported_or_unassayed",
                1_000,
                2,
                pd.NA,
            ),
        ]:
            rows.append(
                {
                    "dataset": "synthetic",
                    "subdataset": "sting_eval",
                    "query_id": query_id,
                    "candidate_window_bp": 1_000_000,
                    "candidate_gene_ensembl": gene,
                    "candidate_gene_symbol": symbol,
                    "candidate_gene_tss_chr": "1",
                    "candidate_gene_tss": 1_000_000,
                    "distance_to_tss": distance,
                    "abs_distance_to_tss": distance,
                    "candidate_rank_by_distance": rank,
                    "label_status": label,
                    "assayed_status": "assayed",
                    "candidate_tier": tier,
                    "tier_reason": "synthetic",
                    "usable_for_ranking": True,
                    "usable_for_abstention": True,
                    "usable_for_calibration": False,
                    "heldout_status": "untouched",
                    "notes": "",
                    "_abc": abc,
                }
            )
    candidates = pd.DataFrame(rows)
    abc = candidates.pop("_abc")
    candidates = candidates.loc[:, sting.CANDIDATE_COLUMNS]
    baselines = sting.attach_baselines(candidates)
    baselines["ABC"] = abc.to_numpy()
    baselines["baseline_availability_notes"] = "synthetic ABC overlap"
    return candidates, baselines.loc[:, sting.BASELINE_COLUMNS]


def test_score_frozen_sting_methods_preserves_missing_abc_policy() -> None:
    candidates, baselines = _evaluation_fixture()
    scored = sting.score_frozen_sting_methods(candidates, baselines)
    unsupported = scored.loc[scored.candidate_tier.eq("unsupported_or_unassayed")]
    assert unsupported.abc_score.isna().all()
    assert {"distance_probability", "ABC_probability", "tiered_direct_probability"}.issubset(
        scored.columns
    )
    metrics = sting._metric_rows(scored)
    assert set(metrics.method).issuperset(
        {"distance", "ABC", "tiered_direct", "gene_degree_control", "assay_depth_control"}
    )
    assert metrics.loc[
        metrics.subset.eq("assayed_abc_overlap") & metrics.method.eq("ABC"), "pair_count"
    ].iloc[0] == 4


def test_run_frozen_sting_evaluation_emits_nonclaiming_outputs(tmp_path) -> None:
    candidates, baselines = _evaluation_fixture()
    output = tmp_path / "sting_benchmark"
    (output / "qc").mkdir(parents=True)
    required_text = {
        "README.md": "synthetic scaffold\n",
        "provenance.json": "{}\n",
        "data_manifest.tsv": "resource_id\nsynthetic\n",
        "label_registry_sting.tsv": "query_id\nq1\n",
        "sting_benchmark_readiness_report.md": "# report\n",
        "sting_benchmark_gate_decision.json": "{}\n",
        "qc/gene_id_mapping_qc.tsv": "query_id\nq1\n",
        "qc/liftover_qc.tsv": "query_id\nq1\n",
    }
    for relative, text in required_text.items():
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    pd.DataFrame({"query_id": ["q1"]}).to_parquet(output / "label_registry_sting.parquet")
    pd.DataFrame({"query_id": ["q1"]}).to_parquet(output / "sting_queries.parquet")
    candidates.to_parquet(output / "sting_candidate_pairs.parquet", index=False)
    pd.DataFrame({"query_count": [2]}).to_parquet(
        output / "sting_candidate_universe_metrics.parquet", index=False
    )
    baselines.to_parquet(output / "sting_baseline_scores.parquet", index=False)

    decision = sting.run_frozen_sting_evaluation(
        output,
        bootstrap_replicates=20,
        seed=7,
        freeze_id="synthetic_freeze",
    )

    assert decision["claim_boundary"]["no_training"] is True
    assert decision["claim_boundary"]["no_paper_performance_claim"] is True
    assert decision["global_softmax_comparator_status"] == "not_evaluated_no_training_by_design"
    for name in [
        "sting_benchmark_freeze_manifest.json",
        "sting_evaluation_preregistration.md",
        "sting_evaluation_scores.parquet",
        "sting_evaluation_metric_by_method.parquet",
        "sting_evaluation_grouped_bootstrap.parquet",
        "sting_evaluation_stop_go_decision.json",
        "sting_evaluation_report.md",
    ]:
        assert (output / name).exists()
