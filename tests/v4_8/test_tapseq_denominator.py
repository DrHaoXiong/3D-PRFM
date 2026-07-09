from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd

from rpfm.domain.v4_8.tapseq_denominator import (
    V48TapseqDenominatorConfig,
    _build_label_registry,
    _build_observed_enhancer_registry,
    _build_target_genes,
    _decision,
    run_v4_8_tapseq_denominator_reconstruction,
)


def _write_gtf(path: Path, chrom: str, genes: list[tuple[str, str]]) -> None:
    lines = []
    for index, (gene_id, symbol) in enumerate(genes, start=1):
        lines.append(
            f"{chrom}\tsource\texon\t{100 * index}\t{100 * index + 10}\t.\t+\t.\t"
            f"gene_id {gene_id}; gene_name {symbol};\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def _make_fixture(root: Path) -> tuple[Path, Path, Path]:
    v47_output = root / "v47_out"
    raw = root / "raw"
    status = raw / "tapseq_2020_gse135497" / "geo_status"
    github = raw / "tapseq_2020_gse135497" / "github" / "meta_data"
    target = github / "target_gene_panels"
    v47_output.mkdir(parents=True)
    status.mkdir(parents=True)
    target.mkdir(parents=True)
    payload = {
        "chr8_library": [
            ["Coordinates (hg19)", "Protospacer sequence"],
            ["chr8:10-20", "AAAA"],
            ["chr8:30-40", "CCCC"],
        ],
        "chr11_library": [
            ["Coordinates (hg19)", "Protospacer sequence"],
            ["chr11:50-60", "GGGG"],
        ],
        "significant_pairs": [
            ["Enhancer (hg19 coordinates)", "Gene", "FDR", "Note"],
            ["chr8:10-20", "GENE1", 0.01, ""],
            ["chr11:50-60", "GENE3", 0.02, ""],
            ["chr8:999-1000", "CTRL", 0.01, "control enhancer"],
        ],
    }
    (v47_output / "tapseq_extracted_supplement.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    with gzip.open(status / "GSM1_TASC_SCREEN_chr8_sample1.pertStatus.csv.gz", "wt") as handle:
        handle.write(",cell1,cell2\nvec1,1,0\nvec2,0,0\n")
    with gzip.open(status / "GSM2_TASC_SCREEN_chr11_sample1.pertStatus.csv.gz", "wt") as handle:
        handle.write(",cell1\nvec3,1\n")
    pd.DataFrame({"VECTOR": ["vec1", "vec2"], "TARGET": ["chr8:10-20", "chr8:30-40"]}).to_csv(
        github / "vector_targets_chr8_screen.csv",
        index=False,
    )
    pd.DataFrame({"VECTOR": ["vec3"], "TARGET": ["chr11:50-60"]}).to_csv(
        github / "vector_targets_chr11_screen.csv",
        index=False,
    )
    _write_gtf(target / "target_genes_chr8_screen.gtf", "8", [("ENSG1", "GENE1"), ("ENSG2", "GENE2")])
    _write_gtf(target / "target_genes_chr11_screen.gtf", "11", [("ENSG3", "GENE3")])
    (github / "enhancers_chr8_screen.bed").write_text(
        "chr8\t100\t110\tchr8:10-20\t0\t.\n"
        "chr8\t300\t310\tchr8:30-40\t0\t.\n",
        encoding="utf-8",
    )
    (github / "enhancers_chr11_screen.bed").write_text(
        "chr11\t500\t510\tchr11:50-60\t0\t.\n",
        encoding="utf-8",
    )
    candidate = pd.DataFrame(
        {
            "pair_id": ["chr8:100-110|ENSG1", "chr8:100-110|ENSG2"],
            "query_id": ["chr8:100-110", "chr8:100-110"],
            "gene_id": ["ENSG1", "ENSG2"],
            "contact_available": [True, False],
            "variant_effect_available": [False, False],
            "abc_available": [False, True],
            "re2g_available": [False, False],
        }
    )
    candidate_path = root / "candidate.parquet"
    candidate.to_parquet(candidate_path, index=False)
    return v47_output, raw, candidate_path


def test_tapseq_denominator_excludes_unobserved_enhancers(tmp_path: Path) -> None:
    v47_output, raw, _candidate_path = _make_fixture(tmp_path)
    paths = {
        "supplement": v47_output / "tapseq_extracted_supplement.json",
        "status_root": raw / "tapseq_2020_gse135497" / "geo_status",
        "chr8_vector_targets": raw
        / "tapseq_2020_gse135497"
        / "github"
        / "meta_data"
        / "vector_targets_chr8_screen.csv",
        "chr11_vector_targets": raw
        / "tapseq_2020_gse135497"
        / "github"
        / "meta_data"
        / "vector_targets_chr11_screen.csv",
        "chr8_target_gtf": raw
        / "tapseq_2020_gse135497"
        / "github"
        / "meta_data"
        / "target_gene_panels"
        / "target_genes_chr8_screen.gtf",
        "chr11_target_gtf": raw
        / "tapseq_2020_gse135497"
        / "github"
        / "meta_data"
        / "target_gene_panels"
        / "target_genes_chr11_screen.gtf",
        "chr8_bed": raw
        / "tapseq_2020_gse135497"
        / "github"
        / "meta_data"
        / "enhancers_chr8_screen.bed",
        "chr11_bed": raw
        / "tapseq_2020_gse135497"
        / "github"
        / "meta_data"
        / "enhancers_chr11_screen.bed",
    }
    payload = json.loads(paths["supplement"].read_text())
    enhancers, enhancer_audit = _build_observed_enhancer_registry(payload, paths)
    assert enhancer_audit["library_enhancer_count"] == 3
    assert enhancer_audit["observed_enhancer_count"] == 2
    target_genes = _build_target_genes(paths)
    labels, queries, audit = _build_label_registry(enhancers, target_genes, payload)
    assert labels.query_id.nunique() == 2
    assert "chr8:300-310" not in set(labels.query_id)
    assert audit["official_screen_positive_pair_count"] == 2
    assert audit["assayed_nonhit_pair_count"] == 1
    assert int(queries.candidate_gene_count.max()) == 2


def test_overlap_and_decision_capture_direct_supported_counts(tmp_path: Path) -> None:
    v47_output, raw, candidate_path = _make_fixture(tmp_path)
    decision = run_v4_8_tapseq_denominator_reconstruction(
        V48TapseqDenominatorConfig(
            v47_output_dir=v47_output,
            v47_raw_dir=raw,
            candidate_universe=candidate_path,
            output_dir=tmp_path / "out",
            min_positive_pairs=1,
            min_assayed_nonhit_pairs=1,
            min_direct_supported_positive_pairs=1,
            min_direct_supported_nonhit_pairs=1,
            min_direct_supported_query_fraction=0.1,
            min_multi_gene_direct_supported_queries=1,
        ),
        command=["pytest"],
    )
    assert decision["denominator_gate"] == "PASS"
    assert decision["direct_supported_positive_pair_count"] == 1
    assert decision["direct_supported_nonhit_pair_count"] == 0
    assert decision["direct_supported_identifiability_gate"] == "FAIL"
    assert (tmp_path / "out" / "v4_8_tapseq_label_registry.parquet").exists()


def test_decision_can_pass_on_synthetic_direct_supported_fixture(tmp_path: Path) -> None:
    v47_output, raw, candidate_path = _make_fixture(tmp_path)
    config = V48TapseqDenominatorConfig(
        v47_output_dir=v47_output,
        v47_raw_dir=raw,
        candidate_universe=candidate_path,
        output_dir=tmp_path / "unused",
        min_positive_pairs=1,
        min_assayed_nonhit_pairs=1,
        min_direct_supported_positive_pairs=1,
        min_direct_supported_nonhit_pairs=1,
        min_direct_supported_query_fraction=0.1,
        min_multi_gene_direct_supported_queries=1,
    )
    summary = pd.DataFrame(
        [
            {
                "metric_group": "denominator",
                "query_count": 2,
                "pair_count": 3,
                "positive_pair_count": 2,
                "assayed_nonhit_pair_count": 1,
                "multi_gene_query_count": 1,
                "median_candidate_genes_per_query": 1.5,
                "direct_supported_positive_pair_count": 0,
                "direct_supported_nonhit_pair_count": 0,
                "direct_supported_query_fraction": 0.0,
                "multi_gene_direct_supported_query_count": 0,
            },
            {
                "metric_group": "overlap_with_current_candidate_universe",
                "query_count": 1,
                "pair_count": 2,
                "positive_pair_count": 1,
                "assayed_nonhit_pair_count": 1,
                "multi_gene_query_count": 1,
                "median_candidate_genes_per_query": 2,
                "direct_supported_positive_pair_count": 1,
                "direct_supported_nonhit_pair_count": 1,
                "direct_supported_query_fraction": 0.5,
                "multi_gene_direct_supported_query_count": 1,
                "abc_or_re2g_pair_count": 0,
                "any_supported_pair_count": 2,
            },
        ]
    )
    decision = _decision(
        config,
        {"excluded_noncontrol_positive_pair_count": 0, "observed_enhancer_count": 2},
        summary,
    )
    assert decision["direct_supported_identifiability_gate"] == "PASS"
