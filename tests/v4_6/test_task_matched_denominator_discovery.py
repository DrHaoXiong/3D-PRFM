from __future__ import annotations

from pathlib import Path

import pandas as pd

from rpfm.domain.v4_6.task_matched_denominator_discovery import (
    V46TaskMatchedDiscoveryConfig,
    _candidate_sources,
    _classify_file_candidate,
    _discover_files_for_source,
    _ncbi_ftp_size_map,
    _overall_decision,
    _source_decisions,
    run_v4_6_task_matched_denominator_discovery,
)


def test_gasperini_ftp_pair_tables_are_detected() -> None:
    source = next(
        row
        for row in _candidate_sources()
        if row["source_id"] == "gasperini_2019_crispri_perturbseq_gse120861"
    )
    probe = {
        "probe_status": "OK",
        "body_preview": (
            '<a href="GSE120861_gene_gRNAgroup_pair_table.at_scale.txt.gz">'
            "GSE120861_gene_gRNAgroup_pair_table.at_scale.txt.gz</a>"
        ),
    }
    files = _discover_files_for_source(source, probe)
    assert len(files) == 1
    assert files[0]["is_processed_pair_table_candidate"] is True


def test_ncbi_ftp_sizes_are_parsed() -> None:
    body = (
        '<a href="GSE120861_all_deg_results.at_scale.txt.gz">'
        "GSE120861_all_deg_results.at_scale.txt.gz</a> 2019-04-03 19:27   36M"
    )
    sizes = _ncbi_ftp_size_map(body)
    assert sizes["GSE120861_all_deg_results.at_scale.txt.gz"] == 36 * 1024 * 1024


def test_sting_raw_tar_is_not_promoted_to_pair_table() -> None:
    source = next(
        row
        for row in _candidate_sources()
        if row["source_id"] == "morris_2023_sting_beesting_gse171452"
    )
    probe = {
        "probe_status": "OK",
        "body_preview": '<a href="GSE171452_RAW.tar">GSE171452_RAW.tar</a>',
    }
    files = _discover_files_for_source(source, probe)
    assert files[0]["is_large_raw_or_matrix"] is True
    assert files[0]["is_processed_pair_table_candidate"] is False


def test_mpra_is_excluded_as_primary_truth_denominator() -> None:
    sources = pd.DataFrame(
        [
            row
            for row in _candidate_sources()
            if row["source_id"] == "mpra_mpravardb_variant_effect_only"
        ]
    )
    files = pd.DataFrame(
        {
            "source_id": ["mpra_mpravardb_variant_effect_only"],
            "is_processed_pair_table_candidate": [True],
            "is_large_raw_or_matrix": [False],
            "file_size_bytes": [100],
            "file_name": ["mpravardb.bb"],
            "direct_download_url": ["https://example.test/mpravardb.bb"],
            "file_url": ["https://example.test/mpravardb.bb"],
        }
    )
    decisions, _recommendations = _source_decisions(
        sources,
        files,
        max_auto_download_bytes=1_000_000,
    )
    assert decisions.loc[0, "v4_6_source_decision"] == "EXCLUDE_AS_PRIMARY_TRUTH_DENOMINATOR"
    assert bool(decisions.loc[0, "primary_truth_denominator_allowed"]) is False


def test_ready_limited_sources_drive_partial_go() -> None:
    decisions = pd.DataFrame(
        {
            "source_id": ["known"],
            "v4_6_source_decision": ["READY_WITH_LEAKAGE_OR_PROVENANCE_LIMITATIONS"],
        }
    )
    decision = _overall_decision(decisions)
    assert (
        decision["overall_decision"]
        == "PARTIAL_GO_FREEZE_KNOWN_DENOMINATORS_NEW_HELDOUT_STILL_NEEDED"
    )
    assert decision["training_allowed_now"] is True
    assert decision["clean_external_heldout_ready"] is False


def test_classify_github_benchmark_as_processed_pair_candidate() -> None:
    out = _classify_file_candidate(
        "engreitz_crispr_comparison_encode_re2g_benchmark",
        "EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz",
    )
    assert out["is_processed_pair_table_candidate"] is True


def test_tapseq_filelist_is_not_direct_pair_denominator() -> None:
    out = _classify_file_candidate(
        "schraivogel_2020_tapseq_gse135497",
        "filelist.txt",
    )
    assert out["is_processed_pair_table_candidate"] is False


def test_v46_run_without_network_writes_required_outputs(tmp_path: Path) -> None:
    output = tmp_path / "v46"
    decision = run_v4_6_task_matched_denominator_discovery(
        V46TaskMatchedDiscoveryConfig(output_dir=output, network_probe=False),
        command=["pytest"],
    )
    assert decision["overall_decision"] == "PARTIAL_GO_MANUAL_RESCUE_REQUIRED"
    for name in [
        "v4_6_candidate_source_manifest.tsv",
        "v4_6_url_probe_results.tsv",
        "v4_6_processed_file_candidates.tsv",
        "v4_6_minimal_download_recommendations.tsv",
        "v4_6_task_matched_denominator_decision.json",
        "v4_6_task_matched_denominator_discovery_report.md",
        "provenance.json",
        "v4_6_freeze_manifest.json",
    ]:
        assert (output / name).exists()
