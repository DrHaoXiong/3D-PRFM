from __future__ import annotations

import pandas as pd

from rpfm.domain.v4_11.re2g_contact_file_rescue import (
    V411Re2GContactRescueConfig,
    build_download_budget,
    build_readiness_decision,
    classify_file_manifest,
)


def _file_manifest() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source": "ENCODE",
                "resource_family": "annotations",
                "dataset_accession": "ENCSR171UQE",
                "file_accession": "ENCFFPRIMARY",
                "file_format": "bed",
                "output_type": "thresholded element gene links",
                "assembly": "GRCh38",
                "status": "released",
                "file_size_bytes": 3_000_000,
                "download_url": "https://example.org/primary.bed.gz",
            },
            {
                "source": "ENCODE",
                "resource_family": "annotations",
                "dataset_accession": "ENCSR171UQE",
                "file_accession": "ENCFFFULL",
                "file_format": "bed",
                "output_type": "element gene links",
                "assembly": "GRCh38",
                "status": "released",
                "file_size_bytes": 400_000_000,
                "download_url": "https://example.org/full.bed.gz",
            },
            {
                "source": "ENCODE",
                "resource_family": "experiments",
                "dataset_accession": "ENCSR479XDG",
                "file_accession": "ENCFFLOOP",
                "file_format": "bedpe",
                "output_type": "loops",
                "assembly": "GRCh38",
                "status": "released",
                "file_size_bytes": 2_000_000,
                "download_url": "https://example.org/loop.bedpe.gz",
            },
            {
                "source": "ENCODE",
                "resource_family": "experiments",
                "dataset_accession": "ENCSR479XDG",
                "file_accession": "ENCFFRAW",
                "file_format": "bam",
                "output_type": "alignments",
                "assembly": "GRCh38",
                "status": "released",
                "file_size_bytes": 200_000_000_000,
                "download_url": "https://example.org/raw.bam",
            },
        ]
    )


def test_classification_selects_thresholded_re2g_and_excludes_raw() -> None:
    selected = classify_file_manifest(_file_manifest(), config=V411Re2GContactRescueConfig())
    primary = selected.loc[selected.file_accession.eq("ENCFFPRIMARY")].iloc[0]
    full = selected.loc[selected.file_accession.eq("ENCFFFULL")].iloc[0]
    loop = selected.loc[selected.file_accession.eq("ENCFFLOOP")].iloc[0]
    raw = selected.loc[selected.file_accession.eq("ENCFFRAW")].iloc[0]
    assert primary.selection_tier == "primary"
    assert primary.download_action == "download_if_user_approves"
    assert full.selection_tier == "optional_full_score"
    assert loop.selection_tier == "secondary_contact_gap"
    assert raw.exclusion_reason == "raw_alignment_or_matrix_excluded_by_policy"
    assert raw.download_action == "do_not_download"


def test_download_budget_is_primary_first() -> None:
    selected = classify_file_manifest(_file_manifest(), config=V411Re2GContactRescueConfig())
    budget = build_download_budget(selected)
    primary = budget.loc[budget.budget_name.eq("primary_recommended")].iloc[0]
    all_nonraw = budget.loc[budget.budget_name.eq("all_nonraw_selected")].iloc[0]
    assert int(primary.file_count) == 1
    assert int(primary.download_bytes) == 3_000_000
    assert int(all_nonraw.file_count) == 3


def test_readiness_recommends_primary_re2g_download_without_claims() -> None:
    selected = classify_file_manifest(_file_manifest(), config=V411Re2GContactRescueConfig())
    budget = build_download_budget(selected)
    decision = build_readiness_decision(
        selected,
        budget,
        {
            "overall_decision": "TAPSEQ_SPECIFIC_GRAPH_PARTIAL_GO_EVIDENCE_ATTACHED_DIRECT_GATE_FAILED",
            "counts": {
                "direct_supported_positive_pair_count": 30,
                "distal_direct_supported_positive_count": 13,
            },
        },
        {
            "status": "loaded",
            "positive_pair_count": 78,
            "assayed_nonhit_pair_count": 129807,
        },
    )
    assert decision["overall_decision"] == "GO_DOWNLOAD_PRIMARY_THRESHOLDED_RE2G_NEXT"
    assert decision["missing_direct_positive_pairs_to_v4_10_gate"] == 20
    assert decision["missing_distal_direct_positive_pairs_to_v4_10_gate"] == 7
    assert decision["performance_claim_allowed"] is False
    assert decision["download_started"] is False
