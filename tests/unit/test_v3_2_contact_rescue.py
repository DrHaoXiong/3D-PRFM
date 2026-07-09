from __future__ import annotations

import numpy as np
import pandas as pd

from rpfm.domain.v3_2 import _apply_rescued_contact_pairs
from rpfm.domain.v3_2_rescue import (
    ContactResource,
    _attach_bedpe_loops,
    _coverage_from_rescued,
    _primary_rescued_contacts,
)


def _resource() -> ContactResource:
    return ContactResource(
        resource_id="TEST_LOOP",
        experiment="TEST",
        assay="Hi-C",
        target="untargeted",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://example.org/test.bedpe.gz",
        expected_bytes=10,
        auto_download=False,
        attach_policy="element_anchor_to_gene_promoter_anchor",
        notes="synthetic test resource",
    )


def test_bedpe_loop_attachment_requires_element_promoter_overlap_and_context() -> None:
    candidates = pd.DataFrame(
        [
            {
                "variant_id": "v1",
                "element_id": "e1",
                "gene_id": "g1",
                "gene_symbol": "G1",
                "query_id": "q1",
                "context_id": "K562",
                "label_status": "positive",
                "label": 1,
                "chrom": "chr1",
                "element_start": 100,
                "element_end": 200,
                "tss": 1_000,
            },
            {
                "variant_id": "v2",
                "element_id": "e2",
                "gene_id": "g2",
                "gene_symbol": "G2",
                "query_id": "q2",
                "context_id": "GM12878",
                "label_status": "assayed_nonhit",
                "label": 0,
                "chrom": "chr1",
                "element_start": 100,
                "element_end": 200,
                "tss": 1_000,
            },
        ]
    )
    loops = pd.DataFrame(
        [
            {
                "resource_id": "TEST_LOOP",
                "chrom1": "chr1",
                "start1": 150,
                "end1": 170,
                "chrom2": "chr1",
                "start2": 990,
                "end2": 1_010,
                "loop_score": 7.0,
            }
        ]
    )

    attached = _attach_bedpe_loops(
        candidates,
        loops,
        _resource(),
        promoter_window_bp=2_000,
    )

    assert len(attached) == 1
    row = attached.iloc[0]
    assert row.variant_id == "v1"
    assert row.loop_count == 1
    assert np.isclose(row.loop_score_sum, 7.0)


def test_rescued_coverage_counts_only_explicit_assayed_nonhits() -> None:
    candidates = pd.DataFrame(
        [
            {"variant_id": "v1", "gene_id": "g1", "label": 1, "label_status": "positive", "context_id": "K562"},
            {
                "variant_id": "v2",
                "gene_id": "g2",
                "label": 0,
                "label_status": "assayed_nonhit",
                "context_id": "K562",
            },
            {
                "variant_id": "v3",
                "gene_id": "g3",
                "label": 0,
                "label_status": "masked_unassayed",
                "context_id": "K562",
            },
        ]
    )
    rescued = pd.DataFrame(
        [
            {"variant_id": "v1", "gene_id": "g1"},
            {"variant_id": "v2", "gene_id": "g2"},
            {"variant_id": "v3", "gene_id": "g3"},
        ]
    )

    coverage = _coverage_from_rescued(rescued, candidates)

    assert coverage.rescued_contact_positive_count.iloc[0] == 1
    assert coverage.rescued_contact_nonhit_count.iloc[0] == 1
    assert coverage.assayed_nonhit_pair_count.iloc[0] == 1


def test_primary_rescued_contacts_exclude_architectural_and_canary_sources() -> None:
    rescued = pd.DataFrame(
        [
            {
                "variant_id": "v1",
                "gene_id": "g1",
                "assembly": "GRCh38",
                "attach_policy": "element_anchor_to_gene_promoter_anchor",
            },
            {
                "variant_id": "v2",
                "gene_id": "g2",
                "assembly": "GRCh38",
                "attach_policy": "architectural_sensitivity_only",
            },
            {
                "variant_id": "v3",
                "gene_id": "g3",
                "assembly": "hg19_or_source_example",
                "attach_policy": "local_canary_not_primary",
            },
        ]
    )

    primary = _primary_rescued_contacts(rescued)

    assert primary[["variant_id", "gene_id"]].to_dict("records") == [
        {"variant_id": "v1", "gene_id": "g1"}
    ]


def test_rescued_contact_pairs_update_v3_2_contact_feature(tmp_path) -> None:
    frame = pd.DataFrame(
        [
            {
                "variant_id": "v1",
                "gene_id": "g1",
                "contact_log1p": 0.0,
                "pchic_score": 0.0,
                "hic_score": 0.0,
                "hichip_score": 0.0,
                "ccre_gene_link": 0.0,
                "enhancer_gene_link": 0.0,
                "enhancer_activity_log1p": 0.0,
            },
            {
                "variant_id": "v2",
                "gene_id": "g2",
                "contact_log1p": 10.0,
                "pchic_score": 0.0,
                "hic_score": 0.0,
                "hichip_score": 0.0,
                "ccre_gene_link": 0.0,
                "enhancer_gene_link": 0.0,
                "enhancer_activity_log1p": 0.0,
            },
        ]
    )
    rescued = pd.DataFrame(
        [
            {
                "variant_id": "v1",
                "gene_id": "g1",
                "loop_count": 2,
                "loop_score_sum": 8.0,
                "loop_score_max": 5.0,
                "resource_id": "TEST_LOOP",
            },
            {
                "variant_id": "v2",
                "gene_id": "g2",
                "loop_count": 1,
                "loop_score_sum": 1.0,
                "loop_score_max": 1.0,
                "resource_id": "TEST_LOOP",
            },
        ]
    )
    path = tmp_path / "rescued.parquet"
    rescued.to_parquet(path, index=False)

    out = _apply_rescued_contact_pairs(frame, path)

    assert np.isclose(out.loc[out.variant_id.eq("v1"), "contact_log1p"].iloc[0], np.log1p(8.0))
    assert out.loc[out.variant_id.eq("v1"), "contact_evidence_nonzero"].iloc[0]
    assert out.loc[out.variant_id.eq("v2"), "contact_log1p"].iloc[0] == 10.0
