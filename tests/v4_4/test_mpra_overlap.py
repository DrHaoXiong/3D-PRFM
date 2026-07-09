from __future__ import annotations

from pathlib import Path

import pandas as pd

from rpfm.domain.v4_4.mpra_overlap import (
    V44MpraOverlapConfig,
    _normalize_variant_id,
    _overlap_intervals_with_mpra,
    _prepare_mpra,
    _signal_overlap,
    run_v4_4_mpra_overlap_audit,
)


def test_normalize_variant_id_adds_chr_prefix() -> None:
    assert _normalize_variant_id("1:11:A:G") == "chr1:11:A:G"
    assert _normalize_variant_id("chr1:11:A:G") == "chr1:11:A:G"
    assert _normalize_variant_id("rs1") == "rs1"


def test_signal_exact_overlap() -> None:
    mpra = _prepare_mpra(
        pd.DataFrame(
            {
                "chrom": ["chr1"],
                "pos_1based": [11],
                "variant_id_grch38": ["chr1:11:A:G"],
                "label_status": ["positive"],
                "cell_line": ["K562"],
            }
        )
    )
    signal = pd.DataFrame(
        {
            "locus_id": ["l1", "l1"],
            "signal_id": ["s1", "s1"],
            "variant_id_grch38": ["1:11:A:G", "1:12:C:T"],
            "alpha_retained_norm": [0.4, 0.6],
            "variant_pip": [0.7, 0.1],
            "cs_member": [True, False],
        }
    )
    hits, summary = _signal_overlap(signal, mpra)
    assert len(hits) == 1
    assert summary.loc[0, "mpra_exact_variant_count"] == 1
    assert summary.loc[0, "mpra_exact_alpha_mass"] == 0.4


def test_interval_overlap_counts_positive_and_nonhit() -> None:
    mpra = _prepare_mpra(
        pd.DataFrame(
            {
                "chrom": ["chr1", "chr1", "chr1"],
                "pos_1based": [11, 15, 100],
                "variant_id_grch38": ["chr1:11:A:G", "chr1:15:C:T", "chr1:100:G:A"],
                "label_status": ["positive", "assayed_nonhit", "positive"],
                "cell_line": ["K562", "K562", "GM12878"],
            }
        )
    )
    intervals = pd.DataFrame({"query_id": ["q1"], "chrom": ["chr1"], "start": [10], "end": [20]})
    out = _overlap_intervals_with_mpra(intervals, mpra, query_prefix="test")
    assert out.loc[0, "mpra_unique_variant_count"] == 2
    assert out.loc[0, "mpra_positive_record_count"] == 1
    assert out.loc[0, "mpra_nonhit_record_count"] == 1


def test_v44_audit_writes_outputs(tmp_path: Path) -> None:
    mpra = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "pos_1based": [11, 105],
            "variant_id_grch38": ["chr1:11:A:G", "chr1:105:C:T"],
            "label_status": ["positive", "assayed_nonhit"],
            "cell_line": ["K562", "K562"],
        }
    )
    signal = pd.DataFrame(
        {
            "locus_id": ["l1"],
            "signal_id": ["s1"],
            "variant_id_grch38": ["1:11:A:G"],
            "alpha_retained_norm": [1.0],
            "variant_pip": [0.9],
            "cs_member": [True],
        }
    )
    candidate = pd.DataFrame(
        {
            "variant_id": ["chr1:100-110"],
            "abc_available": [False],
            "re2g_available": [False],
            "contact_available": [False],
            "variant_effect_available": [False],
        }
    )
    abc = pd.DataFrame({"query_id": ["chr1:100-110"], "abc_available": [False]})
    sting_queries = pd.DataFrame(
        {"query_id": ["sting1"], "chr": ["1"], "start": [100], "end": [110]}
    )
    sting_pairs = pd.DataFrame(
        {
            "query_id": ["sting1", "sting1"],
            "label_status": ["positive", "assayed_nonhit"],
            "candidate_tier": ["distance_rescue", "distance_rescue"],
        }
    )
    paths = {
        "mpra": tmp_path / "mpra.parquet",
        "signal": tmp_path / "signal.parquet",
        "candidate": tmp_path / "candidate.parquet",
        "abc": tmp_path / "abc.parquet",
        "sting_queries": tmp_path / "sting_queries.parquet",
        "sting_pairs": tmp_path / "sting_pairs.parquet",
    }
    mpra.to_parquet(paths["mpra"], index=False)
    signal.to_parquet(paths["signal"], index=False)
    candidate.to_parquet(paths["candidate"], index=False)
    abc.to_parquet(paths["abc"], index=False)
    sting_queries.to_parquet(paths["sting_queries"], index=False)
    sting_pairs.to_parquet(paths["sting_pairs"], index=False)
    output = tmp_path / "out"
    decision = run_v4_4_mpra_overlap_audit(
        V44MpraOverlapConfig(
            mpra_registry=paths["mpra"],
            signal_alpha=paths["signal"],
            candidate_universe=paths["candidate"],
            abc_overlap_registry=paths["abc"],
            sting_queries=paths["sting_queries"],
            sting_pairs=paths["sting_pairs"],
            output_dir=output,
            min_direct_supported_positive_delta=1,
            min_direct_supported_nonhit_delta=1,
            min_candidate_query_fraction_delta=0.1,
        ),
        command=["pytest"],
    )
    assert decision["signal_with_exact_mpra_variant_count"] == 1
    assert decision["candidate_mpra_delta_count"] == 1
    for name in [
        "v4_4_mpra_susie_signal_overlap.tsv",
        "v4_4_mpra_candidate_query_overlap.tsv",
        "v4_4_mpra_sting_query_overlap.tsv",
        "v4_4_direct_supported_coverage_delta.tsv",
        "v4_4_mpra_overlap_decision.json",
        "v4_4_freeze_manifest.json",
    ]:
        assert (output / name).exists()
