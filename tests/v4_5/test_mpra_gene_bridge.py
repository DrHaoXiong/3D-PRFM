from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd

from rpfm.domain.v4_5.mpra_gene_bridge import (
    V45MpraGeneBridgeConfig,
    _build_bridge_table,
    _load_qtl_variant_gene_edges,
    _mpra_by_query,
    _prepare_mpra,
    run_v4_5_mpra_to_gene_bridge_audit,
)


def test_mpra_by_query_maps_variant_effect_to_region() -> None:
    candidate = pd.DataFrame({"variant_id": ["chr1:10-20"]})
    mpra = _prepare_mpra(
        pd.DataFrame(
            {
                "chrom": ["chr1", "chr1"],
                "pos_1based": [11, 30],
                "variant_id_grch38": ["chr1:11:A:G", "chr1:30:C:T"],
                "label_status": ["positive", "assayed_nonhit"],
                "cell_line": ["K562", "K562"],
            }
        )
    )
    out = _mpra_by_query(candidate, mpra)
    assert out.loc[0, "mpra_positive_count"] == 1
    assert out.loc[0, "mpra_variant_ids"] == "chr1:11:A:G"


def test_qtl_edges_load_variant_gene_pairs(tmp_path: Path) -> None:
    qtl = tmp_path / "QTD.credible_sets.tsv.gz"
    with gzip.open(qtl, "wt") as handle:
        handle.write("gene_id\tvariant\trsid\tpip\tpvalue\tcs_id\n")
        handle.write("ENSG1\tchr1_11_A_G\trs1\t0.8\t1e-9\tcs1\n")
    manifest = pd.DataFrame(
        {
            "local_path": [str(qtl)],
            "download_status": ["DOWNLOADED"],
            "gzip_magic_ok": [True],
            "dataset_id": ["QTD"],
            "study_label": ["Study"],
            "sample_group": ["K562"],
        }
    )
    edges = _load_qtl_variant_gene_edges(manifest, max_files=None)
    assert edges.loc[0, "variant_id_norm"] == "chr1:11:A:G"
    assert edges.loc[0, "gene_id"] == "ENSG1"


def test_bridge_table_keeps_support_separate_from_truth() -> None:
    candidate = pd.DataFrame(
        {
            "pair_id": ["q1|ENSG1"],
            "variant_id": ["chr1:10-20"],
            "gene_id": ["ENSG1"],
            "distance_to_tss": [100],
            "distance_rank": [1],
            "nearest_tss_flag": [True],
            "promoter_proximal_flag": [False],
            "abc_available": [False],
            "abc_score": [0.0],
            "re2g_available": [False],
            "re2g_score": [0.0],
            "contact_available": [False],
            "candidate_gene_count": [2],
        }
    )
    abc = pd.DataFrame(
        {"pair_id": ["q1|ENSG1"], "abc_available": [False], "abc_score": [0.0], "abc_rank": [1]}
    )
    mpra_query = pd.DataFrame(
        {
            "variant_id": ["chr1:10-20"],
            "mpra_variant_ids": ["chr1:11:A:G"],
            "mpra_positive_count": [1],
            "mpra_nonhit_count": [0],
            "mpra_cell_lines": ["K562"],
        }
    )
    qtl = pd.DataFrame(
        {
            "variant_id_norm": ["chr1:11:A:G"],
            "gene_id": ["ENSG1"],
            "qtl_dataset_count": [1],
            "qtl_max_pip": [0.9],
            "qtl_min_pvalue": [1e-9],
            "qtl_contexts": ["K562"],
        }
    )
    bridge = _build_bridge_table(candidate, abc, mpra_query, qtl)
    assert bool(bridge.loc[0, "qtl_bridge_available"]) is True
    assert bool(bridge.loc[0, "any_support_bridge_available"]) is True
    assert bool(bridge.loc[0, "bridge_is_truth_label"]) is False


def test_v45_audit_writes_outputs(tmp_path: Path) -> None:
    mpra = pd.DataFrame(
        {
            "chrom": ["chr1"],
            "pos_1based": [11],
            "variant_id_grch38": ["chr1:11:A:G"],
            "label_status": ["positive"],
            "cell_line": ["K562"],
        }
    )
    candidate = pd.DataFrame(
        {
            "pair_id": ["q1|ENSG1"],
            "variant_id": ["chr1:10-20"],
            "gene_id": ["ENSG1"],
            "distance_to_tss": [100],
            "distance_rank": [1],
            "nearest_tss_flag": [True],
            "promoter_proximal_flag": [False],
            "abc_available": [False],
            "abc_score": [0.0],
            "re2g_available": [False],
            "re2g_score": [0.0],
            "contact_available": [False],
            "candidate_gene_count": [1],
        }
    )
    abc = pd.DataFrame(
        {"pair_id": ["q1|ENSG1"], "abc_available": [False], "abc_score": [0.0], "abc_rank": [1]}
    )
    qtl_file = tmp_path / "QTD.credible_sets.tsv.gz"
    with gzip.open(qtl_file, "wt") as handle:
        handle.write("gene_id\tvariant\trsid\tpip\tpvalue\tcs_id\n")
        handle.write("ENSG1\tchr1_11_A_G\trs1\t0.8\t1e-9\tcs1\n")
    qtl_manifest = pd.DataFrame(
        {
            "local_path": [str(qtl_file)],
            "download_status": ["DOWNLOADED"],
            "gzip_magic_ok": [True],
            "dataset_id": ["QTD"],
            "study_label": ["Study"],
            "sample_group": ["K562"],
        }
    )
    v44 = pd.DataFrame({"query_id": ["chr1:10-20"]})
    paths = {
        "mpra": tmp_path / "mpra.parquet",
        "candidate": tmp_path / "candidate.parquet",
        "abc": tmp_path / "abc.parquet",
        "qtl_manifest": tmp_path / "qtl.tsv",
        "v44": tmp_path / "v44.tsv",
    }
    mpra.to_parquet(paths["mpra"], index=False)
    candidate.to_parquet(paths["candidate"], index=False)
    abc.to_parquet(paths["abc"], index=False)
    qtl_manifest.to_csv(paths["qtl_manifest"], sep="\t", index=False)
    v44.to_csv(paths["v44"], sep="\t", index=False)
    output = tmp_path / "out"
    decision = run_v4_5_mpra_to_gene_bridge_audit(
        V45MpraGeneBridgeConfig(
            mpra_registry=paths["mpra"],
            candidate_universe=paths["candidate"],
            abc_overlap_registry=paths["abc"],
            qtl_checksum_manifest=paths["qtl_manifest"],
            v44_candidate_overlap=paths["v44"],
            output_dir=output,
        ),
        command=["pytest"],
    )
    assert decision["support_bridge_query_count"] == 1
    assert decision["truth_label_pair_count"] == 0
    for name in [
        "v4_5_mpra_query_variant_effect_bridge.tsv",
        "v4_5_qtl_variant_gene_bridge_edges.parquet",
        "v4_5_mpra_to_gene_bridge_pairs.parquet",
        "v4_5_bridge_pair_summary.tsv",
        "v4_5_bridge_query_summary.tsv",
        "v4_5_mpra_gene_bridge_decision.json",
        "v4_5_freeze_manifest.json",
    ]:
        assert (output / name).exists()
