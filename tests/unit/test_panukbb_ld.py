from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rpfm.ld import (
    construct_signed_matrix,
    load_packed_upper,
    pack_upper_triangle,
    save_packed_upper,
    unpack_upper_triangle,
    validate_ordered_manifest,
)
from rpfm.loci import (
    build_signal_block_candidates,
    read_ldetect_blocks,
    select_representative_loci,
)
from rpfm.loci.pilot import GWAS_REQUEST_COLUMNS
from rpfm.qc import audit_panukbb_bundle


def test_packed_upper_round_trip(tmp_path: Path) -> None:
    matrix = np.array([[1.0, -0.25, 0.5], [-0.25, 1.0, 0.1], [0.5, 0.1, 1.0]])
    packed = pack_upper_triangle(matrix)
    assert packed.dtype == np.float64
    assert np.array_equal(unpack_upper_triangle(packed, 3), matrix)
    path = tmp_path / "ld.packed.npy"
    save_packed_upper(path, matrix)
    assert np.array_equal(load_packed_upper(path, 3), matrix)


def test_construct_signed_matrix_reorients_alleles() -> None:
    half = np.array([[1.0, 0.4], [0.0, 1.0]])
    observed = construct_signed_matrix(half, [1, -1])
    assert np.array_equal(observed, np.array([[1.0, -0.4], [-0.4, 1.0]]))


def _gwas_row(position: int, *, p_value: float) -> dict[str, object]:
    return {
        "accession": "GCST_TEST",
        "source_variant_id": f"rs{position}",
        "chrom": "1",
        "pos": position,
        "grch37_ref": "A",
        "grch37_alt": "G",
        "grch38_chrom": "1",
        "grch38_pos": position + 10,
        "grch38_ref": "A",
        "grch38_alt": "G",
        "effect_allele_grch38": "G",
        "other_allele_grch38": "A",
        "effect_allele_frequency": 0.2,
        "effect_is_alt": True,
        "z": 0.0,
        "p_value": p_value,
        "is_palindromic": False,
        "normalized_variant_id": f"1:{position + 10}:A:G",
        "primary_analysis_pass": True,
        "harmonization_pass": True,
    }


def test_ldetect_split_excludes_whole_oversized_block(tmp_path: Path) -> None:
    blocks_path = tmp_path / "blocks.bed"
    blocks_path.write_text(
        "chr start stop\nchr1 0 100\nchr1 100 200\n", encoding="utf-8"
    )
    blocks = read_ldetect_blocks(blocks_path)
    rows = [_gwas_row(value, p_value=1e-9 if value in {10, 120} else 0.5) for value in range(10, 70, 10)]
    rows.extend([_gwas_row(value, p_value=1e-9 if value == 120 else 0.5) for value in (120, 140)])
    gwas = pd.DataFrame(rows, columns=GWAS_REQUEST_COLUMNS)
    candidates, requests = build_signal_block_candidates(
        gwas, blocks, accession="GCST_TEST", max_variants=5
    )
    status = dict(zip(candidates["start_b37"], candidates["status"], strict=True))
    assert status == {1: "excluded_dense_limit", 101: "eligible"}
    assert len(requests) == 2
    assert set(requests["pos"]) == {120, 140}


def test_representative_selection_is_balanced_and_deterministic() -> None:
    candidates = pd.DataFrame(
        [
            {
                "accession": accession,
                "split_locus_id": f"{accession}:locus{index}",
                "ldetect_block_id": f"block{index}",
                "chrom": str(index + 1),
                "variant_count": (index + 1) * 100,
                "status": "eligible",
            }
            for accession in ("A", "B")
            for index in range(5)
        ]
    )
    first = select_representative_loci(candidates, quotas={"A": 2, "B": 2})
    second = select_representative_loci(candidates, quotas={"A": 2, "B": 2})
    assert first["split_locus_id"].tolist() == second["split_locus_id"].tolist()
    assert first.groupby("accession").size().to_dict() == {"A": 2, "B": 2}


def test_panukbb_bundle_qc_passes_strict_synthetic_bundle(tmp_path: Path) -> None:
    request = pd.DataFrame(
        {
            "normalized_variant_id": ["1:100:A:G", "1:200:C:T"],
            "grch38_chrom": ["1", "1"],
            "grch38_pos": [100, 200],
            "grch38_ref": ["A", "C"],
            "grch38_alt": ["G", "T"],
            "grch37_ref": ["A", "C"],
            "grch37_alt": ["G", "T"],
        }
    )
    request_path = tmp_path / "request.tsv.gz"
    with gzip.open(request_path, "wt", encoding="utf-8") as handle:
        request.to_csv(handle, sep="\t", index=False)

    manifest = pd.DataFrame(
        {
            "matrix_index": [0, 1],
            "panukbb_idx": [10, 20],
            "normalized_variant_id": ["1:100:A:G", "1:200:C:T"],
            "grch37_ref": ["A", "C"],
            "grch37_alt": ["G", "T"],
            "grch38_chrom": ["1", "1"],
            "grch38_pos": [100, 200],
            "grch38_ref": ["A", "C"],
            "grch38_alt": ["G", "T"],
            "gwas_alt_frequency": [0.2, 0.4],
            "panukbb_alt_frequency": [0.2, 0.4],
            "z_alt": [0.0, 0.0],
        }
    )
    validate_ordered_manifest(manifest)
    manifest_path = tmp_path / "manifest.parquet"
    pq.write_table(pa.Table.from_pandas(manifest, preserve_index=False), manifest_path)
    packed_path = tmp_path / "packed.npy"
    save_packed_upper(packed_path, np.array([[1.0, 0.25], [0.25, 1.0]]))
    report = audit_panukbb_bundle(
        request_path=request_path,
        packed_path=packed_path,
        manifest_path=manifest_path,
        output_report=tmp_path / "report.json",
    )
    assert report["passed"] is True
    assert report["coverage"] == 1.0
