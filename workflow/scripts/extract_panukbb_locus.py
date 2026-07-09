#!/usr/bin/env python3
"""Extract one signed Pan-UKBB EUR locus on an AWS-local Hail worker.

This script is designed to run on a cloud VM or batch worker in the same AWS
region as the public Pan-UKBB bucket.  It accepts one frozen local request TSV
and materializes only the requested locus; it must not be pointed at all pilot
requests in one process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rpfm.contracts.schema import SCHEMA_VERSION
from rpfm.ld import construct_signed_matrix, save_packed_upper, validate_ordered_manifest


DEFAULT_MATRIX = "s3://pan-ukb-us-east-1/ld_release/UKBB.EUR.ldadj.bm"
DEFAULT_INDEX = "s3://pan-ukb-us-east-1/ld_release/UKBB.EUR.ldadj.variant.ht"
DEFAULT_FREQUENCY = "s3://pan-ukb-us-east-1/ld_release/UKBB.EUR.ldscore.ht"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    temporary = Path(f"{path}.partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def key_tuple(chrom: object, position: object, alleles: object) -> tuple[str, int, str, str]:
    allele_values = list(alleles)  # type: ignore[arg-type]
    if len(allele_values) != 2:
        raise ValueError(f"Pan-UKBB locus is not biallelic: {chrom}:{position}:{allele_values}")
    return str(chrom), int(position), str(allele_values[0]), str(allele_values[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--matrix-uri", default=DEFAULT_MATRIX)
    parser.add_argument("--index-uri", default=DEFAULT_INDEX)
    parser.add_argument("--frequency-uri", default=DEFAULT_FREQUENCY)
    parser.add_argument("--tmp-dir", default="/tmp/rpfm-hail")
    parser.add_argument("--max-variants", type=int, default=5_000)
    parser.add_argument("--minimum-coverage", type=float, default=0.95)
    parser.add_argument("--hail-log", default="/tmp/rpfm-hail.log")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    request_path = args.request.resolve(strict=True)
    output = args.output_dir.resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite locus output: {output}")
    output.mkdir(parents=True)
    if not 0 < args.minimum_coverage <= 1:
        raise ValueError("minimum coverage must be in (0, 1]")

    request = pd.read_csv(request_path, sep="\t", compression="infer")
    required = {
        "accession",
        "split_locus_id",
        "request_order",
        "chrom",
        "pos",
        "grch37_ref",
        "grch37_alt",
        "grch38_chrom",
        "grch38_pos",
        "grch38_ref",
        "grch38_alt",
        "effect_allele_grch38",
        "other_allele_grch38",
        "effect_allele_frequency",
        "effect_is_alt",
        "z",
        "is_palindromic",
        "normalized_variant_id",
    }
    missing_columns = required.difference(request.columns)
    if missing_columns:
        raise ValueError(f"request missing columns: {', '.join(sorted(missing_columns))}")
    if request.empty or len(request) > args.max_variants:
        raise ValueError(f"request size {len(request)} is outside 1..{args.max_variants}")
    if request["split_locus_id"].nunique() != 1 or request["accession"].nunique() != 1:
        raise ValueError("one extractor invocation must contain exactly one accession/locus")
    if request["normalized_variant_id"].duplicated().any():
        raise ValueError("request contains duplicate GRCh38 variant IDs")
    if request.duplicated(["chrom", "pos", "grch37_ref", "grch37_alt"]).any():
        raise ValueError("request contains duplicate GRCh37 Pan-UKBB keys")
    chromosomes = request["chrom"].astype(str).unique()
    if len(chromosomes) != 1:
        raise ValueError("one extractor request must contain one chromosome")
    chromosome = str(chromosomes[0])
    start = int(request["pos"].min())
    end = int(request["pos"].max())

    try:
        import hail as hl
        from hail.linalg import BlockMatrix
    except ImportError as error:
        raise RuntimeError("Hail is required on the cloud extraction worker") from error

    hl.init(
        master="local[*]",
        tmp_dir=args.tmp_dir,
        local_tmpdir=args.tmp_dir,
        log=args.hail_log,
        quiet=True,
    )
    try:
        interval = hl.locus_interval(
            chromosome,
            start,
            end,
            includes_start=True,
            includes_end=True,
            reference_genome="GRCh37",
        )
        index_table = hl.read_table(args.index_uri)
        index_table = index_table.filter(interval.contains(index_table.locus))
        index_rows = index_table.select(index_table.idx).collect()
        index_lookup = {
            key_tuple(row.locus.contig, row.locus.position, row.alleles): int(row.idx)
            for row in index_rows
        }
        frequency_table = hl.read_table(args.frequency_uri)
        frequency_table = frequency_table.filter(interval.contains(frequency_table.locus))
        frequency_rows = frequency_table.select(frequency_table.AF).collect()
        frequency_lookup = {
            key_tuple(row.locus.contig, row.locus.position, row.alleles): float(row.AF)
            for row in frequency_rows
        }

        matched_rows: list[dict[str, object]] = []
        missing_rows: list[dict[str, object]] = []
        for row in request.itertuples(index=False):
            key = (str(row.chrom), int(row.pos), str(row.grch37_ref), str(row.grch37_alt))
            pan_index = index_lookup.get(key)
            pan_frequency = frequency_lookup.get(key)
            if pan_index is None or pan_frequency is None:
                missing_rows.append(
                    {
                        "request_order": int(row.request_order),
                        "normalized_variant_id": str(row.normalized_variant_id),
                        "grch37_key": f"{key[0]}:{key[1]}:{key[2]}:{key[3]}",
                        "missing_index": pan_index is None,
                        "missing_frequency": pan_frequency is None,
                    }
                )
                continue
            effect_is_alt = parse_bool(row.effect_is_alt)
            eaf = float(row.effect_allele_frequency)
            matched_rows.append(
                {
                    "request_order": int(row.request_order),
                    "panukbb_idx": pan_index,
                    "normalized_variant_id": str(row.normalized_variant_id),
                    "grch37_chrom": str(row.chrom),
                    "grch37_pos": int(row.pos),
                    "grch37_ref": str(row.grch37_ref),
                    "grch37_alt": str(row.grch37_alt),
                    "grch38_chrom": str(row.grch38_chrom),
                    "grch38_pos": int(row.grch38_pos),
                    "grch38_ref": str(row.grch38_ref),
                    "grch38_alt": str(row.grch38_alt),
                    "effect_allele": str(row.effect_allele_grch38),
                    "other_allele": str(row.other_allele_grch38),
                    "effect_is_alt": effect_is_alt,
                    "z_alt": float(row.z) if effect_is_alt else -float(row.z),
                    "gwas_alt_frequency": eaf if effect_is_alt else 1.0 - eaf,
                    "panukbb_alt_frequency": pan_frequency,
                    "is_palindromic": parse_bool(row.is_palindromic),
                    "allele_order_sign": 1,
                }
            )
        manifest = pd.DataFrame(matched_rows).sort_values("panukbb_idx").reset_index(drop=True)
        if manifest.empty:
            raise ValueError("no requested variants matched the Pan-UKBB index and AF table")
        manifest.insert(0, "matrix_index", np.arange(len(manifest), dtype=np.int64))
        validate_ordered_manifest(manifest)
        coverage = len(manifest) / len(request)
        if coverage < args.minimum_coverage:
            raise ValueError(
                f"Pan-UKBB request coverage {coverage:.6f} is below {args.minimum_coverage}"
            )

        indices = manifest["panukbb_idx"].astype(int).tolist()
        half = BlockMatrix.read(args.matrix_uri).filter(indices, indices).to_numpy()
        lower_error = float(np.max(np.abs(np.tril(half, k=-1)), initial=0.0))
        raw_diagonal_error = float(np.max(np.abs(np.diag(half) - 1.0)))
        matrix = construct_signed_matrix(
            half, manifest["allele_order_sign"].to_numpy(dtype=np.int8)
        )
    finally:
        hl.stop()

    outputs = {
        "packed": output / "ld.packed_upper.float64.npy",
        "manifest": output / "ld.variants.parquet",
        "missing": output / "ld.missing.parquet",
        "report": output / "ld.extract.json",
    }
    save_packed_upper(outputs["packed"], matrix)
    manifest_table = pa.Table.from_pandas(manifest, preserve_index=False).replace_schema_metadata(
        {
            b"rpfm_table": b"panukbb_ordered_ld_variant_manifest",
            b"rpfm_schema_version": SCHEMA_VERSION.encode("utf-8"),
            b"genome_build": b"GRCh38",
            b"matrix_allele": b"GRCh38_ALT",
        }
    )
    pq.write_table(manifest_table, outputs["manifest"], compression="zstd")
    missing_frame = pd.DataFrame(missing_rows)
    pq.write_table(
        pa.Table.from_pandas(missing_frame, preserve_index=False),
        outputs["missing"],
        compression="zstd",
    )
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "accession": str(request["accession"].iloc[0]),
        "split_locus_id": str(request["split_locus_id"].iloc[0]),
        "request": {
            "path": str(request_path),
            "sha256": sha256(request_path),
            "variant_count": len(request),
        },
        "panukbb": {
            "population": "EUR",
            "matrix_uri": args.matrix_uri,
            "index_uri": args.index_uri,
            "frequency_uri": args.frequency_uri,
            "coordinate_build": "GRCh37",
            "matrix_allele": "Pan ALT reoriented to normalized GRCh38 ALT",
        },
        "matched_variant_count": len(manifest),
        "missing_variant_count": len(missing_rows),
        "coverage": coverage,
        "raw_upper_lower_triangle_error": lower_error,
        "raw_diagonal_error": raw_diagonal_error,
        "packed_format": {
            "dtype": "float64",
            "order": "numpy.triu_indices row-major upper triangle",
            "value_count": len(manifest) * (len(manifest) + 1) // 2,
        },
        "outputs": {
            key: {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for key, path in outputs.items()
            if key != "report"
        },
    }
    atomic_json(outputs["report"], report)
    print(
        json.dumps(
            {
                "split_locus_id": report["split_locus_id"],
                "matched_variant_count": report["matched_variant_count"],
                "coverage": report["coverage"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
