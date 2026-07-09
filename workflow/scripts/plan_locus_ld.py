#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ACCESSIONS = ("GCST90002316", "GCST90002357", "GCST90002388", "GCST90002402")


def variant_positions(path: Path) -> dict[str, np.ndarray]:
    parquet = pq.ParquetFile(path)
    chunks: defaultdict[str, list[np.ndarray]] = defaultdict(list)
    for row_group in range(parquet.num_row_groups):
        frame = parquet.read_row_group(
            row_group,
            columns=["grch38_chrom", "grch38_pos", "harmonization_pass"],
        ).to_pandas()
        frame = frame[frame["harmonization_pass"]]
        for chrom, group in frame.groupby("grch38_chrom", sort=False):
            chunks[str(chrom)].append(group["grch38_pos"].to_numpy(dtype=np.int64))
    return {
        chrom: np.sort(np.concatenate(values)) for chrom, values in chunks.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--max-dense-ld-variants", type=int, default=5000)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("refusing to overwrite locus LD planning outputs")

    rows: list[dict[str, object]] = []
    summaries = []
    for accession in ACCESSIONS:
        harmonized = (
            args.storage_root / "interim" / "harmonized" / f"{accession}.grch38.parquet"
        )
        loci_path = args.storage_root / "interim" / "loci" / f"{accession}.loci.parquet"
        positions = variant_positions(harmonized)
        loci = pq.read_table(loci_path).to_pandas()
        counts = []
        for locus in loci.itertuples(index=False):
            chrom = str(locus.chrom)
            chrom_positions = positions.get(chrom, np.empty(0, dtype=np.int64))
            left = int(np.searchsorted(chrom_positions, int(locus.start), side="left"))
            right = int(np.searchsorted(chrom_positions, int(locus.end), side="right"))
            count = right - left
            counts.append(count)
            rows.append(
                {
                    "accession": accession,
                    "locus_id": str(locus.locus_id),
                    "chrom": chrom,
                    "start": int(locus.start),
                    "end": int(locus.end),
                    "width_bp": int(locus.end) - int(locus.start) + 1,
                    "gwas_variant_count": count,
                    "estimated_dense_matrix_bytes": count * count * 8,
                    "within_dense_limit": count <= args.max_dense_ld_variants,
                }
            )
        values = np.asarray(counts, dtype=np.int64)
        summaries.append(
            {
                "accession": accession,
                "locus_count": len(values),
                "within_dense_limit": int(np.sum(values <= args.max_dense_ld_variants)),
                "minimum_variants": int(values.min()),
                "median_variants": float(np.median(values)),
                "p95_variants": float(np.quantile(values, 0.95)),
                "maximum_variants": int(values.max()),
            }
        )

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), args.output, compression="zstd")
    payload = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "max_dense_ld_variants": args.max_dense_ld_variants,
        "traits": summaries,
        "output": str(args.output.resolve()),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summaries, sort_keys=True))


if __name__ == "__main__":
    main()
