#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def locus_slug(index: int, locus_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", locus_id)
    return f"locus_{index:03d}.{safe}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant-manifest", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    variants = pd.read_parquet(
        args.variant_manifest,
        columns=["locus_id", "variant_id_grch38"],
    ).drop_duplicates()
    loci = sorted(variants.locus_id.astype(str).unique())
    slugs = {locus: locus_slug(index, locus) for index, locus in enumerate(loci)}
    lookup = variants[["variant_id_grch38", "locus_id"]]
    known_variants = set(lookup.variant_id_grch38.astype(str))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    writers: dict[str, pq.ParquetWriter] = {}
    locus_rows: dict[str, int] = {locus: 0 for locus in loci}
    input_rows = 0
    unknown_variants: set[str] = set()
    try:
        files = sorted(args.evidence_dir.glob("*.parquet"))
        for index, path in enumerate(files, start=1):
            frame = pd.read_parquet(path)
            input_rows += len(frame)
            unknown_variants.update(
                set(frame.variant_id_grch38.astype(str)).difference(known_variants)
            )
            frame = frame.merge(
                lookup,
                on="variant_id_grch38",
                how="inner",
                validate="many_to_many",
            )
            for locus_id, group in frame.groupby("locus_id", sort=False):
                locus = str(locus_id)
                values = group.drop(columns="locus_id").reset_index(drop=True)
                table = pa.Table.from_pandas(values, preserve_index=False)
                if locus not in writers:
                    output = args.output_dir / f"{slugs[locus]}.parquet"
                    writers[locus] = pq.ParquetWriter(
                        output,
                        table.schema,
                        compression="zstd",
                    )
                writers[locus].write_table(table)
                locus_rows[locus] += len(values)
            print(f"[{index:03d}/{len(files)}] {path.name}: {len(frame)} rows", flush=True)
    finally:
        for writer in writers.values():
            writer.close()

    partitions = [
        {
            "locus_id": locus,
            "slug": slugs[locus],
            "path": (
                str(args.output_dir / f"{slugs[locus]}.parquet")
                if locus in writers
                else None
            ),
            "evidence_rows": locus_rows[locus],
        }
        for locus in loci
    ]
    report = {
        "schema_version": "2.0.0",
        "input_file_count": len(files),
        "input_rows": input_rows,
        "partitioned_rows": sum(locus_rows.values()),
        "locus_count": len(loci),
        "loci_with_evidence": len(writers),
        "unknown_variants": sorted(unknown_variants),
        "partitions": partitions,
    }
    (args.output_dir / "partition_manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if unknown_variants:
        raise RuntimeError(f"evidence contains {len(unknown_variants)} unknown variants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
