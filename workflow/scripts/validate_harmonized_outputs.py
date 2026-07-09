#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq


ACCESSIONS = ("GCST90002316", "GCST90002357", "GCST90002388", "GCST90002402")
ALLOWED_CHROMOSOMES = {str(value) for value in range(1, 23)} | {"X", "Y", "MT"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_one(parquet_path: Path, report_path: Path) -> dict[str, object]:
    if not parquet_path.is_file() or not report_path.is_file():
        raise FileNotFoundError(f"missing harmonization output: {parquet_path} or {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    parquet = pq.ParquetFile(parquet_path)
    metadata = parquet.schema_arrow.metadata or {}
    if metadata.get(b"rpfm_schema_version") != b"1.1.0":
        raise ValueError(f"unexpected schema version: {parquet_path}")
    if metadata.get(b"genome_build") != b"GRCh38":
        raise ValueError(f"unexpected genome build: {parquet_path}")

    totals: Counter[str] = Counter()
    columns = [
        "harmonization_pass",
        "harmonization_reasons",
        "normalized_variant_id",
        "target_duplicate",
        "grch38_chrom",
        "grch38_pos",
        "grch38_ref",
        "grch38_alt",
    ]
    for row_group in range(parquet.num_row_groups):
        table = parquet.read_row_group(row_group, columns=columns)
        passed = table["harmonization_pass"]
        reasons_empty = pc.equal(table["harmonization_reasons"], "")
        normalized_present = pc.is_valid(table["normalized_variant_id"])
        expected_pass = pc.and_(reasons_empty, normalized_present)
        if pc.any(pc.not_equal(passed, expected_pass)).as_py():
            raise ValueError(f"pass/reason invariant failure in {parquet_path}, row group {row_group}")
        if pc.any(pc.and_(passed, table["target_duplicate"])).as_py():
            raise ValueError(f"duplicate target marked as passing in {parquet_path}")
        passing = table.filter(passed)
        chromosomes = set(passing["grch38_chrom"].drop_null().to_pylist())
        if not chromosomes.issubset(ALLOWED_CHROMOSOMES):
            raise ValueError(f"unsupported passing chromosome in {parquet_path}: {chromosomes}")
        for field in ("grch38_pos", "grch38_ref", "grch38_alt"):
            if passing[field].null_count:
                raise ValueError(f"passing rows have null {field} in {parquet_path}")
        totals["rows"] += table.num_rows
        totals["harmonization_pass"] += pc.sum(pc.cast(passed, "int64")).as_py()
        totals["target_duplicate"] += pc.sum(
            pc.cast(table["target_duplicate"], "int64")
        ).as_py()

    for key in ("rows", "harmonization_pass", "target_duplicate"):
        if int(report["totals"].get(key, 0)) != totals[key]:
            raise ValueError(f"report/Parquet mismatch for {key} in {parquet_path}")
    return {
        "accession": parquet_path.name.split(".")[0],
        "rows": totals["rows"],
        "harmonization_pass": totals["harmonization_pass"],
        "harmonization_pass_fraction": totals["harmonization_pass"] / totals["rows"],
        "target_duplicate": totals["target_duplicate"],
        "parquet": str(parquet_path.resolve()),
        "report": str(report_path.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-root", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--checksums", required=True, type=Path)
    args = parser.parse_args()
    if args.report.exists() or args.checksums.exists():
        raise FileExistsError("refusing to overwrite harmonized validation outputs")

    summaries = []
    files = []
    for accession in ACCESSIONS:
        parquet_path = args.storage_root / "interim" / "harmonized" / f"{accession}.grch38.parquet"
        report_path = args.storage_root / "interim" / "qc_reports" / f"{accession}.harmonize.json"
        summaries.append(validate_one(parquet_path, report_path))
        files.extend((parquet_path, report_path))

    args.checksums.parent.mkdir(parents=True, exist_ok=True)
    checksum_rows = [
        f"{sha256(path)}  {path.relative_to(args.storage_root)}" for path in sorted(files)
    ]
    args.checksums.write_text("\n".join(checksum_rows) + "\n", encoding="utf-8")
    payload = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "traits": summaries,
        "checksums": str(args.checksums.resolve()),
        "passed": True,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"trait_count": len(summaries), "passed": True}))


if __name__ == "__main__":
    main()
