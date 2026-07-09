#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from rpfm.contracts.schema import SCHEMA_VERSION


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    plan = args.plan_dir.resolve(strict=True)
    report_path = args.report.resolve(strict=False)
    if report_path.exists():
        raise FileExistsError(f"refusing to overwrite validation report: {report_path}")

    plan_report_path = plan / "panukbb_pilot_plan.json"
    loci_path = plan / "panukbb_pilot_loci.parquet"
    requests_path = plan / "panukbb_pilot_requests.parquet"
    for path in (plan_report_path, loci_path, requests_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    frozen = json.loads(plan_report_path.read_text(encoding="utf-8"))
    loci = pq.read_table(loci_path).to_pandas()
    requests = pq.read_table(requests_path).to_pandas()

    failures: list[str] = []
    if len(loci) != 30 or frozen.get("selected_count") != 30:
        failures.append("pilot_locus_count_not_30")
    if not np.array_equal(loci["pilot_order"].to_numpy(), np.arange(len(loci))):
        failures.append("pilot_order_not_contiguous")
    if loci["ldetect_block_id"].duplicated().any():
        failures.append("duplicate_ldetect_blocks")
    if (loci["variant_count"] > int(frozen["max_variants"])).any():
        failures.append("selected_locus_exceeds_dense_limit")
    expected_quotas = {str(key): int(value) for key, value in frozen["quotas"].items()}
    observed_quotas = {
        str(key): int(value) for key, value in loci.groupby("accession").size().items()
    }
    if observed_quotas != expected_quotas:
        failures.append("trait_quota_mismatch")

    request_file_rows: list[dict[str, object]] = []
    files_by_locus = {
        str(row["split_locus_id"]): row for row in frozen.get("request_files", [])
    }
    for locus in loci.itertuples(index=False):
        subset = requests[requests["split_locus_id"] == str(locus.split_locus_id)].copy()
        subset = subset.sort_values("request_order")
        if len(subset) != int(locus.variant_count):
            failures.append(f"request_count_mismatch:{locus.split_locus_id}")
        if not np.array_equal(subset["request_order"].to_numpy(), np.arange(len(subset))):
            failures.append(f"request_order_mismatch:{locus.split_locus_id}")
        if subset["normalized_variant_id"].duplicated().any():
            failures.append(f"duplicate_grch38_variant:{locus.split_locus_id}")
        if subset.duplicated(["chrom", "pos", "grch37_ref", "grch37_alt"]).any():
            failures.append(f"duplicate_grch37_key:{locus.split_locus_id}")
        file_row = files_by_locus.get(str(locus.split_locus_id))
        if file_row is None:
            failures.append(f"missing_request_file_record:{locus.split_locus_id}")
            continue
        request_file = Path(str(file_row["path"]))
        if not request_file.is_file():
            failures.append(f"missing_request_file:{locus.split_locus_id}")
            continue
        observed_hash = sha256(request_file)
        if observed_hash != file_row["sha256"]:
            failures.append(f"request_checksum_mismatch:{locus.split_locus_id}")
        with gzip.open(request_file, "rt", encoding="utf-8") as handle:
            file_frame = pd.read_csv(handle, sep="\t")
        if file_frame["normalized_variant_id"].tolist() != subset[
            "normalized_variant_id"
        ].tolist():
            failures.append(f"request_file_content_mismatch:{locus.split_locus_id}")
        request_file_rows.append(
            {
                "split_locus_id": str(locus.split_locus_id),
                "path": str(request_file),
                "sha256": observed_hash,
                "variant_count": len(file_frame),
            }
        )

    expected_rows = int(frozen["request_variant_rows"])
    if len(requests) != expected_rows:
        failures.append("combined_request_row_count_mismatch")
    estimated_bytes = int(
        sum(int(value) * (int(value) + 1) // 2 * 8 for value in loci["variant_count"])
    )
    if estimated_bytes != int(frozen["estimated_packed_float64_bytes"]):
        failures.append("packed_size_estimate_mismatch")

    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "plan_directory": str(plan),
        "inputs": {
            "plan_report": {"path": str(plan_report_path), "sha256": sha256(plan_report_path)},
            "loci": {"path": str(loci_path), "sha256": sha256(loci_path)},
            "requests": {"path": str(requests_path), "sha256": sha256(requests_path)},
        },
        "locus_count": len(loci),
        "unique_ldetect_block_count": int(loci["ldetect_block_id"].nunique()),
        "trait_quotas": observed_quotas,
        "request_variant_rows": len(requests),
        "estimated_packed_float64_bytes": estimated_bytes,
        "request_files": request_file_rows,
        "failures": failures,
        "passed": not failures,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(f"{report_path}.partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, report_path)
    print(json.dumps({"passed": payload["passed"], "failures": failures}, sort_keys=True))


if __name__ == "__main__":
    main()
