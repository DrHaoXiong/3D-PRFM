#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from rpfm.contracts.schema import SCHEMA_VERSION


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-loci", required=True, type=Path)
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite aggregate QC report: {output}")
    loci = pq.read_table(args.pilot_loci).to_pandas().sort_values("pilot_order")
    rows: list[dict[str, object]] = []
    for locus in loci.itertuples(index=False):
        report_path = args.results_root / str(locus.cloud_request_name) / "ld.qc.json"
        if not report_path.is_file():
            rows.append(
                {
                    "pilot_order": int(locus.pilot_order),
                    "split_locus_id": str(locus.split_locus_id),
                    "status": "missing",
                    "report": str(report_path),
                }
            )
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "pilot_order": int(locus.pilot_order),
                "split_locus_id": str(locus.split_locus_id),
                "status": "passed" if report.get("passed") else "failed",
                "coverage": report.get("coverage"),
                "failures": report.get("failures", []),
                "report": str(report_path),
            }
        )
    status_counts = {
        status: sum(row["status"] == status for row in rows)
        for status in ("passed", "failed", "missing")
    }
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pilot_locus_count": len(loci),
        "status_counts": status_counts,
        "pilot_passed": status_counts == {"passed": 30, "failed": 0, "missing": 0},
        "expansion_authorized": False,
        "loci": rows,
        "note": "Expansion remains a separate user decision even when pilot_passed is true.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(f"{output}.partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps({"pilot_passed": payload["pilot_passed"], **status_counts}, sort_keys=True))


if __name__ == "__main__":
    main()
