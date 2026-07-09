#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from rpfm.domain.sting import (
    DEFAULT_OUTPUT_DIR,
    freeze_benchmark_scaffold,
    now_utc,
    write_evaluation_preregistration,
    write_script_log,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the STING/beeSTING benchmark scaffold before any "
            "non-claiming evaluation sprint."
        )
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--freeze-id",
        default="sting_beesting_v2_scaffold_20260625",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = freeze_benchmark_scaffold(args.output_dir, freeze_id=args.freeze_id)
    write_evaluation_preregistration(args.output_dir, manifest)
    write_script_log(
        args.output_dir,
        "07_freeze_sting_benchmark",
        {
            "created_at_utc": now_utc(),
            "freeze_id": args.freeze_id,
            "required_file_count": len(manifest["required_files"]),
            "no_training": True,
            "no_tuning": True,
            "no_performance_claim": True,
        },
    )
    print(
        json.dumps(
            {
                "freeze_id": manifest["freeze_id"],
                "required_file_count": len(manifest["required_files"]),
                "manifest": "sting_benchmark_freeze_manifest.json",
                "preregistration": "sting_evaluation_preregistration.md",
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
