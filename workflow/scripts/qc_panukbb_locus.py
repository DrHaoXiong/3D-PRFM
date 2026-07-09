#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rpfm.qc import audit_panukbb_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--packed", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--minimum-coverage", type=float, default=0.95)
    parser.add_argument("--max-af-difference", type=float, default=0.10)
    args = parser.parse_args()
    payload = audit_panukbb_bundle(
        request_path=args.request,
        packed_path=args.packed,
        manifest_path=args.manifest,
        output_report=args.report,
        minimum_coverage=args.minimum_coverage,
        max_allele_frequency_difference=args.max_af_difference,
    )
    print(
        json.dumps(
            {
                "passed": payload["passed"],
                "coverage": payload["coverage"],
                "failures": payload["failures"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
