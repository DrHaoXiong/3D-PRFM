from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_7 import (
    V47DenominatorFreezeConfig,
    run_v4_7_denominator_freeze_tapseq_rescue,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run V4.7 denominator freeze and TAP-seq exact-file rescue"
    )
    parser.add_argument(
        "--v46-recommendations",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_6_task_matched_denominator_discovery_20260629/"
            "v4_6_minimal_download_recommendations.tsv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_7_denominator_freeze_tapseq_rescue_20260630"
        ),
    )
    parser.add_argument(
        "--raw-dir",
        default="/mnt/d/3D_RPFM/storage/raw/perturbation_denominator/v4_7_20260630",
    )
    parser.add_argument("--max-auto-download-bytes", type=int, default=250_000_000)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--redownload-mismatched", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_v4_7_denominator_freeze_tapseq_rescue(
        V47DenominatorFreezeConfig(
            v46_recommendations=Path(args.v46_recommendations),
            output_dir=Path(args.output_dir),
            raw_dir=Path(args.raw_dir),
            max_auto_download_bytes=args.max_auto_download_bytes,
            timeout_seconds=args.timeout_seconds,
            redownload_mismatched=args.redownload_mismatched,
        ),
        command=sys.argv,
    )


if __name__ == "__main__":
    main()
