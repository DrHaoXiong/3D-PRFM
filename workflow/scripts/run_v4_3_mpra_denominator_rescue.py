from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_3 import (
    V43MpraDenominatorConfig,
    run_v4_3_mpra_variant_effect_denominator_rescue,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run V4.3 MPRA / variant-effect denominator rescue"
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_3_mpra_variant_effect_denominator_rescue_20260629"
        ),
    )
    parser.add_argument(
        "--raw-dir",
        default="/mnt/d/3D_RPFM/storage/raw/variant_effect/mpra/ucsc_mpravardb/hg38",
    )
    parser.add_argument("--tool-path", default="/mnt/d/3D_RPFM/storage/tools/ucsc/bigBedToBed")
    parser.add_argument("--max-auto-download-bytes", type=int, default=100_000_000)
    parser.add_argument("--retries", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_v4_3_mpra_variant_effect_denominator_rescue(
        V43MpraDenominatorConfig(
            output_dir=Path(args.output_dir),
            raw_dir=Path(args.raw_dir),
            tool_path=Path(args.tool_path),
            max_auto_download_bytes=args.max_auto_download_bytes,
            retries=args.retries,
        ),
        command=sys.argv,
    )


if __name__ == "__main__":
    main()
