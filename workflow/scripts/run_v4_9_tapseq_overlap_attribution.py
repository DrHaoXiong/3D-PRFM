from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_9 import (
    V49TapseqAttributionConfig,
    run_v4_9_tapseq_overlap_attribution,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run V4.9 TAP-seq overlap/support attribution")
    parser.add_argument(
        "--v48-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_8_tapseq_denominator_reconstruction_20260630"
        ),
    )
    parser.add_argument(
        "--candidate-universe",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629/"
            "v4_candidate_universe.parquet"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_9_tapseq_overlap_support_attribution_20260630"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_v4_9_tapseq_overlap_attribution(
        V49TapseqAttributionConfig(
            v48_output_dir=Path(args.v48_output_dir),
            candidate_universe=Path(args.candidate_universe),
            output_dir=Path(args.output_dir),
        ),
        command=sys.argv,
    )


if __name__ == "__main__":
    main()
