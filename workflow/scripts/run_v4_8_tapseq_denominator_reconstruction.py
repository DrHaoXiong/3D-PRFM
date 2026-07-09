from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_8 import (
    V48TapseqDenominatorConfig,
    run_v4_8_tapseq_denominator_reconstruction,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run V4.8 TAP-seq denominator reconstruction")
    parser.add_argument(
        "--v47-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_7_denominator_freeze_tapseq_rescue_20260630"
        ),
    )
    parser.add_argument(
        "--v47-raw-dir",
        default="/mnt/d/3D_RPFM/storage/raw/perturbation_denominator/v4_7_20260630",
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
            "v4_8_tapseq_denominator_reconstruction_20260630"
        ),
    )
    parser.add_argument("--min-positive-pairs", type=int, default=20)
    parser.add_argument("--min-assayed-nonhit-pairs", type=int, default=200)
    parser.add_argument("--min-direct-supported-positive-pairs", type=int, default=50)
    parser.add_argument("--min-direct-supported-nonhit-pairs", type=int, default=200)
    parser.add_argument("--min-direct-supported-query-fraction", type=float, default=0.05)
    parser.add_argument("--min-multi-gene-direct-supported-queries", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_v4_8_tapseq_denominator_reconstruction(
        V48TapseqDenominatorConfig(
            v47_output_dir=Path(args.v47_output_dir),
            v47_raw_dir=Path(args.v47_raw_dir),
            candidate_universe=Path(args.candidate_universe),
            output_dir=Path(args.output_dir),
            min_positive_pairs=args.min_positive_pairs,
            min_assayed_nonhit_pairs=args.min_assayed_nonhit_pairs,
            min_direct_supported_positive_pairs=args.min_direct_supported_positive_pairs,
            min_direct_supported_nonhit_pairs=args.min_direct_supported_nonhit_pairs,
            min_direct_supported_query_fraction=args.min_direct_supported_query_fraction,
            min_multi_gene_direct_supported_queries=args.min_multi_gene_direct_supported_queries,
        ),
        command=sys.argv,
    )


if __name__ == "__main__":
    main()
