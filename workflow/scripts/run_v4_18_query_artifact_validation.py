#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_18 import (
    V418QueryArtifactValidationConfig,
    run_v4_18_query_artifact_validation,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run V4.18 query-level evaluation, query-fixed artifact controls, "
            "and external/contact/GWAS readiness registries on frozen V4.17 scores."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_18_query_artifact_validation_20260701",
    )
    parser.add_argument(
        "--v417-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630",
    )
    parser.add_argument("--storage-root", default="/mnt/d/3D_RPFM/storage")
    parser.add_argument("--random-seed", type=int, default=20260701)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--null-replicates", type=int, default=300)
    parser.add_argument("--min-eval-queries", type=int, default=50)
    parser.add_argument("--min-eval-positive-queries", type=int, default=20)
    parser.add_argument("--min-eval-positive-pairs", type=int, default=20)
    parser.add_argument("--min-eval-nonhit-pairs", type=int, default=200)
    parser.add_argument("--query-metric-tolerance", type=float, default=0.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = V418QueryArtifactValidationConfig(
        output_dir=Path(args.output_dir),
        v417_output_dir=Path(args.v417_output_dir),
        storage_root=Path(args.storage_root),
        random_seed=args.random_seed,
        bootstrap_replicates=args.bootstrap_replicates,
        null_replicates=args.null_replicates,
        min_eval_queries=args.min_eval_queries,
        min_eval_positive_queries=args.min_eval_positive_queries,
        min_eval_positive_pairs=args.min_eval_positive_pairs,
        min_eval_nonhit_pairs=args.min_eval_nonhit_pairs,
        query_metric_tolerance=args.query_metric_tolerance,
    )
    run_v4_18_query_artifact_validation(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
