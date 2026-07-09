#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_19 import (
    V419QueryObjectiveRescueConfig,
    run_v4_19_query_objective_rescue,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run V4.19 query-level objective rescue using frozen V4.17 scores. "
            "This trains only on development rows and does not download new data."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260701",
    )
    parser.add_argument(
        "--v417-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630",
    )
    parser.add_argument("--random-seed", type=int, default=20260701)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--null-replicates", type=int, default=300)
    parser.add_argument("--l2-penalty", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--min-eval-queries", type=int, default=50)
    parser.add_argument("--min-eval-positive-queries", type=int, default=20)
    parser.add_argument("--min-eval-positive-pairs", type=int, default=20)
    parser.add_argument("--min-eval-nonhit-pairs", type=int, default=200)
    parser.add_argument("--min-improvement-ci-low", type=float, default=0.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = V419QueryObjectiveRescueConfig(
        output_dir=Path(args.output_dir),
        v417_output_dir=Path(args.v417_output_dir),
        random_seed=args.random_seed,
        bootstrap_replicates=args.bootstrap_replicates,
        null_replicates=args.null_replicates,
        l2_penalty=args.l2_penalty,
        max_iter=args.max_iter,
        min_eval_queries=args.min_eval_queries,
        min_eval_positive_queries=args.min_eval_positive_queries,
        min_eval_positive_pairs=args.min_eval_positive_pairs,
        min_eval_nonhit_pairs=args.min_eval_nonhit_pairs,
        min_improvement_ci_low=args.min_improvement_ci_low,
    )
    run_v4_19_query_objective_rescue(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
