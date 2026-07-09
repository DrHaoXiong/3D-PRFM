#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_22 import (
    V422FormalSetEfficiencyConfig,
    run_v4_22_formal_set_efficiency,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run V4.22 formal set-efficiency and abstention-reliability evaluation "
            "with query-level conformal calibration, query bootstrap CIs, and residual "
            "permutation controls."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_22_formal_set_efficiency_20260701",
    )
    parser.add_argument(
        "--v417-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630",
    )
    parser.add_argument(
        "--v419-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260701",
    )
    parser.add_argument(
        "--v421-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_21_matched_coverage_selective_gate_20260701",
    )
    parser.add_argument("--random-seed", type=int, default=20260701)
    parser.add_argument("--bootstrap-replicates", type=int, default=200)
    parser.add_argument("--coverage-grid-min", type=float, default=0.50)
    parser.add_argument("--coverage-grid-max", type=float, default=0.99)
    parser.add_argument("--coverage-grid-step", type=float, default=0.01)
    parser.add_argument("--matched-coverage-tolerance", type=float, default=0.015)
    parser.add_argument("--min-query-count", type=int, default=30)
    parser.add_argument("--min-set-size-reduction", type=float, default=0.05)
    parser.add_argument("--min-top1-delta", type=float, default=0.01)
    parser.add_argument("--ci-alpha", type=float, default=0.05)
    parser.add_argument("--retention-fractions", default="0.10,0.20,0.30,0.50,0.80")
    parser.add_argument("--useful-set-fraction", type=float, default=0.50)
    parser.add_argument("--useful-set-max-size", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    retention_fractions = tuple(
        float(value.strip()) for value in args.retention_fractions.split(",") if value.strip()
    )
    config = V422FormalSetEfficiencyConfig(
        output_dir=Path(args.output_dir),
        v417_output_dir=Path(args.v417_output_dir),
        v419_output_dir=Path(args.v419_output_dir),
        v421_output_dir=Path(args.v421_output_dir),
        random_seed=args.random_seed,
        bootstrap_replicates=args.bootstrap_replicates,
        coverage_grid_min=args.coverage_grid_min,
        coverage_grid_max=args.coverage_grid_max,
        coverage_grid_step=args.coverage_grid_step,
        matched_coverage_tolerance=args.matched_coverage_tolerance,
        min_query_count=args.min_query_count,
        min_set_size_reduction=args.min_set_size_reduction,
        min_top1_delta=args.min_top1_delta,
        ci_alpha=args.ci_alpha,
        retention_fractions=retention_fractions
        or V422FormalSetEfficiencyConfig().retention_fractions,
        useful_set_fraction=args.useful_set_fraction,
        useful_set_max_size=args.useful_set_max_size,
    )
    run_v4_22_formal_set_efficiency(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
