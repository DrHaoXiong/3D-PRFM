#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_23 import (
    V423ConformalRiskControlConfig,
    run_v4_23_conformal_risk_control,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run V4.23 Mondrian split-conformal coverage and Learn-then-Test selective "
            "risk control, with a matched-guarantee-level efficiency comparison against "
            "the frozen distance/ABC baseline. See "
            "docs/v4_23_conformal_risk_control_preregistration_20260711.md."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_23_conformal_risk_control_20260711",
    )
    parser.add_argument(
        "--v417-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630",
    )
    parser.add_argument(
        "--v419-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260701",
    )
    parser.add_argument("--random-seed", type=int, default=20260711)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--target-coverage", type=float, default=0.90)
    parser.add_argument("--matched-coverage-tolerance", type=float, default=0.08)
    parser.add_argument("--target-selective-risk", type=float, default=0.20)
    parser.add_argument("--risk-control-delta", type=float, default=0.10)
    parser.add_argument("--lambda-grid-size", type=int, default=21)
    parser.add_argument("--family-wise-alpha", type=float, default=0.05)
    parser.add_argument("--guarantee-check-alpha", type=float, default=0.01)
    parser.add_argument("--min-calibration-query-count", type=int, default=20)
    parser.add_argument("--min-evaluation-query-count", type=int, default=20)
    parser.add_argument(
        "--track-b-source-id",
        default="",
        help=(
            "Identifier of the pre-registered Track B dataset this run's score table was "
            "built from; leave empty for the frozen V4.17/V4.19 K562 table only."
        ),
    )
    parser.add_argument(
        "--track-b-sources-exhausted",
        action="store_true",
        help=(
            "Set once every pre-registered Track B source in Sec. 5 of the "
            "pre-registration document has been run through this gate at least once."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = V423ConformalRiskControlConfig(
        output_dir=Path(args.output_dir),
        v417_output_dir=Path(args.v417_output_dir),
        v419_output_dir=Path(args.v419_output_dir),
        random_seed=args.random_seed,
        bootstrap_replicates=args.bootstrap_replicates,
        target_coverage=args.target_coverage,
        matched_coverage_tolerance=args.matched_coverage_tolerance,
        target_selective_risk=args.target_selective_risk,
        risk_control_delta=args.risk_control_delta,
        lambda_grid_size=args.lambda_grid_size,
        family_wise_alpha=args.family_wise_alpha,
        guarantee_check_alpha=args.guarantee_check_alpha,
        min_calibration_query_count=args.min_calibration_query_count,
        min_evaluation_query_count=args.min_evaluation_query_count,
        track_b_source_id=args.track_b_source_id,
        track_b_sources_exhausted=args.track_b_sources_exhausted,
    )
    run_v4_23_conformal_risk_control(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
