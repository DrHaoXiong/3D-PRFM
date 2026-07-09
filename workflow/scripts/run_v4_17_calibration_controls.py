#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_17 import (
    V417CalibrationControlsConfig,
    run_v4_17_calibration_controls,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run V4.17 development-only calibration, source/artifact controls, "
            "and residual contribution attribution on frozen V4.15 scores."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630",
    )
    parser.add_argument(
        "--v415-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_15_nonclaiming_evaluation_scaffold_20260630",
    )
    parser.add_argument("--random-seed", type=int, default=20260630)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--null-replicates", type=int, default=300)
    parser.add_argument("--residual-l2-penalty", type=float, default=1.0)
    parser.add_argument("--min-eval-positive-pairs", type=int, default=20)
    parser.add_argument("--min-eval-nonhit-pairs", type=int, default=200)
    parser.add_argument("--max-calibrated-logloss-worsening-ci", type=float, default=0.005)
    parser.add_argument("--max-calibrated-brier-worsening-ci", type=float, default=0.002)
    parser.add_argument("--min-no-source-count-retention-fraction", type=float, default=0.70)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = V417CalibrationControlsConfig(
        output_dir=Path(args.output_dir),
        v415_output_dir=Path(args.v415_output_dir),
        random_seed=args.random_seed,
        bootstrap_replicates=args.bootstrap_replicates,
        null_replicates=args.null_replicates,
        residual_l2_penalty=args.residual_l2_penalty,
        min_eval_positive_pairs=args.min_eval_positive_pairs,
        min_eval_nonhit_pairs=args.min_eval_nonhit_pairs,
        max_calibrated_logloss_worsening_ci=args.max_calibrated_logloss_worsening_ci,
        max_calibrated_brier_worsening_ci=args.max_calibrated_brier_worsening_ci,
        min_no_source_count_retention_fraction=args.min_no_source_count_retention_fraction,
    )
    run_v4_17_calibration_controls(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
