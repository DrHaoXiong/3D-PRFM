#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_20 import V420DecompositionGateConfig, run_v4_20_decomposition_gate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run V4.20 decomposition gate: concentrated evidence, conformal set-valued "
            "assignment, fair denominator, pair-vs-query and harm attribution."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_20_decomposition_gate_20260701",
    )
    parser.add_argument(
        "--v417-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630",
    )
    parser.add_argument(
        "--v419-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260701",
    )
    parser.add_argument("--target-coverages", default="0.80,0.90,0.95")
    parser.add_argument("--min-concentrated-queries", type=int, default=50)
    parser.add_argument("--min-concentrated-positive-queries", type=int, default=20)
    parser.add_argument("--useful-set-fraction", type=float, default=0.50)
    parser.add_argument("--useful-set-max-size", type=int, default=5)
    parser.add_argument("--weak-baseline-gap-quantile", type=float, default=0.50)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    target_coverages = tuple(
        float(value.strip()) for value in args.target_coverages.split(",") if value.strip()
    )
    config = V420DecompositionGateConfig(
        output_dir=Path(args.output_dir),
        v417_output_dir=Path(args.v417_output_dir),
        v419_output_dir=Path(args.v419_output_dir),
        target_coverages=target_coverages or V420DecompositionGateConfig().target_coverages,
        min_concentrated_queries=args.min_concentrated_queries,
        min_concentrated_positive_queries=args.min_concentrated_positive_queries,
        useful_set_fraction=args.useful_set_fraction,
        useful_set_max_size=args.useful_set_max_size,
        weak_baseline_gap_quantile=args.weak_baseline_gap_quantile,
    )
    run_v4_20_decomposition_gate(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
