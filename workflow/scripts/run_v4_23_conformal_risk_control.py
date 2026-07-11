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
        default="/mnt/d/3D_RPFM/storage/processed/v4_23_conformal_risk_control_20260711_r1_r5_complete",
    )
    parser.add_argument(
        "--v417-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630",
    )
    parser.add_argument(
        "--v419-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260711_lineage",
    )
    parser.add_argument(
        "--ledger-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_23_track_b_ledger_20260711",
    )
    parser.add_argument(
        "--track-b-source-id",
        default="",
        help=(
            "Identifier of the pre-registered Track B dataset this run's score table was "
            "built from; leave empty for the frozen V4.17/V4.19 K562 table only."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = V423ConformalRiskControlConfig(
        output_dir=Path(args.output_dir),
        v417_output_dir=Path(args.v417_output_dir),
        v419_output_dir=Path(args.v419_output_dir),
        ledger_dir=Path(args.ledger_dir),
        track_b_source_id=args.track_b_source_id,
    )
    run_v4_23_conformal_risk_control(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
