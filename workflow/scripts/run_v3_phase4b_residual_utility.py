#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rpfm.pilot import Phase4bInputs, run_phase4b_residual_utility_gate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 4b residual utility localization and claim viability gate "
            "from frozen v3 GWAS integration outputs."
        )
    )
    parser.add_argument("--gwas-pilot-root", required=True)
    parser.add_argument("--signal-alpha", required=True)
    parser.add_argument("--signal-qc", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--distal-bp-threshold", type=int, default=10_000)
    parser.add_argument("--high-retained-alpha-threshold", type=float, default=0.95)
    parser.add_argument("--low-baseline-top-probability", type=float, default=0.50)
    parser.add_argument("--shift-tv-threshold", type=float, default=0.01)
    parser.add_argument("--entropy-reduction-threshold", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decision = run_phase4b_residual_utility_gate(
        Phase4bInputs(
            gwas_pilot_root=Path(args.gwas_pilot_root),
            signal_alpha=Path(args.signal_alpha),
            signal_qc=Path(args.signal_qc),
            model=Path(args.model),
            output_dir=Path(args.output_dir),
            distal_bp_threshold=args.distal_bp_threshold,
            high_retained_alpha_threshold=args.high_retained_alpha_threshold,
            low_baseline_top_probability=args.low_baseline_top_probability,
            shift_tv_threshold=args.shift_tv_threshold,
            entropy_reduction_threshold=args.entropy_reduction_threshold,
        ),
        command=[
            "run_v3_phase4b_residual_utility.py",
            "--gwas-pilot-root",
            args.gwas_pilot_root,
            "--signal-alpha",
            args.signal_alpha,
            "--signal-qc",
            args.signal_qc,
            "--model",
            args.model,
            "--output-dir",
            args.output_dir,
            "--distal-bp-threshold",
            str(args.distal_bp_threshold),
            "--high-retained-alpha-threshold",
            str(args.high_retained_alpha_threshold),
            "--low-baseline-top-probability",
            str(args.low_baseline_top_probability),
            "--shift-tv-threshold",
            str(args.shift_tv_threshold),
            "--entropy-reduction-threshold",
            str(args.entropy_reduction_threshold),
        ],
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

