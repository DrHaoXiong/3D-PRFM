#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rpfm.pilot import Phase4bSanityInputs, run_phase4b_sanity_audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 4b-sanity residual artifact and evaluation contamination audit "
            "from frozen v3 GWAS/Phase4b outputs."
        )
    )
    parser.add_argument("--gwas-pilot-root", required=True)
    parser.add_argument("--phase4b-root", required=True)
    parser.add_argument("--signal-alpha", required=True)
    parser.add_argument("--signal-qc", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--random-seed", type=int, default=20260628)
    parser.add_argument("--spike-size", type=float, default=3.0)
    parser.add_argument("--shift-tv-threshold", type=float, default=0.01)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decision = run_phase4b_sanity_audit(
        Phase4bSanityInputs(
            gwas_pilot_root=Path(args.gwas_pilot_root),
            phase4b_root=Path(args.phase4b_root),
            signal_alpha=Path(args.signal_alpha),
            signal_qc=Path(args.signal_qc),
            model=Path(args.model),
            output_dir=Path(args.output_dir),
            random_seed=args.random_seed,
            spike_size=args.spike_size,
            shift_tv_threshold=args.shift_tv_threshold,
        ),
        command=[
            "run_v3_phase4b_sanity_audit.py",
            "--gwas-pilot-root",
            args.gwas_pilot_root,
            "--phase4b-root",
            args.phase4b_root,
            "--signal-alpha",
            args.signal_alpha,
            "--signal-qc",
            args.signal_qc,
            "--model",
            args.model,
            "--output-dir",
            args.output_dir,
            "--random-seed",
            str(args.random_seed),
            "--spike-size",
            str(args.spike_size),
            "--shift-tv-threshold",
            str(args.shift_tv_threshold),
        ],
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

