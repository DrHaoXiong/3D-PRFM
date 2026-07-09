#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rpfm.pilot import V3GwasInputs, run_v3_gwas_integration_pilot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Integrate the frozen v3 ENCODE-rE2G residual artifact into existing "
            "SuSiE/path-graph signals and emit diagnostic baseline-vs-residual shifts."
        )
    )
    parser.add_argument("--signal-alpha", required=True)
    parser.add_argument("--signal-qc", required=True)
    parser.add_argument("--path-build-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-signals", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decision = run_v3_gwas_integration_pilot(
        V3GwasInputs(
            signal_alpha=Path(args.signal_alpha),
            signal_qc=Path(args.signal_qc),
            path_build_root=Path(args.path_build_root),
            model=Path(args.model),
            output_dir=Path(args.output_dir),
            max_signals=args.max_signals,
        ),
        command=[
            "run_v3_gwas_integration_pilot.py",
            "--signal-alpha",
            args.signal_alpha,
            "--signal-qc",
            args.signal_qc,
            "--path-build-root",
            args.path_build_root,
            "--model",
            args.model,
            "--output-dir",
            args.output_dir,
            *(["--max-signals", str(args.max_signals)] if args.max_signals is not None else []),
        ],
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
