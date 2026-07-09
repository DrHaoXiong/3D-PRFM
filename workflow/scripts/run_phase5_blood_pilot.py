#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rpfm.pilot import Phase5Config, run_blood_trait_pilot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the frozen-model Phase 5 blood-trait pilot")
    parser.add_argument("--signal-alpha", type=Path, required=True)
    parser.add_argument("--signal-qc", type=Path, required=True)
    parser.add_argument("--path-build-root", type=Path, required=True)
    parser.add_argument("--onekg-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--random-seed", type=int, default=20260620)
    parser.add_argument("--depth-permutations", type=int, default=500)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run_blood_trait_pilot(
        Phase5Config(
            signal_alpha=args.signal_alpha,
            signal_qc=args.signal_qc,
            path_build_root=args.path_build_root,
            onekg_root=args.onekg_root,
            model=args.model,
            output_dir=args.output_dir,
            random_seed=args.random_seed,
            depth_permutations=args.depth_permutations,
        )
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
