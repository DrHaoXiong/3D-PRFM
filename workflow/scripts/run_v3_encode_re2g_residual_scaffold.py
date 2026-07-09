#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from rpfm.domain.encode_re2g import DEFAULT_OUTPUT_DIR, run_encode_re2g_residual_scaffold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download/freeze the ENCODE-rE2G CRISPR denominator, train the v3 "
            "baseline-plus-gated-residual offset model, and emit GO/PARTIAL_GO/NO_GO."
        )
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--random-seed", type=int, default=20260628)
    parser.add_argument("--residual-l2-penalty", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decision = run_encode_re2g_residual_scaffold(
        output_dir=args.output_dir,
        seed=args.random_seed,
        residual_l2_penalty=args.residual_l2_penalty,
        command=[
            "run_v3_encode_re2g_residual_scaffold.py",
            "--output-dir",
            args.output_dir,
            "--random-seed",
            str(args.random_seed),
            "--residual-l2-penalty",
            str(args.residual_l2_penalty),
        ],
    )
    print(
        json.dumps(
            {
                "decision": decision["overall_decision"],
                "main_failure_reasons": decision.get("main_failure_reasons", []),
                "output_dir": args.output_dir,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
