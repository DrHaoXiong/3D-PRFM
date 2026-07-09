#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from rpfm.domain.sting import DEFAULT_OUTPUT_DIR, run_frozen_sting_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the frozen STING/beeSTING non-claiming evaluation sprint. "
            "This compares only distance, ABC, tiered direct ranking, and "
            "degree/depth controls; it does not train, tune, recalibrate, or "
            "emit paper-level performance claims."
        )
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260625)
    parser.add_argument(
        "--freeze-id",
        default="sting_beesting_v2_scaffold_20260625",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decision = run_frozen_sting_evaluation(
        args.output_dir,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        freeze_id=args.freeze_id,
    )
    print(
        json.dumps(
            {
                "decision": decision["overall_decision"],
                "freeze_id": decision["freeze_id"],
                "main_failure_reasons": decision["main_failure_reasons"],
                "report": "sting_evaluation_report.md",
                "decision_json": "sting_evaluation_stop_go_decision.json",
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
