from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_6 import (
    V46TaskMatchedDiscoveryConfig,
    run_v4_6_task_matched_denominator_discovery,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run V4.6 task-matched perturbation denominator discovery"
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_6_task_matched_denominator_discovery_20260629"
        ),
    )
    parser.add_argument("--skip-network-probe", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=25)
    parser.add_argument("--max-auto-download-bytes", type=int, default=250_000_000)
    parser.add_argument("--min-ready-positives", type=int, default=100)
    parser.add_argument("--min-ready-nonhits", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_v4_6_task_matched_denominator_discovery(
        V46TaskMatchedDiscoveryConfig(
            output_dir=Path(args.output_dir),
            network_probe=not args.skip_network_probe,
            timeout_seconds=args.timeout_seconds,
            max_auto_download_bytes=args.max_auto_download_bytes,
            min_ready_positives=args.min_ready_positives,
            min_ready_nonhits=args.min_ready_nonhits,
        ),
        command=sys.argv,
    )


if __name__ == "__main__":
    main()
