#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rpfm.domain.v3_1 import V31SprintConfig, _json_safe, run_v3_1_residual_decontamination_sprint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the v3.1 residual artifact decontamination diagnostic sprint."
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--previous-v3-root",
        default="/mnt/d/3D_RPFM/storage/processed/v3_encode_re2g_residual_20260628",
    )
    parser.add_argument(
        "--gwas-pilot-root",
        default="/mnt/d/3D_RPFM/storage/processed/v3_gwas_integration_pilot_20260628",
    )
    parser.add_argument(
        "--signal-alpha",
        default="/mnt/d/3D_RPFM/storage/processed/finemap/polyfun_ukbb_schema2/pilot_20260623/signal_alpha.parquet",
    )
    parser.add_argument(
        "--signal-qc",
        default="/mnt/d/3D_RPFM/storage/processed/finemap/polyfun_ukbb_schema2/pilot_20260623/signal_qc.parquet",
    )
    parser.add_argument("--random-seed", type=int, default=20260628)
    parser.add_argument("--residual-l2-penalty", type=float, default=1.0)
    parser.add_argument("--query-min-direct-candidates", type=int, default=2)
    parser.add_argument("--query-min-direct-fraction", type=float, default=0.05)
    parser.add_argument("--null-replicates", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decision = run_v3_1_residual_decontamination_sprint(
        V31SprintConfig(
            output_dir=Path(args.output_dir),
            previous_v3_root=Path(args.previous_v3_root),
            gwas_pilot_root=Path(args.gwas_pilot_root),
            signal_alpha=Path(args.signal_alpha),
            signal_qc=Path(args.signal_qc),
            seed=args.random_seed,
            residual_l2_penalty=args.residual_l2_penalty,
            query_min_direct_candidates=args.query_min_direct_candidates,
            query_min_direct_fraction=args.query_min_direct_fraction,
            null_replicates=args.null_replicates,
        ),
        command=[
            "run_v3_1_residual_decontamination_sprint.py",
            "--output-dir",
            args.output_dir,
            "--previous-v3-root",
            args.previous_v3_root,
            "--gwas-pilot-root",
            args.gwas_pilot_root,
            "--signal-alpha",
            args.signal_alpha,
            "--signal-qc",
            args.signal_qc,
            "--random-seed",
            str(args.random_seed),
            "--residual-l2-penalty",
            str(args.residual_l2_penalty),
            "--query-min-direct-candidates",
            str(args.query_min_direct_candidates),
            "--query-min-direct-fraction",
            str(args.query_min_direct_fraction),
            "--null-replicates",
            str(args.null_replicates),
        ],
    )
    print(json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
