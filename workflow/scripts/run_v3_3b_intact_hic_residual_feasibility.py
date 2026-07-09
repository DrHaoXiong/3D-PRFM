#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rpfm.domain.v3_1 import _json_safe
from rpfm.domain.v3_3b import (
    V33BFeasibilityConfig,
    run_v3_3b_intact_hic_residual_feasibility,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run V3.3b intact-HiC-gated residual feasibility diagnostics."
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v3_3b_intact_hic_residual_feasibility_20260629",
    )
    parser.add_argument(
        "--v3-1-root",
        default="/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628",
    )
    parser.add_argument(
        "--selected-contact-pairs",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v3_3_source_aware_contact_gating_final_20260629/"
            "v3_3_selected_primary_contact_pairs.parquet"
        ),
    )
    parser.add_argument("--random-seed", type=int, default=20260629)
    parser.add_argument(
        "--audit-mode",
        choices=["custom", "quick", "standard", "final"],
        default="standard",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=50)
    parser.add_argument("--null-replicates", type=int, default=20)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--l2-penalty", type=float, default=1.0)
    parser.add_argument("--low-baseline-probability-threshold", type=float, default=0.50)
    parser.add_argument("--min-primary-positive-count", type=int, default=100)
    parser.add_argument("--min-primary-nonhit-count", type=int, default=200)
    parser.add_argument("--max-log-loss-delta", type=float, default=0.0)
    parser.add_argument("--max-brier-delta", type=float, default=0.0)
    parser.add_argument("--min-practical-delta-auprc", type=float, default=0.005)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = [
        "run_v3_3b_intact_hic_residual_feasibility.py",
        "--output-dir",
        args.output_dir,
        "--v3-1-root",
        args.v3_1_root,
        "--selected-contact-pairs",
        args.selected_contact_pairs,
        "--random-seed",
        str(args.random_seed),
        "--audit-mode",
        args.audit_mode,
    ]
    decision = run_v3_3b_intact_hic_residual_feasibility(
        V33BFeasibilityConfig(
            output_dir=Path(args.output_dir),
            v3_1_root=Path(args.v3_1_root),
            selected_contact_pairs=Path(args.selected_contact_pairs),
            seed=args.random_seed,
            audit_mode=args.audit_mode,
            bootstrap_replicates=args.bootstrap_replicates,
            null_replicates=args.null_replicates,
            n_folds=args.n_folds,
            l2_penalty=args.l2_penalty,
            low_baseline_probability_threshold=args.low_baseline_probability_threshold,
            min_primary_positive_count=args.min_primary_positive_count,
            min_primary_nonhit_count=args.min_primary_nonhit_count,
            max_log_loss_delta=args.max_log_loss_delta,
            max_brier_delta=args.max_brier_delta,
            min_practical_delta_auprc=args.min_practical_delta_auprc,
        ),
        command=command,
    )
    print(json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
