#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rpfm.domain.v3_1 import _json_safe
from rpfm.domain.v3_3 import V33SourceAwareConfig, run_v3_3_source_aware_contact_gating


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run V3.3 source-aware contact gating diagnostics."
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v3_3_source_aware_contact_gating_20260629",
    )
    parser.add_argument(
        "--v3-1-root",
        default="/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628",
    )
    parser.add_argument(
        "--primary-contact-pairs",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v3_2_evidence_label_rescue_20260628/"
            "v3_2b_primary_contact_pair_scores.parquet"
        ),
    )
    parser.add_argument("--random-seed", type=int, default=20260629)
    parser.add_argument(
        "--audit-mode",
        choices=["custom", "quick", "standard", "final"],
        default="standard",
    )
    parser.add_argument("--null-replicates", type=int, default=20)
    parser.add_argument("--min-source-supported-positives", type=int, default=50)
    parser.add_argument("--min-source-supported-nonhits", type=int, default=200)
    parser.add_argument("--min-source-nonzero-rate", type=float, default=0.01)
    parser.add_argument("--min-conditional-delta-auprc", type=float, default=0.005)
    parser.add_argument("--collinearity-threshold", type=float, default=0.90)
    parser.add_argument("--max-log-loss-delta", type=float, default=0.0)
    parser.add_argument("--max-brier-delta", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = [
        "run_v3_3_source_aware_contact_gating.py",
        "--output-dir",
        args.output_dir,
        "--v3-1-root",
        args.v3_1_root,
        "--primary-contact-pairs",
        args.primary_contact_pairs,
        "--random-seed",
        str(args.random_seed),
        "--audit-mode",
        args.audit_mode,
    ]
    decision = run_v3_3_source_aware_contact_gating(
        V33SourceAwareConfig(
            output_dir=Path(args.output_dir),
            v3_1_root=Path(args.v3_1_root),
            primary_contact_pairs=Path(args.primary_contact_pairs),
            seed=args.random_seed,
            audit_mode=args.audit_mode,
            null_replicates=args.null_replicates,
            min_source_supported_positives=args.min_source_supported_positives,
            min_source_supported_nonhits=args.min_source_supported_nonhits,
            min_source_nonzero_rate=args.min_source_nonzero_rate,
            min_conditional_delta_auprc=args.min_conditional_delta_auprc,
            collinearity_threshold=args.collinearity_threshold,
            max_log_loss_delta=args.max_log_loss_delta,
            max_brier_delta=args.max_brier_delta,
        ),
        command=command,
    )
    print(json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
