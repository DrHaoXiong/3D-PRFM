#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rpfm.domain.v3_1 import _json_safe
from rpfm.domain.v3_2 import V32IdentifiabilityConfig, run_v3_2_identifiability_rescue


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the v3.2 contact/context identifiability rescue audit."
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v3_2_identifiability_rescue_20260628",
    )
    parser.add_argument(
        "--v3-1-root",
        default="/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628",
    )
    parser.add_argument("--rescued-contact-pairs", default=None)
    parser.add_argument("--random-seed", type=int, default=20260628)
    parser.add_argument(
        "--audit-mode",
        choices=["custom", "quick", "standard", "final"],
        default="custom",
        help="preset null/bootstrap replicate counts; custom preserves explicit replicate arguments",
    )
    parser.add_argument("--null-replicates", type=int, default=20)
    parser.add_argument("--bootstrap-replicates", type=int, default=100)
    parser.add_argument("--min-contact-supported-positives", type=int, default=50)
    parser.add_argument("--min-contact-supported-nonhits", type=int, default=200)
    parser.add_argument("--min-direct-supported-query-fraction", type=float, default=0.05)
    parser.add_argument("--min-distal-contact-supported-positives", type=int, default=20)
    parser.add_argument("--min-primary-positive-count", type=int, default=100)
    parser.add_argument("--max-delta-auprc-ci-width", type=float, default=0.05)
    parser.add_argument("--collinearity-threshold", type=float, default=0.90)
    parser.add_argument("--min-feature-nonzero-rate", type=float, default=0.01)
    parser.add_argument("--run-formal-evaluation", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = [
        "run_v3_2_identifiability_rescue.py",
        "--output-dir",
        args.output_dir,
        "--v3-1-root",
        args.v3_1_root,
        "--random-seed",
        str(args.random_seed),
        "--audit-mode",
        args.audit_mode,
        "--null-replicates",
        str(args.null_replicates),
        "--bootstrap-replicates",
        str(args.bootstrap_replicates),
    ]
    decision = run_v3_2_identifiability_rescue(
        V32IdentifiabilityConfig(
            output_dir=Path(args.output_dir),
            v3_1_root=Path(args.v3_1_root),
            rescued_contact_pairs=Path(args.rescued_contact_pairs) if args.rescued_contact_pairs else None,
            seed=args.random_seed,
            audit_mode=args.audit_mode,
            null_replicates=args.null_replicates,
            bootstrap_replicates=args.bootstrap_replicates,
            min_contact_supported_positives=args.min_contact_supported_positives,
            min_contact_supported_nonhits=args.min_contact_supported_nonhits,
            min_direct_supported_query_fraction=args.min_direct_supported_query_fraction,
            min_distal_contact_supported_positives=args.min_distal_contact_supported_positives,
            min_primary_positive_count=args.min_primary_positive_count,
            max_delta_auprc_ci_width=args.max_delta_auprc_ci_width,
            collinearity_threshold=args.collinearity_threshold,
            min_feature_nonzero_rate=args.min_feature_nonzero_rate,
            run_formal_evaluation=args.run_formal_evaluation,
        ),
        command=command,
    )
    print(json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
