from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_4 import V44MpraOverlapConfig, run_v4_4_mpra_overlap_audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run V4.4 MPRA overlap audit")
    parser.add_argument(
        "--mpra-registry",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_3_mpra_variant_effect_denominator_rescue_20260629/"
            "v4_3_mpravardb_variant_effect_registry.parquet"
        ),
    )
    parser.add_argument(
        "--signal-alpha",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/finemap/"
            "polyfun_ukbb_schema2/pilot_20260623/signal_alpha.parquet"
        ),
    )
    parser.add_argument(
        "--candidate-universe",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629/"
            "v4_candidate_universe.parquet"
        ),
    )
    parser.add_argument(
        "--abc-overlap-registry",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v4_1_identifiability_data_rescue_20260629/"
            "v4_1_abc_overlap_pair_registry.parquet"
        ),
    )
    parser.add_argument(
        "--sting-queries",
        default="/mnt/d/3D_RPFM/storage/processed/v2_sting_benchmark_20260625/sting_queries.parquet",
    )
    parser.add_argument(
        "--sting-pairs",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v2_sting_benchmark_20260625/"
            "sting_candidate_pairs.parquet"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_4_mpra_overlap_audit_20260629",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_v4_4_mpra_overlap_audit(
        V44MpraOverlapConfig(
            mpra_registry=Path(args.mpra_registry),
            signal_alpha=Path(args.signal_alpha),
            candidate_universe=Path(args.candidate_universe),
            abc_overlap_registry=Path(args.abc_overlap_registry),
            sting_queries=Path(args.sting_queries),
            sting_pairs=Path(args.sting_pairs),
            output_dir=Path(args.output_dir),
        ),
        command=sys.argv,
    )


if __name__ == "__main__":
    main()
