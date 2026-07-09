from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_5 import V45MpraGeneBridgeConfig, run_v4_5_mpra_to_gene_bridge_audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run V4.5 MPRA-to-gene bridge audit")
    parser.add_argument(
        "--mpra-registry",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_3_mpra_variant_effect_denominator_rescue_20260629/"
            "v4_3_mpravardb_variant_effect_registry.parquet"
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
        "--qtl-checksum-manifest",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v4_2c_qtl_credible_set_freeze_20260629/"
            "v4_2c_checksum_manifest.tsv"
        ),
    )
    parser.add_argument(
        "--v44-candidate-overlap",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v4_4_mpra_overlap_audit_20260629/"
            "v4_4_mpra_candidate_query_overlap.tsv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_5_mpra_to_gene_bridge_audit_20260629",
    )
    parser.add_argument("--max-qtl-files", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_v4_5_mpra_to_gene_bridge_audit(
        V45MpraGeneBridgeConfig(
            mpra_registry=Path(args.mpra_registry),
            candidate_universe=Path(args.candidate_universe),
            abc_overlap_registry=Path(args.abc_overlap_registry),
            qtl_checksum_manifest=Path(args.qtl_checksum_manifest),
            v44_candidate_overlap=Path(args.v44_candidate_overlap),
            output_dir=Path(args.output_dir),
            max_qtl_files=args.max_qtl_files,
        ),
        command=sys.argv,
    )


if __name__ == "__main__":
    main()
