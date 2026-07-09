from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_2c import V42CQtlFreezeConfig, run_v4_2c_qtl_credible_set_freeze


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run V4.2c QTL credible-set download/freeze"
    )
    parser.add_argument(
        "--selection-manifest",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_2b_qtl_mpra_file_selection_dryrun_20260629/"
            "v4_2b_exact_file_selection_manifest.tsv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_2c_qtl_credible_set_freeze_20260629",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-file-bytes", type=int, default=5_000_000_000)
    parser.add_argument("--redownload-mismatched", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_v4_2c_qtl_credible_set_freeze(
        V42CQtlFreezeConfig(
            selection_manifest=Path(args.selection_manifest),
            output_dir=Path(args.output_dir),
            workers=args.workers,
            retries=args.retries,
            max_file_bytes=args.max_file_bytes,
            redownload_mismatched=args.redownload_mismatched,
        ),
        command=sys.argv,
    )


if __name__ == "__main__":
    main()
