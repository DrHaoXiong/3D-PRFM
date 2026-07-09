from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_2b import (
    V42BQtlMpraDryRunConfig,
    run_v4_2b_qtl_mpra_file_selection_dry_run,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run V4.2b QTL/MPRA exact-file-selection dry-run"
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_2b_qtl_mpra_file_selection_dryrun_20260629"
        ),
    )
    parser.add_argument("--skip-primary-size-probe", action="store_true")
    parser.add_argument("--probe-secondary-size", action="store_true")
    parser.add_argument("--probe-optional-lbf-sizes", action="store_true")
    parser.add_argument("--max-auto-download-bytes", type=int, default=5_000_000_000)
    parser.add_argument("--size-probe-workers", type=int, default=8)
    parser.add_argument("--size-probe-retries", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_v4_2b_qtl_mpra_file_selection_dry_run(
        V42BQtlMpraDryRunConfig(
            output_dir=Path(args.output_dir),
            probe_primary_qtl_sizes=not args.skip_primary_size_probe,
            probe_secondary_qtl_sizes=args.probe_secondary_size,
            probe_optional_lbf_sizes=args.probe_optional_lbf_sizes,
            max_auto_download_bytes=args.max_auto_download_bytes,
            size_probe_workers=args.size_probe_workers,
            size_probe_retries=args.size_probe_retries,
        ),
        command=sys.argv,
    )


if __name__ == "__main__":
    main()
