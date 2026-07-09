#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_12 import V412Re2GTwoStageRescueConfig, run_v4_12_re2g_two_stage_rescue


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run V4.12 primary rE2G download plus conditional full-score sensitivity rescue."
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_12_re2g_two_stage_tapseq_rescue_20260630",
    )
    parser.add_argument(
        "--v48-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_8_tapseq_denominator_reconstruction_20260630",
    )
    parser.add_argument(
        "--v410-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_10_tapseq_specific_candidate_graph_20260630",
    )
    parser.add_argument(
        "--v411-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_11_re2g_contact_file_rescue_dryrun_20260630",
    )
    parser.add_argument(
        "--download-dir",
        default="/mnt/d/3D_RPFM/storage/raw/regulatory/encode_re2g_k562_v4_12",
    )
    args = parser.parse_args(argv)
    config = V412Re2GTwoStageRescueConfig(
        output_dir=Path(args.output_dir),
        v48_output_dir=Path(args.v48_output_dir),
        v410_output_dir=Path(args.v410_output_dir),
        v411_output_dir=Path(args.v411_output_dir),
        download_dir=Path(args.download_dir),
    )
    run_v4_12_re2g_two_stage_rescue(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
