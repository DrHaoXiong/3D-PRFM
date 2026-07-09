#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_11 import V411Re2GContactRescueConfig, run_v4_11_re2g_contact_file_rescue


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run V4.11 exact-file rE2G/contact rescue dry-run without downloading data."
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_11_re2g_contact_file_rescue_dryrun_20260630",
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
        "--local-re2g-dir",
        default="/mnt/d/3D_RPFM/storage/raw/regulatory/encode_re2g_k562_v4_11",
    )
    parser.add_argument(
        "--local-contact-dir",
        default="/mnt/d/3D_RPFM/storage/raw/regulatory/encode_k562_contact_v3_2b",
    )
    parser.add_argument("--encode-re2g-annotation", default="ENCSR171UQE")
    parser.add_argument("--encode-contact-experiment", default="ENCSR479XDG")
    args = parser.parse_args(argv)
    config = V411Re2GContactRescueConfig(
        output_dir=Path(args.output_dir),
        v48_output_dir=Path(args.v48_output_dir),
        v410_output_dir=Path(args.v410_output_dir),
        local_re2g_dir=Path(args.local_re2g_dir),
        local_contact_dir=Path(args.local_contact_dir),
        encode_re2g_annotation=args.encode_re2g_annotation,
        encode_contact_experiment=args.encode_contact_experiment,
    )
    run_v4_11_re2g_contact_file_rescue(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
