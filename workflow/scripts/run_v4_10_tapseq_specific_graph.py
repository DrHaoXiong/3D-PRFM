#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpfm.domain.v4_10 import V410TapseqSpecificGraphConfig, run_v4_10_tapseq_specific_graph


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the V4.10 TAP-seq-specific candidate graph and identifiability gate."
    )
    parser.add_argument(
        "--v48-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_8_tapseq_denominator_reconstruction_20260630",
    )
    parser.add_argument(
        "--nasser-root",
        default="/mnt/d/3D_RPFM/storage/raw/regulatory/nasser_2021/ABC-Output",
    )
    parser.add_argument(
        "--encode-contact-dir",
        default="/mnt/d/3D_RPFM/storage/raw/regulatory/encode_k562_contact_v3_2b",
    )
    parser.add_argument(
        "--engreitz-k562-label-file",
        default=(
            "/mnt/d/3D_RPFM/storage/raw/perturbation_denominator/v4_7_20260630/"
            "engreitz_crispr_comparison/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_10_tapseq_specific_candidate_graph_20260630",
    )
    parser.add_argument(
        "--nasser-contexts",
        default=",".join(V410TapseqSpecificGraphConfig().nasser_contexts),
    )
    parser.add_argument("--promoter-window-bp", type=int, default=2000)
    args = parser.parse_args(argv)
    contexts = tuple(value.strip() for value in args.nasser_contexts.split(",") if value.strip())
    config = V410TapseqSpecificGraphConfig(
        v48_output_dir=Path(args.v48_output_dir),
        nasser_root=Path(args.nasser_root),
        encode_contact_dir=Path(args.encode_contact_dir),
        engreitz_k562_label_file=Path(args.engreitz_k562_label_file),
        output_dir=Path(args.output_dir),
        nasser_contexts=contexts or V410TapseqSpecificGraphConfig().nasser_contexts,
        promoter_window_bp=args.promoter_window_bp,
    )
    run_v4_10_tapseq_specific_graph(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
