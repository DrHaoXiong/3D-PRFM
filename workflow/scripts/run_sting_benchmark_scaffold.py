#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rpfm.domain.sting import (
    DEFAULT_NASSER_ABC_MANIFEST,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_STING_ABC_BIOSAMPLES,
    run_scaffold,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full STING/beeSTING scaffold")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--label-file", type=Path, action="append", default=[])
    parser.add_argument(
        "--promoters",
        type=Path,
        default=Path("/mnt/d/3D_RPFM/storage/reference/grch38/gencode_v49/promoters.canonical.parquet"),
    )
    parser.add_argument(
        "--gencode-gtf",
        type=Path,
        default=Path("/mnt/d/3D_RPFM/storage/reference/grch38/gencode_v49/gencode.v49.annotation.gtf.gz"),
    )
    parser.add_argument(
        "--hgnc",
        type=Path,
        default=Path("/mnt/d/3D_RPFM/storage/reference/hgnc/20260623/hgnc_complete_set.txt"),
    )
    parser.add_argument(
        "--chain",
        type=Path,
        default=Path("/mnt/d/3D_RPFM/storage/reference/chains/hg19ToHg38.over.chain.gz"),
    )
    parser.add_argument("--abc-manifest", type=Path, default=DEFAULT_NASSER_ABC_MANIFEST)
    parser.add_argument("--abc-biosample", action="append", default=[])
    parser.add_argument("--no-abc", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    decision = run_scaffold(
        output_dir=args.output_dir,
        label_files=args.label_file,
        promoters_path=args.promoters,
        gencode_gtf=args.gencode_gtf,
        hgnc_path=args.hgnc,
        chain_path=args.chain,
        abc_manifest_path=None if args.no_abc else args.abc_manifest,
        abc_biosamples=args.abc_biosample or list(DEFAULT_STING_ABC_BIOSAMPLES),
        command=sys.argv,
    )
    print("STING/beeSTING benchmark sprint complete.")
    print(f"Output directory:\n{args.output_dir}")
    print(f"Decision:\n{decision['overall_decision']}")
    print(
        "Feasible tasks:\n"
        f"- cCRE-to-gene: {decision['task1_cCRE_gene_ranking']}\n"
        f"- variant-to-gene: {decision['task2_variant_gene_ranking']}\n"
        f"- signal-to-gene: {decision['task3_signal_gene_ranking']}\n"
        f"- abstention: {decision['abstention_evaluation']}\n"
        f"- calibration: {decision['calibration_evaluation']}"
    )
    print("Key files:")
    for name in (
        "data_manifest.tsv",
        "label_registry_sting.parquet",
        "sting_candidate_pairs.parquet",
        "sting_baseline_scores.parquet",
        "sting_benchmark_readiness_report.md",
        "sting_benchmark_gate_decision.json",
    ):
        print(f"- {name}")
    print("Main blockers:")
    for reason in decision["main_failure_reasons"]:
        print(f"- {reason}")
    print("Recommended next sprint:")
    print(json.dumps(decision["minimum_next_steps"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
