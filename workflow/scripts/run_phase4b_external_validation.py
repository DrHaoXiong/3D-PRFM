#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from rpfm.domain import evaluate_external_pairs, write_external_validation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sealed Phase 4b external validation")
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--model-artifact", type=Path, required=True)
    parser.add_argument("--domain-reference", type=Path, required=True)
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--validation-name", required=True)
    parser.add_argument("--exposure-status", required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--random-seed", type=int, default=20260620)
    parser.add_argument("--min-confirmatory-positive-pairs", type=int, default=20)
    parser.add_argument("--min-confirmatory-nonhit-pairs", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pairs = pd.read_parquet(args.pairs)
    candidates, metrics, risk, bootstrap, summary = evaluate_external_pairs(
        pairs,
        model_artifact_path=args.model_artifact,
        domain_reference_path=args.domain_reference,
        freeze_manifest_path=args.freeze_manifest,
        validation_name=args.validation_name,
        exposure_status=args.exposure_status,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.random_seed,
        min_confirmatory_positive_pairs=args.min_confirmatory_positive_pairs,
        min_confirmatory_nonhit_pairs=args.min_confirmatory_nonhit_pairs,
    )
    write_external_validation(
        candidates,
        metrics,
        risk,
        bootstrap,
        summary,
        args.output_dir,
    )
    (args.output_dir.parent / f"{args.validation_name}_validation_report.md").write_text(
        f"# {args.validation_name} external validation\n\n"
        f"- Exposure status: `{args.exposure_status}`\n"
        f"- Assayed pairs: {summary['pair_count']}\n"
        f"- Positive pairs: {summary['positive_pair_count']}\n"
        f"- Median combined assignment confidence: {summary['median_a_combined']:.6f}\n"
        f"- Conditional-vs-ABC AUPRC delta CI95: {summary['delta_auprc_conditional_vs_abc_ci95']}\n"
        "- Calibration metrics are descriptive because Phase 4b discrimination was not identifiable.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
