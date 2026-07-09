#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from rpfm.domain.sting import (
    BASELINE_COLUMNS,
    CANDIDATE_COLUMNS,
    DEFAULT_OUTPUT_DIR,
    MANIFEST_COLUMNS,
    empty_label_registry,
    gate_benchmark_readiness,
    write_gate_decision,
    write_provenance,
    write_report,
    write_script_log,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate STING benchmark readiness")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    labels = (
        pd.read_parquet(args.output_dir / "label_registry_sting.parquet")
        if (args.output_dir / "label_registry_sting.parquet").exists()
        else empty_label_registry()
    )
    candidates = (
        pd.read_parquet(args.output_dir / "sting_candidate_pairs.parquet")
        if (args.output_dir / "sting_candidate_pairs.parquet").exists()
        else pd.DataFrame(columns=CANDIDATE_COLUMNS)
    )
    baselines = (
        pd.read_parquet(args.output_dir / "sting_baseline_scores.parquet")
        if (args.output_dir / "sting_baseline_scores.parquet").exists()
        else pd.DataFrame(columns=BASELINE_COLUMNS)
    )
    manifest = (
        pd.read_csv(args.output_dir / "data_manifest.tsv", sep="\t")
        if (args.output_dir / "data_manifest.tsv").exists()
        else pd.DataFrame(columns=MANIFEST_COLUMNS)
    )
    metrics = (
        pd.read_parquet(args.output_dir / "sting_candidate_universe_metrics.parquet")
        if (args.output_dir / "sting_candidate_universe_metrics.parquet").exists()
        else pd.DataFrame()
    )
    decision = gate_benchmark_readiness(labels, candidates, baselines)
    write_gate_decision(decision, args.output_dir)
    write_report(manifest, labels, metrics, decision, args.output_dir)
    write_provenance(
        args.output_dir,
        command=sys.argv,
        inputs={"output_dir": str(args.output_dir)},
    )
    write_script_log(args.output_dir, "06_gate_sting_benchmark_readiness", decision)
    print(json.dumps(decision, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
