#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from rpfm.domain.sting import (
    CANDIDATE_COLUMNS,
    DEFAULT_OUTPUT_DIR,
    candidate_universe_metrics,
    empty_label_registry,
    write_candidate_metrics,
    write_provenance,
    write_script_log,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute STING benchmark QC metrics")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--label-registry", type=Path)
    parser.add_argument("--candidate-pairs", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    label_path = args.label_registry or args.output_dir / "label_registry_sting.parquet"
    candidate_path = args.candidate_pairs or args.output_dir / "sting_candidate_pairs.parquet"
    labels = pd.read_parquet(label_path) if label_path.exists() else empty_label_registry()
    candidates = (
        pd.read_parquet(candidate_path)
        if candidate_path.exists()
        else pd.DataFrame(columns=CANDIDATE_COLUMNS)
    )
    metrics = candidate_universe_metrics(labels, candidates)
    write_candidate_metrics(metrics, args.output_dir)
    write_provenance(
        args.output_dir,
        command=sys.argv,
        inputs={"label_registry": str(label_path), "candidate_pairs": str(candidate_path)},
    )
    write_script_log(
        args.output_dir,
        "05_compute_sting_qc_metrics",
        metrics.iloc[0].to_dict() if len(metrics) else {},
    )
    print(json.dumps(metrics.iloc[0].to_dict() if len(metrics) else {}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
