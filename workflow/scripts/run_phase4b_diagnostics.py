#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from rpfm.domain import (
    path_complexity_summary,
    run_no_training_diagnostics,
    write_no_training_diagnostics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 4b no-training diagnostics")
    parser.add_argument("--legacy-pilot-root", type=Path, required=True)
    parser.add_argument("--domain-audit-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    inference = pd.read_parquet(args.domain_audit_root / "inference_query_features.parquet")
    genes, unassigned, credible, comparisons, summary = run_no_training_diagnostics(
        args.legacy_pilot_root,
        inference,
    )
    complexity = path_complexity_summary(inference)
    write_no_training_diagnostics(
        genes,
        unassigned,
        credible,
        comparisons,
        summary,
        complexity,
        args.output_dir,
    )
    (args.output_dir.parent / "phase4b_diagnostic_localization_report.md").write_text(
        "# Phase 4b diagnostic localization\n\n"
        + "\n".join(
            f"- `{mode}` assigned-mass median: {values['median']:.6f}"
            for mode, values in summary["assigned_mass_by_mode"].items()
        )
        + "\n\nThese are diagnostic distributions, not calibrated biological probabilities.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
