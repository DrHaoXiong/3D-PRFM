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
    DEFAULT_NASSER_ABC_MANIFEST,
    DEFAULT_STING_ABC_BIOSAMPLES,
    attach_baselines,
    attach_nasser_abc_baseline,
    update_candidate_tiers_from_baselines,
    write_baselines,
    write_candidate_universe,
    write_provenance,
    write_script_log,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Attach STING baseline scores")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--candidate-pairs", type=Path)
    parser.add_argument("--liftover-qc", type=Path)
    parser.add_argument("--abc-manifest", type=Path, default=DEFAULT_NASSER_ABC_MANIFEST)
    parser.add_argument("--abc-biosample", action="append", default=[])
    parser.add_argument("--no-abc", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    candidate_path = args.candidate_pairs or args.output_dir / "sting_candidate_pairs.parquet"
    candidates = (
        pd.read_parquet(candidate_path)
        if candidate_path.exists()
        else pd.DataFrame(columns=CANDIDATE_COLUMNS)
    )
    baselines = attach_baselines(candidates)
    abc_audit = {"status": "not_requested", "abc_nonmissing_pairs": 0}
    if not args.no_abc:
        liftover_qc = args.liftover_qc or args.output_dir / "qc" / "liftover_qc.tsv"
        biosamples = args.abc_biosample or list(DEFAULT_STING_ABC_BIOSAMPLES)
        baselines, abc_audit = attach_nasser_abc_baseline(
            baselines,
            candidates,
            liftover_qc_path=liftover_qc,
            abc_manifest_path=args.abc_manifest,
            biosamples=biosamples,
        )
    candidates = update_candidate_tiers_from_baselines(candidates, baselines)
    write_candidate_universe(candidates, args.output_dir)
    write_baselines(baselines, args.output_dir)
    write_provenance(
        args.output_dir,
        command=sys.argv,
        inputs={
            "candidate_pairs": str(candidate_path),
            "abc_manifest": "" if args.no_abc else str(args.abc_manifest),
        },
    )
    write_script_log(
        args.output_dir,
        "04_attach_sting_baselines",
        {
            "baseline_rows": len(baselines),
            "abc_audit": abc_audit,
        },
    )
    print(json.dumps({"baseline_rows": len(baselines), "abc_audit": abc_audit}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
