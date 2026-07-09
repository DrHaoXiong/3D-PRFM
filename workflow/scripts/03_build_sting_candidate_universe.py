#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from rpfm.domain.sting import (
    DEFAULT_OUTPUT_DIR,
    build_candidate_universe,
    build_candidate_universe_from_assayed_pairs,
    empty_label_registry,
    queries_from_registry,
    write_candidate_universe,
    write_provenance,
    write_queries,
    write_script_log,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build STING candidate gene universe")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--label-registry", type=Path)
    parser.add_argument("--promoters", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    label_path = args.label_registry or args.output_dir / "label_registry_sting.parquet"
    labels = pd.read_parquet(label_path) if label_path.exists() else empty_label_registry()
    queries = queries_from_registry(labels)
    if args.promoters is not None and args.promoters.exists():
        candidates = build_candidate_universe(labels, pd.read_parquet(args.promoters))
        candidate_source = "promoter_annotation"
    else:
        candidates = build_candidate_universe_from_assayed_pairs(labels)
        candidate_source = "assayed_pair_fallback"
    write_queries(queries, args.output_dir)
    write_candidate_universe(candidates, args.output_dir)
    write_provenance(
        args.output_dir,
        command=sys.argv,
        inputs={
            "label_registry": str(label_path),
            "promoters": str(args.promoters) if args.promoters else "",
            "candidate_source": candidate_source,
        },
    )
    write_script_log(
        args.output_dir,
        "03_build_sting_candidate_universe",
        {
            "queries": len(queries),
            "candidate_pairs": len(candidates),
            "candidate_source": candidate_source,
        },
    )
    print(json.dumps({"candidate_pairs": len(candidates)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
