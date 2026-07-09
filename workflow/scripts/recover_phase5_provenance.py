#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from rpfm.pilot.phase5 import (
    FrozenModelScorer,
    Phase5Config,
    _json_default,
    _sensitivity_dir_index,
    build_phase5_provenance,
)


REQUIRED_ROOT_TABLES = (
    "assignment_components.parquet",
    "baseline_gene_probabilities.parquet",
    "cell_depth_diagnostics.parquet",
    "cell_support.parquet",
    "context_assay_depth.parquet",
    "gene_annotations.parquet",
    "gene_annotation_conflicts.parquet",
    "gene_credible_sets.parquet",
    "ld_reference_stability.parquet",
    "locus_eligibility.parquet",
    "signal_diagnostics.parquet",
    "signal_gene_probabilities.parquet",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recover provenance after Phase-5 computation completed but finalization failed"
    )
    parser.add_argument("--signal-alpha", type=Path, required=True)
    parser.add_argument("--signal-qc", type=Path, required=True)
    parser.add_argument("--path-build-root", type=Path, required=True)
    parser.add_argument("--onekg-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--domain-query-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random-seed", type=int, default=20260620)
    parser.add_argument("--depth-permutations", type=int, default=500)
    parser.add_argument("--confirm-process-inactive", action="store_true", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output
    lock = output / ".RUNNING.lock"
    summary_path = output / "run_summary.json"
    provenance_path = output / "provenance.json"
    if provenance_path.exists():
        raise FileExistsError(f"refusing to overwrite provenance: {provenance_path}")
    if not lock.is_file() or not summary_path.is_file():
        raise ValueError("recovery requires a retained run lock and a completed run summary")
    missing = [name for name in REQUIRED_ROOT_TABLES if not (output / name).is_file()]
    if missing:
        raise ValueError(f"incomplete Phase-5 root tables: {missing}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    diagnostics = pd.read_parquet(output / "signal_diagnostics.parquet")
    if len(diagnostics) != int(summary["primary_signal_count"]):
        raise ValueError("signal diagnostics do not match run_summary primary_signal_count")
    locus_dirs = sorted(path for path in (output / "loci").iterdir() if path.is_dir())
    expected_loci = int(summary["primary_infer_eligible_locus_count"])
    if len(locus_dirs) != expected_loci:
        raise ValueError(f"expected {expected_loci} locus partitions, found {len(locus_dirs)}")
    for locus in locus_dirs:
        for name in ("variant_gene.parquet", "unassigned.parquet"):
            if not (locus / name).is_file():
                raise ValueError(f"incomplete locus partition: {locus / name}")

    config = Phase5Config(
        signal_alpha=args.signal_alpha,
        signal_qc=args.signal_qc,
        path_build_root=args.path_build_root,
        onekg_root=args.onekg_root,
        model=args.model,
        output_dir=output,
        domain_query_features=args.domain_query_features,
        random_seed=args.random_seed,
        depth_permutations=args.depth_permutations,
    )
    build = json.loads(
        (config.path_build_root / "build_summary.json").read_text(encoding="utf-8")
    )
    path_index = {
        str(row["locus_id"]): config.path_build_root / str(row["slug"]) / "path_features.parquet"
        for row in build["results"]
    }
    sensitivity_index = _sensitivity_dir_index(config.onekg_root)
    scorer = FrozenModelScorer(config.model, config.domain_query_features)
    provenance = build_phase5_provenance(
        config, scorer, path_index, sensitivity_index
    )
    temporary = provenance_path.with_suffix(".json.partial")
    temporary.write_text(
        json.dumps(provenance, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    os.replace(temporary, provenance_path)
    lock.unlink()
    print(json.dumps({"status": "recovered", "locus_count": len(locus_dirs)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
