#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from rpfm.contracts import TABLE_CONTRACTS
from rpfm.inference import LinearPathModel, aggregate_path_scores


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-root", type=Path, required=True)
    parser.add_argument("--variant-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    summary = json.loads((args.build_root / "build_summary.json").read_text(encoding="utf-8"))
    manifest = pd.read_parquet(
        args.variant_manifest,
        columns=["locus_id", "variant_id_grch38"],
    ).drop_duplicates()
    source_variant_counts: Counter[str] = Counter()
    locus_reports: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    total_paths = 0
    max_projection_error = 0.0
    max_context_error = 0.0
    for index, row in enumerate(summary["results"], start=1):
        locus_id = str(row["locus_id"])
        root = args.build_root / str(row["slug"])
        errors: list[str] = []
        expected = set(
            manifest.loc[
                manifest.locus_id.astype(str) == locus_id,
                "variant_id_grch38",
            ].astype(str)
        )
        tables = {
            "path_evidence_raw": root / "path_evidence_raw.parquet",
            "path_features": root / "path_features.parquet",
            "path_coverage": root / "path_coverage.parquet",
        }
        for name, path in tables.items():
            schema = pq.read_schema(path)
            if schema.names != list(TABLE_CONTRACTS[name]):
                errors.append(f"{name}:schema_columns")
            if schema.metadata.get(b"rpfm_schema_version") != b"2.0.0":
                errors.append(f"{name}:schema_version")
        features = pd.read_parquet(tables["path_features"])
        coverage = pd.read_parquet(tables["path_coverage"])
        observed = set(features.variant_id_grch38.astype(str))
        if observed != expected:
            errors.append("variant_set_mismatch")
        key = ["variant_id_grch38", "element_id", "gene_id", "context_id"]
        if features.duplicated(key).any():
            errors.append("duplicate_path_key")
        projection_key = ["variant_id_grch38", "element_id", "context_id"]
        projection = features[
            [*projection_key, "projection_weight"]
        ].drop_duplicates()
        if projection.duplicated(projection_key).any():
            errors.append("conflicting_projection_weight")
        masses = projection.groupby(["variant_id_grch38", "context_id"])[
            "projection_weight"
        ].sum()
        projection_error = float((masses - 1.0).abs().max())
        max_projection_error = max(max_projection_error, projection_error)
        if projection_error >= 1e-12:
            errors.append("projection_mass_error")
        if set(coverage.variant_id_grch38.astype(str)) != expected:
            errors.append("coverage_variant_set_mismatch")
        if coverage.candidate_gene_count.le(0).any():
            errors.append("no_candidate_gene")
        for sources in coverage.covered_sources:
            for source in sources:
                source_variant_counts[str(source)] += 1
        if any("distance" not in set(values) for values in coverage.covered_sources):
            errors.append("missing_distance_coverage")
        aggregation = aggregate_path_scores(
            features.to_dict(orient="records"),
            LinearPathModel.toy(),
        )
        if set(aggregation.gene_scores) != expected:
            errors.append("toy_variant_set_mismatch")
        if any(
            not math.isfinite(score)
            for genes in aggregation.gene_scores.values()
            for score in genes.values()
        ):
            errors.append("nonfinite_toy_score")
        context_error = max(
            abs(math.fsum(contexts.values()) - 1.0)
            for genes in aggregation.context_scores.values()
            for contexts in genes.values()
        )
        max_context_error = max(max_context_error, context_error)
        if context_error >= 1e-12:
            errors.append("context_mass_error")
        if not np.isfinite(features.projection_weight.to_numpy(dtype=float)).all():
            errors.append("nonfinite_projection_weight")
        total_paths += len(features)
        locus_report = {
            "locus_id": locus_id,
            "variant_count": len(expected),
            "path_count": len(features),
            "projection_mass_error": projection_error,
            "context_mass_error": context_error,
            "toy_variant_gene_count": aggregation.diagnostics["variant_gene_count"],
            "errors": errors,
        }
        locus_reports.append(locus_report)
        if errors:
            failures.append(locus_report)
        print(
            f"[{index:02d}/{len(summary['results'])}] {locus_id} "
            f"paths={len(features)} errors={len(errors)}",
            flush=True,
        )
    report = {
        "schema_version": "2.0.0",
        "locus_count": len(locus_reports),
        "failure_count": len(failures),
        "total_path_count": total_paths,
        "source_variant_coverage_counts": dict(sorted(source_variant_counts.items())),
        "max_projection_mass_error": max_projection_error,
        "max_context_mass_error": max_context_error,
        "loci": locus_reports,
        "failures": failures,
    }
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if failures:
        raise RuntimeError(f"{len(failures)} loci failed path-build validation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
