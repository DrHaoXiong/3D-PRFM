#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rpfm.reporting import compare_gene_assignments


REQUIRED = {"locus_id", "signal_id", "gene_id", "probability"}


def read_probabilities(path: Path, label: str) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    missing = REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")
    if frame.duplicated(["locus_id", "signal_id", "gene_id"]).any():
        raise ValueError(f"{label} contains duplicate locus-signal-gene rows")
    probabilities = frame.probability.to_numpy(float)
    if not pd.Series(probabilities).map(lambda value: pd.notna(value) and value >= 0).all():
        raise ValueError(f"{label} probabilities must be finite and nonnegative")
    masses = frame.groupby(["locus_id", "signal_id"]).probability.sum()
    if not np.allclose(masses.to_numpy(float), 1.0, atol=1e-8, rtol=0):
        raise ValueError(f"{label} signal distributions must sum to one")
    return frame


def distribution(frame: pd.DataFrame, locus: str, signal: str) -> pd.Series:
    selected = frame[(frame.locus_id == locus) & (frame.signal_id == signal)]
    if selected.empty:
        raise KeyError(f"missing distribution for {locus} / {signal}")
    return selected.set_index("gene_id").probability.astype(float)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--sensitivity", type=Path, required=True)
    parser.add_argument("--signal-map", type=Path, required=True)
    parser.add_argument("--output-parquet", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    primary = read_probabilities(args.primary, "primary")
    sensitivity = read_probabilities(args.sensitivity, "sensitivity")
    mapping = pd.read_csv(args.signal_map, sep="\t")
    required_map = {
        "locus_id",
        "primary_signal_id",
        "sensitivity_signal_id",
        "variant_cs_jaccard",
        "primary_ld_qc_status",
        "sensitivity_ld_qc_status",
    }
    missing_map = required_map.difference(mapping.columns)
    if missing_map:
        raise ValueError(f"signal map is missing columns: {sorted(missing_map)}")
    records: list[dict[str, object]] = []
    for row in mapping.itertuples(index=False):
        if pd.isna(row.sensitivity_signal_id):
            continue
        left = distribution(primary, row.locus_id, row.primary_signal_id)
        right = distribution(sensitivity, row.locus_id, row.sensitivity_signal_id)
        left_genes = left.drop(labels=["UNASSIGNED"], errors="ignore").to_dict()
        right_genes = right.drop(labels=["UNASSIGNED"], errors="ignore").to_dict()
        stability = compare_gene_assignments(
            left_genes,
            float(left.get("UNASSIGNED", 0.0)),
            right_genes,
            float(right.get("UNASSIGNED", 0.0)),
            primary_ld_qc_status=str(row.primary_ld_qc_status),
            sensitivity_ld_qc_status=str(row.sensitivity_ld_qc_status),
        )
        records.append(
            {
                "locus_id": row.locus_id,
                "primary_signal_id": row.primary_signal_id,
                "sensitivity_signal_id": row.sensitivity_signal_id,
                "variant_cs_jaccard": float(row.variant_cs_jaccard),
                "gene_union_count": len(left.index.union(right.index)),
                "total_variation_distance": stability.total_variation,
                "jensen_shannon_divergence": stability.jensen_shannon,
                "top_gene_same": stability.top_gene_agreement,
                "top3_gene_jaccard": stability.top3_jaccard,
                "unassigned_probability_primary": float(left.get("UNASSIGNED", 0.0)),
                "unassigned_probability_sensitivity": float(
                    right.get("UNASSIGNED", 0.0)
                ),
                "unassigned_probability_difference": float(
                    right.get("UNASSIGNED", 0.0) - left.get("UNASSIGNED", 0.0)
                ),
                "primary_ld_qc_status": stability.primary_ld_qc_status,
                "sensitivity_ld_qc_status": stability.sensitivity_ld_qc_status,
                "stability_pass": stability.stability_pass,
                "high_confidence_eligible": stability.high_confidence_eligible,
                "interpretation": stability.interpretation,
            }
        )
    result = pd.DataFrame(records)
    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output_parquet, index=False)
    summary = {
        "schema_version": "2.0.0",
        "comparison_count": len(result),
        "high_confidence_count": int(result.high_confidence_eligible.sum()) if not result.empty else 0,
        "provisional_count": int((result.interpretation == "provisional_stability_only").sum()) if not result.empty else 0,
        "stability_thresholds": {
            "max_total_variation": 0.20,
            "max_jensen_shannon": 0.05,
            "min_top3_jaccard": 2.0 / 3.0,
            "max_unassigned_delta": 0.10,
            "require_top_gene_agreement": True,
            "require_both_ld_references_qc": True,
        },
        "metrics": [
            "total_variation_distance",
            "jensen_shannon_divergence",
            "top_gene_same",
            "top3_gene_jaccard",
            "unassigned_probability_difference",
        ],
    }
    args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
