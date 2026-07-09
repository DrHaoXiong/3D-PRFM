#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from rpfm.pilot.phase5 import TRAITS, _depth_diagnostics, _sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finalize an otherwise complete Phase 5 run")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--path-build-root", type=Path, required=True)
    parser.add_argument("--signal-qc", type=Path, required=True)
    parser.add_argument("--random-seed", type=int, default=20260620)
    parser.add_argument("--depth-permutations", type=int, default=500)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir
    required = [
        "run_summary.json",
        "cell_support.parquet",
        "context_assay_depth.parquet",
        "signal_diagnostics.parquet",
    ]
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"run is incomplete: {missing}")

    cell = pd.read_parquet(run_dir / "cell_support.parquet")
    depth = pd.read_parquet(run_dir / "context_assay_depth.parquet")
    diagnostics = _depth_diagnostics(
        cell, depth, args.random_seed, args.depth_permutations
    )
    diagnostics.to_parquet(run_dir / "cell_depth_diagnostics.parquet", index=False)

    signal_diagnostics_path = run_dir / "signal_diagnostics.parquet"
    signal_diagnostics = pd.read_parquet(signal_diagnostics_path)
    gene_probabilities = pd.read_parquet(run_dir / "signal_gene_probabilities.parquet")
    primary_genes = gene_probabilities[
        gene_probabilities["analysis_role"].eq("primary")
        & gene_probabilities["member_type"].eq("GENE")
    ]
    entropy = (
        primary_genes.groupby("signal_id")["probability"]
        .apply(
            lambda values: -sum(
                (value / values.sum()) * math.log(value / values.sum())
                for value in values
                if value > 0.0 and values.sum() > 0.0
            )
        )
        .rename("gene_entropy_conditional_assigned")
    )
    signal_diagnostics["assigned_probability"] = (
        1.0 - signal_diagnostics["unassigned_probability"]
    )
    signal_diagnostics = signal_diagnostics.drop(
        columns=["gene_entropy", "gene_entropy_conditional_assigned"], errors="ignore"
    )
    signal_diagnostics = signal_diagnostics.merge(
        entropy, left_on="signal_id", right_index=True, how="left", validate="one_to_one"
    )
    signal_diagnostics.to_parquet(signal_diagnostics_path, index=False)

    build = json.loads(
        (args.path_build_root / "build_summary.json").read_text(encoding="utf-8")
    )
    signal_qc = pd.read_parquet(args.signal_qc)
    passed = signal_qc[signal_qc["signal_qc_status"] == "PASS"]
    eligible = set(passed["locus_id"].astype(str))
    rows = []
    for item in build["results"]:
        locus_id = str(item["locus_id"])
        accession = locus_id.split(":", maxsplit=1)[0]
        rows.append(
            {
                "locus_id": locus_id,
                "accession": accession,
                "trait": TRAITS[accession][0],
                "primary_infer_eligible": locus_id in eligible,
                "passing_primary_signal_count": int((passed["locus_id"] == locus_id).sum()),
                "exclusion_reason": None
                if locus_id in eligible
                else "NO_SIGNAL_PASSED_SIGNAL_CONTRACT_QC",
            }
        )
    pd.DataFrame(rows).to_parquet(run_dir / "locus_eligibility.parquet", index=False)

    summary_path = run_dir / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assignment_by_accession = {}
    for accession, group in signal_diagnostics.groupby("accession", sort=True):
        assignment_by_accession[str(accession)] = {
            "assigned_probability_median": float(group["assigned_probability"].median()),
            "assigned_probability_q10": float(group["assigned_probability"].quantile(0.1)),
            "assigned_probability_q90": float(group["assigned_probability"].quantile(0.9)),
            "conditional_gene_entropy_median": float(
                group["gene_entropy_conditional_assigned"].median()
            ),
            "regulatory_coverage_alpha_mass_median": float(
                group["regulatory_coverage_alpha_mass"].median()
            ),
        }
    stability = pd.read_parquet(run_dir / "ld_reference_stability.parquet")
    stability_by_accession = {
        str(accession): {
            "matched_signal_count": int(len(group)),
            "provisional_stability_pass_count": int(group["stability_pass"].sum()),
            "high_confidence_eligible_count": int(group["high_confidence_eligible"].sum()),
            "median_total_variation": float(group["total_variation"].median()),
        }
        for accession, group in stability.groupby("accession", sort=True)
    }
    conflict_path = run_dir / "gene_annotation_conflicts.parquet"
    annotation_conflict_count = (
        int(pd.read_parquet(conflict_path)["gene_id"].nunique())
        if conflict_path.is_file()
        else 0
    )
    summary.pop("locus_count", None)
    summary.update(
        {
            "frozen_locus_count": int(build["locus_count"]),
            "assessed_locus_count": int(build["locus_count"]),
            "primary_infer_eligible_locus_count": len(eligible),
            "primary_infer_excluded_locus_count": int(build["locus_count"] - len(eligible)),
            "depth_matched_permutation_count": args.depth_permutations,
            "gene_annotation_conflict_count": annotation_conflict_count,
            "assignment_diagnostics_by_accession": assignment_by_accession,
            "assignment_domain_warning": (
                "SEVERE_LOW_ASSIGNMENT_MASS_REQUIRES_MODEL_DOMAIN_REVIEW"
                if all(
                    values["assigned_probability_median"] < 0.05
                    for values in assignment_by_accession.values()
                )
                else None
            ),
            "ld_stability_by_accession": stability_by_accession,
            "finalization_status": "complete",
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    provenance_path = run_dir / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    path_index = {
        str(item["locus_id"]): args.path_build_root
        / str(item["slug"])
        / "path_features.parquet"
        for item in build["results"]
    }
    onekg_root = Path(str(provenance["config"]["onekg_root"]))
    sensitivity_inputs = {}
    for qc_path in onekg_root.glob("pilot_*/susie_raw/susie_sensitivity_qc.json"):
        payload = json.loads(qc_path.read_text(encoding="utf-8"))
        sensitivity_inputs[str(payload["locus_id"])] = {
            name: _sha256(qc_path.parent / name)
            for name in (
                "selected.alpha.tsv",
                "selected.cs.tsv",
                "susie_sensitivity_qc.json",
            )
        }
    provenance.update(
        {
            "path_build_summary_sha256": _sha256(
                args.path_build_root / "build_summary.json"
            ),
            "path_feature_sha256_by_locus": {
                locus_id: _sha256(path) for locus_id, path in sorted(path_index.items())
            },
            "sensitivity_input_sha256_by_locus": dict(sorted(sensitivity_inputs.items())),
        }
    )
    provenance["finalized_output_dir"] = str(run_dir)
    provenance["finalization"] = {
        "status": "complete",
        "depth_matched_permutation_count": args.depth_permutations,
        "locus_eligibility_audited": True,
    }
    provenance_path.write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
