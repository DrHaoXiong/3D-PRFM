#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finalize the Phase 4b execution record")
    parser.add_argument("--phase4b-root", type=Path, required=True)
    parser.add_argument("--phase5-root", type=Path, required=True)
    parser.add_argument("--gasperini-input", type=Path, required=True)
    parser.add_argument("--legacy-phase5-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.phase4b_root
    model_path = root / "phase4b_model" / "model_artifact.json"
    freeze_path = root / "model_freeze_manifest.json"
    amendment_path = root / "model_freeze_manifest_amendment.json"
    freeze = read_json(freeze_path)
    if sha256(model_path) != freeze["model_sha256"]:
        raise ValueError("frozen Phase-4b model hash changed before finalization")

    training = read_json(root / "phase4b_model" / "training_diagnostics.json")
    reconstruction = read_json(
        root / "phase4b_training_queries" / "reconstruction_diagnostics.json"
    )
    domain = read_json(root / "domain_audit" / "domain_audit_summary.json")
    diagnostics = read_json(root / "diagnostics" / "diagnostic_summary.json")
    path_complexity = read_json(
        root / "diagnostics" / "path_complexity" / "path_complexity_summary.json"
    )
    gasperini = read_json(
        root / "external_validation" / "gasperini" / "validation_summary.json"
    )
    tapseq_preparation = read_json(
        root / "external_validation" / "tapseq_prepared" / "preparation_diagnostics.json"
    )
    tapseq = read_json(root / "external_validation" / "tapseq" / "validation_summary.json")
    phase5 = read_json(args.phase5_root / "run_summary.json")
    phase5_diagnostics = pd.read_parquet(args.phase5_root / "signal_diagnostics.parquet")
    if args.phase5_root.resolve() == args.legacy_phase5_root.resolve():
        raise ValueError("Phase-4b rerun must not overwrite the legacy Phase-5 output")
    legacy_phase5_hashes = {
        "run_summary_sha256": sha256(args.legacy_phase5_root / "run_summary.json"),
        "provenance_sha256": sha256(args.legacy_phase5_root / "provenance.json"),
    }

    external_manifest = {
        "schema_version": "2.0.0",
        "frozen_model_sha256": sha256(model_path),
        "freeze_manifest_sha256": sha256(freeze_path),
        "freeze_manifest_amendment_sha256": sha256(amendment_path),
        "gasperini_input_sha256": sha256(args.gasperini_input),
        "tapseq_input_sha256": sha256(
            root
            / "external_validation"
            / "tapseq_prepared"
            / "tapseq_evaluation_pairs.parquet"
        ),
        "gasperini_exposure_status": gasperini["exposure_status"],
        "tapseq_exposure_status": tapseq["exposure_status"],
        "labels_loaded_only_after_freeze": True,
    }
    (root / "external_validation_manifest.json").write_text(
        json.dumps(external_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    assigned = 1.0 - phase5_diagnostics.unassigned_probability
    summary = {
        "schema_version": "2.0.0",
        "phase": "Phase 4b domain-aware selective assignment revision",
        "model_release_status": training["release_status"],
        "full_query_reconstruction": reconstruction,
        "training": training,
        "domain_audit": domain,
        "no_training_diagnostics": diagnostics,
        "distance_only_sensitivity": path_complexity,
        "external_validation": {
            "gasperini_revalidation": gasperini,
            "tapseq_preparation": tapseq_preparation,
            "tapseq_confirmatory": tapseq,
        },
        "phase5_diagnostic_rerun": {
            **phase5,
            "median_assigned_probability": float(assigned.median()),
            "q10_assigned_probability": float(assigned.quantile(0.1)),
            "q90_assigned_probability": float(assigned.quantile(0.9)),
        },
        "legacy_phase5_preservation": {
            "root": str(args.legacy_phase5_root),
            "preserved_as_distinct_output": True,
            **legacy_phase5_hashes,
        },
        "scientific_decision": {
            "assignability_identifiable": False,
            "external_gain_gate_pass": False,
            "calibrated_probability_claim_allowed": False,
            "performance_superiority_claim_allowed": False,
            "high_confidence_calls_allowed": False,
            "software_release_allowed": True,
            "allowed_claim": "reproducible_diagnostic_path_assignment_framework",
        },
        "primary_failure_localization": (
            "Inference queries are out of the Fulco training domain; coverage alone is not the "
            "main cause. Removing distance-only paths materially changes rankings, and the "
            "untouched TAP-seq confirmation does not establish an advantage over ABC."
        ),
    }
    (root / "phase4b_execution_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    md = f"""# 3D-RPFM Phase 4b execution summary

## Decision

- Model release status: `{training['release_status']}`.
- Assignability discrimination identifiable: `{training['discrimination_identifiable']}`.
- Calibrated-probability claim allowed: `false`.
- Performance-superiority claim allowed: `false`.
- High-confidence calls allowed: `false`.

## Domain and diagnostic findings

- Reconstructed Fulco queries: {reconstruction['query_count']} queries and {reconstruction['candidate_count']} candidate pairs.
- Eligible development queries for discrimination: {training['eligible_discrimination_development_count']}.
- Inference queries: {domain['inference_query_count']}; no query classified in-domain.
- Median assigned mass with coverage only: {diagnostics['assigned_mass_by_mode']['coverage_only_diagnostic']['median']:.6f}.
- Median assigned mass with domain only: {diagnostics['assigned_mass_by_mode']['domain_only_diagnostic']['median']:.6f}.
- Median assigned mass with the combined gate: {diagnostics['assigned_mass_by_mode']['phase4b_combined_diagnostic']['median']:.6f}.
- Distance-only removal top-gene agreement: {path_complexity['top_gene_agreement_fraction']:.3f}; median TV distance: {path_complexity['median_total_variation']:.3f}.

## External validation

- Gasperini is re-validation only. Its selective-vs-ABC AUPRC CI is {gasperini['delta_auprc_selective_vs_abc_ci95']}.
- TAP-seq is an untouched independent-study, same-cell-type confirmation set; it is not cross-cell-type validation.
- TAP-seq evaluable overlap: {tapseq['pair_count']} pairs, {tapseq['positive_pair_count']} positives, {tapseq['query_count']} queries.
- TAP-seq selective-vs-ABC AUPRC CI: {tapseq['delta_auprc_selective_vs_abc_ci95']}.
- Pre-registered external gain gate: `{tapseq['pre_registered_external_gain_gate']}`.

## Phase 5 diagnostic rerun

- Primary signals: {phase5['primary_signal_count']}.
- Median assigned probability: {assigned.median():.6f}.
- High-confidence calls: {phase5['high_confidence_call_count']}.
- Formal interpretation: `{phase5['formal_interpretation']}`.

The result supports release only as a reproducible diagnostic path-assignment framework. It does not support calibrated assignment probabilities, cross-cell-type transfer, performance superiority, or formal high-confidence calls.
"""
    (root / "phase4b_execution_summary.md").write_text(md, encoding="utf-8")
    print(json.dumps(summary["scientific_decision"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
