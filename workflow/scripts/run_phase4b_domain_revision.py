#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from rpfm.domain import (
    audit_domains,
    extract_inference_query_features,
    reconstruct_fulco_queries,
    train_selective_assignment,
    write_domain_audit,
    write_reconstruction,
    write_selective_training,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 4b reconstruction and domain audit")
    parser.add_argument("--fulco-pairs", type=Path, required=True)
    parser.add_argument("--nasser-k562", type=Path, required=True)
    parser.add_argument("--gencode-gtf", type=Path, required=True)
    parser.add_argument("--legacy-model-dir", type=Path, required=True)
    parser.add_argument("--path-build-root", type=Path, required=True)
    parser.add_argument("--signal-alpha", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--random-seed", type=int, default=20260620)
    return parser.parse_args()


def _write_reports(root: Path, reconstruction: dict[str, object], training: dict[str, object], audit: dict[str, object]) -> None:
    (root / "phase4b_fulco_query_reconstruction_report.md").write_text(
        "# Phase 4b Fulco query reconstruction\n\n"
        f"- Queries: {reconstruction['query_count']}\n"
        f"- Candidates: {reconstruction['candidate_count']}\n"
        f"- Assayed pairs: {reconstruction['assayed_pair_count']}\n"
        f"- Masked unassayed pairs: {reconstruction['masked_pair_count']}\n"
        f"- Queries meeting 0.80 completeness: {reconstruction['eligible_query_count']}\n"
        f"- Median completeness: {reconstruction['median_assay_completeness']:.6f}\n"
        "- Unassayed genes used as negatives: 0\n",
        encoding="utf-8",
    )
    (root / "phase4b_model_freeze_report.md").write_text(
        "# Phase 4b selective model freeze\n\n"
        f"- Release status: `{training['release_status']}`\n"
        f"- Discrimination identifiable: {training['discrimination_identifiable']}\n"
        f"- Eligible development queries: {training['eligible_discrimination_development_count']}\n"
        "- Coverage and domain gates are deterministic.\n"
        "- Gasperini used before freeze: false.\n"
        "- TAP-seq used before freeze: false.\n",
        encoding="utf-8",
    )
    (root / "phase4b_domain_audit_report.md").write_text(
        "# Phase 4b frozen-feature domain audit\n\n"
        f"- Inference queries: {audit['inference_query_count']}\n"
        f"- Signals: {audit['signal_count']}\n"
        f"- Query status counts: `{json.dumps(audit['query_domain_status_counts'], sort_keys=True)}`\n"
        f"- Signal status counts: `{json.dumps(audit['signal_domain_status_counts'], sort_keys=True)}`\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    root = args.output_dir
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {root}")
    root.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_parquet(args.fulco_pairs)
    reconstruction = reconstruct_fulco_queries(
        pairs,
        nasser_k562_path=args.nasser_k562,
        gencode_gtf_path=args.gencode_gtf,
    )
    write_reconstruction(reconstruction, root / "phase4b_training_queries")
    split = pd.read_parquet(args.legacy_model_dir / "split_assignments.parquet")
    training = train_selective_assignment(
        reconstruction.candidates,
        split,
        seed=args.random_seed,
    )
    write_selective_training(training, root / "phase4b_model")

    build = json.loads((args.path_build_root / "build_summary.json").read_text(encoding="utf-8"))
    path_files = [
        (
            str(item["locus_id"]),
            args.path_build_root / str(item["slug"]) / "path_features.parquet",
        )
        for item in build["results"]
    ]
    signal_alpha = pd.read_parquet(args.signal_alpha)
    variants_by_locus = {
        str(locus_id): set(group.variant_id_grch38.astype(str))
        for locus_id, group in signal_alpha.groupby("locus_id", sort=False)
    }
    inference = extract_inference_query_features(
        path_files,
        variants_by_locus,
        args.legacy_model_dir / "model.json",
    )
    audit = audit_domains(
        training.development_queries,
        training.calibration_queries,
        inference,
        training.artifact["domain_component"],
        training.domain_reference,
        signal_alpha,
    )
    write_domain_audit(audit, root / "domain_audit")

    freeze = {
        "schema_version": "2.0.0",
        "freeze_status": "FROZEN_BEFORE_EXTERNAL_VALIDATION",
        "model_sha256": _sha256(root / "phase4b_model" / "model_artifact.json"),
        "random_seed": args.random_seed,
        "external_labels_loaded": False,
        "gasperini_policy": "previously_exposed_revalidation_only",
        "confirmatory_dataset": "Schraivogel2020_TAPseq_K562",
        "confirmatory_role": "independent_study_same_cell_type",
        "cross_cell_type_validation": False,
        "release_status": training.artifact["release_status"],
    }
    (root / "model_freeze_manifest.json").write_text(
        json.dumps(freeze, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    provenance = {
        "schema_version": "2.0.0",
        "inputs": {
            str(path): _sha256(path)
            for path in (
                args.fulco_pairs,
                args.nasser_k562,
                args.gencode_gtf,
                args.legacy_model_dir / "model.json",
                args.legacy_model_dir / "split_assignments.parquet",
                args.path_build_root / "build_summary.json",
                args.signal_alpha,
            )
        },
        "random_seed": args.random_seed,
        "trait_labels_used_for_tuning": False,
        "gasperini_loaded": False,
        "tap_seq_loaded": False,
    }
    (root / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_reports(root, reconstruction.diagnostics, training.diagnostics, audit.summary)
    print(json.dumps({"freeze": freeze, "audit": audit.summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
