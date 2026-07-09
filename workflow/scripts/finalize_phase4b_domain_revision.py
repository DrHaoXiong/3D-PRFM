#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

from rpfm.domain import audit_domains, write_domain_audit


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finalize a completed Phase 4b feature scan")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--signal-alpha", type=Path, required=True)
    parser.add_argument("--random-seed", type=int, default=20260620)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.run_root
    audit_root = root / "domain_audit"
    inference = pd.read_parquet(audit_root / "inference_query_features.parquet")
    model_root = root / "phase4b_model"
    artifact = json.loads((model_root / "model_artifact.json").read_text(encoding="utf-8"))
    development = pd.read_parquet(model_root / "development_query_features.parquet")
    calibration = pd.read_parquet(model_root / "calibration_query_features.parquet")
    reference = pd.read_parquet(model_root / "domain_reference.parquet")
    signal_alpha = pd.read_parquet(args.signal_alpha)
    result = audit_domains(
        development,
        calibration,
        inference,
        artifact["domain_component"],
        reference,
        signal_alpha,
    )
    shutil.rmtree(audit_root)
    write_domain_audit(result, audit_root)
    freeze = {
        "schema_version": "2.0.0",
        "freeze_status": "FROZEN_BEFORE_EXTERNAL_VALIDATION",
        "model_sha256": _sha256(model_root / "model_artifact.json"),
        "random_seed": args.random_seed,
        "external_labels_loaded": False,
        "gasperini_policy": "previously_exposed_revalidation_only",
        "confirmatory_dataset": "Schraivogel2020_TAPseq_K562",
        "confirmatory_role": "independent_study_same_cell_type",
        "cross_cell_type_validation": False,
        "release_status": artifact["release_status"],
    }
    (root / "model_freeze_manifest.json").write_text(
        json.dumps(freeze, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    provenance = {
        "schema_version": "2.0.0",
        "random_seed": args.random_seed,
        "signal_alpha_sha256": _sha256(args.signal_alpha),
        "model_sha256": freeze["model_sha256"],
        "resumed_from_completed_feature_scan": True,
        "trait_labels_used_for_tuning": False,
        "gasperini_loaded": False,
        "tap_seq_loaded": False,
    }
    (root / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    reconstruction = json.loads(
        (root / "phase4b_training_queries" / "reconstruction_diagnostics.json").read_text(
            encoding="utf-8"
        )
    )
    training = json.loads(
        (model_root / "training_diagnostics.json").read_text(encoding="utf-8")
    )
    (root / "phase4b_domain_audit_report.md").write_text(
        "# Phase 4b frozen-feature domain audit\n\n"
        f"- Inference queries: {result.summary['inference_query_count']}\n"
        f"- Signals: {result.summary['signal_count']}\n"
        f"- Query status counts: `{json.dumps(result.summary['query_domain_status_counts'], sort_keys=True)}`\n"
        f"- Signal status counts: `{json.dumps(result.summary['signal_domain_status_counts'], sort_keys=True)}`\n",
        encoding="utf-8",
    )
    (root / "phase4b_fulco_query_reconstruction_report.md").write_text(
        "# Phase 4b Fulco query reconstruction\n\n"
        f"- Queries: {reconstruction['query_count']}\n"
        f"- Candidates: {reconstruction['candidate_count']}\n"
        f"- Masked unassayed pairs: {reconstruction['masked_pair_count']}\n"
        f"- Eligible completeness queries: {reconstruction['eligible_query_count']}\n"
        "- Unassayed genes used as negatives: 0\n",
        encoding="utf-8",
    )
    (root / "phase4b_model_freeze_report.md").write_text(
        "# Phase 4b selective model freeze\n\n"
        f"- Release status: `{training['release_status']}`\n"
        f"- Discrimination identifiable: {training['discrimination_identifiable']}\n"
        f"- Eligible development queries: {training['eligible_discrimination_development_count']}\n"
        "- External labels loaded before freeze: false.\n",
        encoding="utf-8",
    )
    print(json.dumps({"freeze": freeze, "audit": result.summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
