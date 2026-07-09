from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest

from .baseline_s0 import fit_foldwise_s0, summarize_s0_feature_groups
from .benchmark_inventory import build_benchmark_inventory
from .candidate_universe import build_candidate_universe
from .config import V4Config
from .decision import decide_v4
from .evidence_sources import build_evidence_feature_matrix, build_evidence_ingestion_status
from .evaluation import bootstrap_delta, evaluate_methods
from .feature_audit import audit_residual_features
from .gating import build_distance_matched_distal_pairs, build_stratum_registry, compute_identifiability_gates
from .label_registry import (
    build_label_registry,
    load_v4_candidate_source,
    validate_label_registry,
)
from .null_controls import build_null_control_metrics
from .reporting import write_v4_final_report
from .residual_model import build_model_scores
from .selective_assignment import selective_assignment_metrics


STEP_ORDER = (
    "freeze_manifest",
    "benchmark_inventory",
    "label_registry",
    "candidate_universe",
    "baseline_s0",
    "evidence_features",
    "feature_audit",
    "identifiability_gates",
    "model_evaluation",
    "selective_assignment",
    "decision_report",
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    if not isinstance(value, str):
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
    return value


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_freeze_manifest.json"
    files = [
        {
            "relative_path": path.relative_to(output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != freeze_path
    ]
    _write_json(freeze_path, {"schema_version": "4.0.0", "files": files})


def run_v4_pipeline(config: V4Config, command: list[str] | None = None) -> dict[str, Any]:
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    candidates = load_v4_candidate_source(config)
    label_registry = build_label_registry(config, candidates)
    validate_label_registry(label_registry, allow_missing_as_negative=config.allow_missing_as_negative)
    universe = build_candidate_universe(config, label_registry, candidates)
    evidence = build_evidence_feature_matrix(config, universe)
    evidence_ingestion = build_evidence_ingestion_status(config)
    inventory = build_benchmark_inventory(config, label_registry, evidence)
    s0 = fit_foldwise_s0(config, label_registry, universe)
    s0_feature_groups = summarize_s0_feature_groups(universe, s0.feature_coefficients)
    s0_all = pd.concat([s0.oof_scores, s0.heldout_scores], ignore_index=True)
    feature_audit = audit_residual_features(config, label_registry, evidence, s0_all)
    distance_matched_pairs, distance_matched_summary = build_distance_matched_distal_pairs(
        config,
        label_registry,
        universe,
    )
    strata = build_stratum_registry(config, label_registry, universe, evidence, distance_matched_pairs)
    gates = compute_identifiability_gates(config, label_registry, universe, evidence, feature_audit, strata)
    model_scores, model_artifact = build_model_scores(config, label_registry, evidence, s0_all, gates)
    matched_ids = set(distance_matched_pairs.pair_id.astype(str)) if not distance_matched_pairs.empty else set()
    model_scores["distance_matched_distal"] = model_scores.pair_id.astype(str).isin(matched_ids)
    metrics = evaluate_methods(model_scores, strata)
    bootstrap = (
        bootstrap_delta(model_scores, seed=config.random_seed, replicates=config.n_bootstrap)
        if bool(gates.get("all_identifiability_gates_passed", False))
        else pd.DataFrame()
    )
    selective = selective_assignment_metrics(model_scores)
    nulls = build_null_control_metrics(gates)
    decision = decide_v4(gates, metrics, bootstrap, selective, nulls)

    inventory.to_csv(output / "v4_benchmark_inventory.tsv", sep="\t", index=False)
    evidence_ingestion.to_csv(output / "v4_evidence_ingestion_status.tsv", sep="\t", index=False)
    label_registry.to_parquet(output / "v4_label_registry.parquet", index=False)
    label_registry.to_csv(output / "v4_label_registry.tsv", sep="\t", index=False)
    universe.to_parquet(output / "v4_candidate_universe.parquet", index=False)
    universe.to_csv(output / "v4_candidate_universe.tsv", sep="\t", index=False)
    s0.oof_scores.to_parquet(output / "v4_s0_oof_scores.parquet", index=False)
    s0.heldout_scores.to_parquet(output / "v4_s0_heldout_scores.parquet", index=False)
    s0.calibration_report.to_csv(output / "v4_s0_calibration_report.tsv", sep="\t", index=False)
    s0.feature_coefficients.to_csv(output / "v4_s0_feature_coefficients.tsv", sep="\t", index=False)
    s0_feature_groups.to_csv(output / "v4_s0_feature_groups_used.tsv", sep="\t", index=False)
    s0.split_registry.to_csv(output / "v4_split_registry.tsv", sep="\t", index=False)
    s0.leakage_audit.to_csv(output / "v4_leakage_audit.tsv", sep="\t", index=False)
    evidence.to_parquet(output / "v4_evidence_feature_matrix.parquet", index=False)
    feature_audit.to_csv(output / "v4_feature_orthogonality_audit.tsv", sep="\t", index=False)
    _write_json(output / "v4_identifiability_gates.json", gates)
    strata.to_csv(output / "v4_stratum_registry.tsv", sep="\t", index=False)
    distance_matched_pairs.to_csv(output / "v4_distance_matched_distal_pairs.tsv", sep="\t", index=False)
    distance_matched_summary.to_csv(output / "v4_distance_matched_distal_summary.tsv", sep="\t", index=False)
    model_scores.to_parquet(output / "v4_model_scores.parquet", index=False)
    model_artifact.to_csv(output / "v4_model_artifact.tsv", sep="\t", index=False)
    metrics.to_csv(output / "v4_performance_metrics.tsv", sep="\t", index=False)
    bootstrap.to_csv(output / "v4_bootstrap_delta_metrics.tsv", sep="\t", index=False)
    selective.to_csv(output / "v4_selective_assignment_metrics.tsv", sep="\t", index=False)
    nulls.to_csv(output / "v4_null_control_metrics.tsv", sep="\t", index=False)
    pd.DataFrame().to_parquet(output / "v4_ld_signal_assignment.parquet", index=False)
    _write_json(output / "v4_decision.json", decision)
    _write_json(output / "v4_claim_boundary_decision.json", decision)
    write_v4_final_report(
        output,
        {
            "benchmark_inventory": inventory,
            "evidence_ingestion": evidence_ingestion,
            "feature_audit": feature_audit,
            "s0_calibration": s0.calibration_report,
            "s0_feature_groups": s0_feature_groups,
            "performance_metrics": metrics,
            "stratum_registry": strata,
            "distance_matched_summary": distance_matched_summary,
            "selective_metrics": selective,
            "null_controls": nulls,
            "model_artifact": model_artifact,
        },
        decision,
    )
    resource_manifest = pd.DataFrame(
        [
            {
                "resource": "v3_root",
                "path": str(config.v3_root),
                "exists": bool(config.v3_root and config.v3_root.exists()),
            },
            {
                "resource": "candidate_source",
                "path": str(candidates.v4_source_path.iloc[0])
                if "v4_source_path" in candidates.columns and not candidates.empty
                else "",
                "exists": not candidates.empty,
            },
        ]
    )
    resource_manifest.to_csv(output / "v4_resource_manifest.tsv", sep="\t", index=False)
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={"schema_version": "4.0.0", "analysis": "v4_rescue_sprint"},
            input_paths=[],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script.exists():
        for script in sorted(source_script.glob("run_v4_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return decision


def run_v4_step(config: V4Config, step: str, command: list[str] | None = None) -> dict[str, Any]:
    if step not in STEP_ORDER:
        raise ValueError(f"unknown V4 step: {step}")
    return run_v4_pipeline(config, command=command)
