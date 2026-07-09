from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest

from .abc_overlap_rescue import rescue_abc_overlap
from .artifact_controls import build_artifact_control_readiness
from .config import V41IdentifiabilityDataRescueConfig
from .coordinate_harmonization import build_coordinate_harmonization
from .decision import decide_v4_1_data_rescue
from .denominator_builder import load_previous_v4_tables, pair_level_frame
from .direct_supported_multigene import build_direct_supported_multigene
from .distance_matching import build_distance_matched_distal
from .gates import build_gate_summary
from .q_identifiability import build_q_identifiability
from .r_identifiability import build_r_identifiability
from .reporting import write_v4_1_report
from .resource_discovery import build_resource_discovery
from .resource_inventory import build_resource_inventory
from .sting_beesting_ingestion import ingest_sting_beesting
from .variant_effect_ingestion import build_variant_effect_evidence

STEP_ORDER = (
    "resource_discovery",
    "resource_inventory",
    "coordinate_harmonization",
    "abc_overlap_rescue",
    "variant_effect_ingestion",
    "sting_beesting_ingestion",
    "denominator_builder",
    "q_identifiability",
    "r_identifiability",
    "distance_matched_benchmarks",
    "direct_supported_multigene",
    "data_rescue_gates",
    "final_report",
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
    freeze_path = output / "v4_1_freeze_manifest.json"
    files = [
        {
            "relative_path": path.relative_to(output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != freeze_path
    ]
    _write_json(freeze_path, {"schema_version": "4.1.0", "files": files})


def run_v4_1_identifiability_data_rescue(
    config: V41IdentifiabilityDataRescueConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    tables = load_previous_v4_tables(config)
    pair_frame = pair_level_frame(tables)
    resource_discovery = build_resource_discovery(config)
    resource_inventory = build_resource_inventory(config, tables)
    coordinate_report, coordinate_entities = build_coordinate_harmonization(config, tables)
    abc_summary, abc_pair_registry = rescue_abc_overlap(config, tables)
    variant_effect, variant_effect_coverage = build_variant_effect_evidence(config, tables)
    sting_registry, sting_audit = ingest_sting_beesting(config)
    q_registry, q_audit = build_q_identifiability(config, pair_frame, variant_effect)
    r_pair_registry, r_audit = build_r_identifiability(config, pair_frame, abc_pair_registry, variant_effect)
    distance_pairs, distance_summary = build_distance_matched_distal(config, r_pair_registry)
    direct_registry, direct_summary = build_direct_supported_multigene(config, r_pair_registry)
    artifact_readiness = build_artifact_control_readiness(r_pair_registry, abc_pair_registry, distance_pairs)
    decision = decide_v4_1_data_rescue(
        q_audit,
        r_audit,
        abc_summary,
        distance_summary,
        direct_summary,
        artifact_readiness,
        variant_effect_coverage,
    )
    gate_summary = build_gate_summary(decision)

    resource_discovery.to_csv(output / "v4_1_resource_discovery.tsv", sep="\t", index=False)
    resource_inventory.to_csv(output / "v4_1_resource_inventory.tsv", sep="\t", index=False)
    coordinate_report.to_csv(output / "v4_1_coordinate_harmonization_report.tsv", sep="\t", index=False)
    coordinate_entities.to_parquet(output / "v4_1_coordinate_harmonized_entities.parquet", index=False)
    abc_summary.to_csv(output / "v4_1_abc_overlap_rescue.tsv", sep="\t", index=False)
    abc_pair_registry.to_parquet(output / "v4_1_abc_overlap_pair_registry.parquet", index=False)
    variant_effect.to_parquet(output / "v4_1_variant_effect_evidence.parquet", index=False)
    variant_effect_coverage.to_csv(output / "v4_1_variant_effect_coverage.tsv", sep="\t", index=False)
    sting_registry.to_parquet(output / "v4_1_sting_beesting_registry.parquet", index=False)
    sting_audit.to_csv(output / "v4_1_sting_beesting_denominator_audit.tsv", sep="\t", index=False)
    q_registry.to_parquet(output / "v4_1_q_identifiability_registry.parquet", index=False)
    q_audit.to_csv(output / "v4_1_q_identifiability_audit.tsv", sep="\t", index=False)
    r_pair_registry.to_parquet(output / "v4_1_r_pair_registry.parquet", index=False)
    r_audit.to_csv(output / "v4_1_r_identifiability_audit.tsv", sep="\t", index=False)
    distance_pairs.to_csv(output / "v4_1_distance_matched_distal_pairs.tsv", sep="\t", index=False)
    distance_summary.to_csv(output / "v4_1_distance_matched_distal_summary.tsv", sep="\t", index=False)
    direct_registry.to_csv(output / "v4_1_direct_supported_multigene_registry.tsv", sep="\t", index=False)
    direct_summary.to_csv(output / "v4_1_direct_supported_multigene_summary.tsv", sep="\t", index=False)
    artifact_readiness.to_csv(output / "v4_1_artifact_control_readiness.tsv", sep="\t", index=False)
    gate_summary.to_csv(output / "v4_1_gate_summary.tsv", sep="\t", index=False)
    _write_json(output / "v4_1_data_rescue_decision.json", decision)
    write_v4_1_report(
        output,
        {
            "resource_inventory": resource_inventory,
            "coordinate_report": coordinate_report,
            "abc_summary": abc_summary,
            "variant_effect_coverage": variant_effect_coverage,
            "sting_audit": sting_audit,
            "q_audit": q_audit,
            "r_audit": r_audit,
            "distance_summary": distance_summary,
            "direct_summary": direct_summary,
            "artifact_readiness": artifact_readiness,
            "gate_summary": gate_summary,
        },
        decision,
    )
    provenance_inputs = [
        path
        for path in (
            config.previous_v4_root / "v4_label_registry.parquet",
            config.previous_v4_root / "v4_candidate_universe.parquet",
            config.previous_v4_root / "v4_evidence_feature_matrix.parquet",
            config.previous_v4_root / "v4_decision.json",
        )
        if path.exists() and path.is_file()
    ]
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={"schema_version": "4.1.0", "analysis": "v4_1_identifiability_data_rescue"},
            input_paths=provenance_inputs,
            random_seed=config.seed,
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script.exists():
        for script in sorted(source_script.glob("run_v4_1_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return decision


def run_v4_1_step(
    config: V41IdentifiabilityDataRescueConfig,
    step: str,
    command: list[str] | None = None,
) -> dict[str, Any]:
    if step not in STEP_ORDER:
        raise ValueError(f"unknown V4.1 step: {step}")
    return run_v4_1_identifiability_data_rescue(config, command=command)
