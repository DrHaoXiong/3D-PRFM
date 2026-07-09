from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml


def _path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    text = str(value)
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if os.name != "nt" and match:
        drive = match.group(1).lower()
        rest = match.group(2).replace("\\", "/")
        return Path(f"/mnt/{drive}/{rest}")
    return Path(text)


@dataclass(frozen=True)
class V41IdentifiabilityDataRescueConfig:
    output_dir: Path = Path("/mnt/d/3D_RPFM/storage/processed/v4_1_identifiability_data_rescue_20260629")
    previous_v4_root: Path = Path("/mnt/d/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629")
    v3_root: Path | None = Path("/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628")
    seed: int = 20260629

    abc_root: Path | None = Path("/mnt/d/3D_RPFM/storage/raw/regulatory/nasser_2021/ABC-Output")
    re2g_root: Path | None = Path("/mnt/d/3D_RPFM/storage/raw/re2g")
    sting_root: Path | None = Path("/mnt/d/3D_RPFM/storage/processed/v2_sting_benchmark_20260625")
    beesting_root: Path | None = Path("/mnt/d/3D_RPFM/storage/processed/v2_sting_benchmark_20260625")
    base_editing_root: Path | None = Path("/mnt/d/3D_RPFM/storage/raw/variant_effect")
    mpra_root: Path | None = Path("/mnt/d/3D_RPFM/storage/raw/mpra")
    qtl_root: Path | None = Path("/mnt/d/3D_RPFM/storage/raw/qtl")
    motif_root: Path | None = Path("/mnt/d/3D_RPFM/storage/raw/motif")
    sequence_model_delta_root: Path | None = Path("/mnt/d/3D_RPFM/storage/raw/sequence_model_delta")
    allele_specific_root: Path | None = Path("/mnt/d/3D_RPFM/storage/raw/allele_specific")
    contact_root: Path | None = Path(
        "/mnt/d/3D_RPFM/storage/processed/v3_3_source_aware_contact_gating_final_20260629"
    )

    canonical_build: str = "GRCh38"
    allow_liftover: bool = True

    min_q_positive_count: int = 100
    min_q_assayed_nonassignable_count: int = 300
    min_q_query_count: int = 200
    min_variant_effect_positive_count: int = 50
    min_variant_effect_nonhit_count: int = 100
    min_variant_effect_available_fraction: float = 0.05

    min_pair_positive_count: int = 100
    min_pair_nonhit_count: int = 500
    min_pair_query_count: int = 300
    min_multigene_query_fraction: float = 0.30
    min_median_candidates_per_query: float = 2.0
    min_direct_supported_query_fraction: float = 0.10
    min_direct_supported_nonhits: int = 500

    min_abc_available_fraction: float = 0.50
    min_distance_matched_positive_count: int = 100
    min_distance_matched_nonhit_count: int = 300
    min_distance_matched_query_count: int = 200

    require_degree_control_ready: bool = True
    require_coverage_control_ready: bool = True
    require_source_meta_control_ready: bool = True
    diagnostic_only_if_any_primary_gate_fails: bool = True


def load_v4_1_config(path: str | Path | None = None) -> V41IdentifiabilityDataRescueConfig:
    if path is None:
        return V41IdentifiabilityDataRescueConfig()
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    updates: dict[str, Any] = {}
    path_fields = {
        "output_dir",
        "previous_v4_root",
        "v3_root",
        "abc_root",
        "re2g_root",
        "sting_root",
        "beesting_root",
        "base_editing_root",
        "mpra_root",
        "qtl_root",
        "motif_root",
        "sequence_model_delta_root",
        "allele_specific_root",
        "contact_root",
    }
    for key, value in raw.items():
        if key in path_fields:
            updates[key] = _path(value)
        elif hasattr(V41IdentifiabilityDataRescueConfig, key):
            updates[key] = value
    gates = raw.get("gates", {}) or {}
    for key, value in gates.items():
        if hasattr(V41IdentifiabilityDataRescueConfig, key):
            updates[key] = value
    return replace(V41IdentifiabilityDataRescueConfig(), **updates)


def default_config_dict() -> dict[str, object]:
    cfg = V41IdentifiabilityDataRescueConfig()
    return {
        "output_dir": "D:/3D_RPFM/storage/processed/v4_1_identifiability_data_rescue_20260629",
        "previous_v4_root": "D:/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629",
        "v3_root": "D:/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628",
        "abc_root": "D:/3D_RPFM/storage/raw/regulatory/nasser_2021/ABC-Output",
        "re2g_root": "D:/3D_RPFM/storage/raw/re2g",
        "sting_root": "D:/3D_RPFM/storage/processed/v2_sting_benchmark_20260625",
        "beesting_root": "D:/3D_RPFM/storage/processed/v2_sting_benchmark_20260625",
        "base_editing_root": "D:/3D_RPFM/storage/raw/variant_effect",
        "mpra_root": "D:/3D_RPFM/storage/raw/mpra",
        "qtl_root": "D:/3D_RPFM/storage/raw/qtl",
        "motif_root": "D:/3D_RPFM/storage/raw/motif",
        "sequence_model_delta_root": "D:/3D_RPFM/storage/raw/sequence_model_delta",
        "allele_specific_root": "D:/3D_RPFM/storage/raw/allele_specific",
        "contact_root": "D:/3D_RPFM/storage/processed/v3_3_source_aware_contact_gating_final_20260629",
        "canonical_build": cfg.canonical_build,
        "allow_liftover": cfg.allow_liftover,
        "gates": {
            "min_q_positive_count": cfg.min_q_positive_count,
            "min_q_assayed_nonassignable_count": cfg.min_q_assayed_nonassignable_count,
            "min_q_query_count": cfg.min_q_query_count,
            "min_variant_effect_positive_count": cfg.min_variant_effect_positive_count,
            "min_variant_effect_nonhit_count": cfg.min_variant_effect_nonhit_count,
            "min_variant_effect_available_fraction": cfg.min_variant_effect_available_fraction,
            "min_pair_positive_count": cfg.min_pair_positive_count,
            "min_pair_nonhit_count": cfg.min_pair_nonhit_count,
            "min_pair_query_count": cfg.min_pair_query_count,
            "min_multigene_query_fraction": cfg.min_multigene_query_fraction,
            "min_median_candidates_per_query": cfg.min_median_candidates_per_query,
            "min_direct_supported_query_fraction": cfg.min_direct_supported_query_fraction,
            "min_direct_supported_nonhits": cfg.min_direct_supported_nonhits,
            "min_abc_available_fraction": cfg.min_abc_available_fraction,
            "min_distance_matched_positive_count": cfg.min_distance_matched_positive_count,
            "min_distance_matched_nonhit_count": cfg.min_distance_matched_nonhit_count,
            "min_distance_matched_query_count": cfg.min_distance_matched_query_count,
        },
    }
