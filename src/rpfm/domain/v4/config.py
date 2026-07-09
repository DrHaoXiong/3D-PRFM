from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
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


def _path_dict(values: dict[str, Any] | None) -> dict[str, Path]:
    return {str(key): _path(value) for key, value in (values or {}).items() if _path(value)}


@dataclass(frozen=True)
class V4Config:
    output_dir: Path = Path("/mnt/d/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629")
    v3_root: Path | None = Path(
        "/mnt/d/3D_RPFM/storage/processed/v3_3_selected_contact_v3_2_rerun_standard_20260629"
    )
    benchmark_roots: dict[str, Path] = field(default_factory=dict)
    evidence_roots: dict[str, Path] = field(default_factory=dict)
    gwas_signal_root: Path | None = None
    random_seed: int = 20260629

    require_assayed_nonhits: bool = True
    allow_missing_as_negative: bool = False
    min_primary_positive_count: int = 100
    min_primary_nonhit_count: int = 500
    min_primary_query_count: int = 300
    min_multigene_query_fraction: float = 0.30
    min_distal_positive_count: int = 50

    min_direct_supported_query_fraction: float = 0.10
    min_direct_supported_positives: int = 100
    min_direct_supported_nonhits: int = 500
    min_median_direct_supported_candidates_per_query: float = 1.0

    require_abc_overlap_for_primary: bool = True
    min_abc_available_fraction: float = 0.50
    min_distance_matched_pairs_per_bin: int = 50

    max_abs_corr_with_distance: float = 0.70
    max_abs_corr_with_abc: float = 0.70
    max_abs_corr_with_promoter: float = 0.70
    min_feature_nonzero_rate: float = 0.01
    min_residual_association: float = 0.0

    n_bootstrap: int = 500
    bootstrap_group: str = "query"
    ci_alpha: float = 0.05
    max_delta_auprc_ci_width: float = 0.05
    require_logloss_noninferiority: bool = True
    logloss_noninferiority_margin: float = 0.005

    split_strategy: str = "chromosome_or_query_grouped"
    holdout_fraction: float = 0.20

    baseline_model: str = "l2_logistic"
    residual_model: str = "l2_logistic"
    calibration: str = "platt_if_identifiable"


def load_v4_config(path: str | Path | None = None) -> V4Config:
    if path is None:
        return V4Config()
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    evaluation = raw.get("evaluation", {}) or {}
    gates = raw.get("gates", {}) or {}
    model = raw.get("model", {}) or {}
    config = V4Config(
        output_dir=_path(raw.get("output_dir")) or V4Config.output_dir,
        v3_root=_path(raw.get("v3_root")),
        benchmark_roots=_path_dict(raw.get("benchmark_roots")),
        evidence_roots=_path_dict(raw.get("evidence_roots")),
        gwas_signal_root=_path(raw.get("gwas_signal_root")),
        random_seed=int(model.get("random_seed", raw.get("random_seed", 20260629))),
    )
    updates: dict[str, Any] = {}
    for key in (
        "min_primary_positive_count",
        "min_primary_nonhit_count",
        "min_primary_query_count",
        "min_direct_supported_query_fraction",
        "min_direct_supported_positives",
        "min_direct_supported_nonhits",
        "min_abc_available_fraction",
        "max_delta_auprc_ci_width",
    ):
        if key in gates:
            updates[key] = gates[key]
    if "n_bootstrap" in evaluation:
        updates["n_bootstrap"] = evaluation["n_bootstrap"]
    if "bootstrap_group" in evaluation:
        updates["bootstrap_group"] = evaluation["bootstrap_group"]
    if "ci_alpha" in evaluation:
        updates["ci_alpha"] = evaluation["ci_alpha"]
    if "baseline_model" in model:
        updates["baseline_model"] = model["baseline_model"]
    if "residual_model" in model:
        updates["residual_model"] = model["residual_model"]
    if "calibration" in model:
        updates["calibration"] = model["calibration"]
    if "split_strategy" in model:
        updates["split_strategy"] = model["split_strategy"]
    return replace(config, **updates)


def default_config_dict() -> dict[str, Any]:
    return {
        "output_dir": "D:/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629",
        "v3_root": (
            "D:/3D_RPFM/storage/processed/"
            "v3_3_selected_contact_v3_2_rerun_standard_20260629"
        ),
        "benchmark_roots": {
            "sting_beesting": "D:/3D_RPFM/storage/raw/sting_beesting",
            "encode_re2g": (
                "D:/3D_RPFM/storage/processed/"
                "v3_1_residual_decontamination_20260628"
            ),
            "fulco": "D:/3D_RPFM/storage/raw/fulco",
            "gasperini": "D:/3D_RPFM/storage/raw/gasperini",
        },
        "evidence_roots": {
            "abc": "D:/3D_RPFM/storage/raw/abc",
            "re2g": "D:/3D_RPFM/storage/raw/re2g",
            "contact": (
                "D:/3D_RPFM/storage/processed/"
                "v3_3_source_aware_contact_gating_final_20260629"
            ),
            "variant_effect": "D:/3D_RPFM/storage/raw/variant_effect",
            "qtl": "D:/3D_RPFM/storage/raw/qtl",
        },
        "evaluation": {
            "primary_delta": "M5_minus_M2",
            "bootstrap_group": "query",
            "n_bootstrap": 500,
            "ci_alpha": 0.05,
        },
        "gates": {
            "min_primary_positive_count": 100,
            "min_primary_nonhit_count": 500,
            "min_primary_query_count": 300,
            "min_direct_supported_query_fraction": 0.10,
            "min_direct_supported_positives": 100,
            "min_direct_supported_nonhits": 500,
            "min_abc_available_fraction": 0.50,
            "max_delta_auprc_ci_width": 0.05,
        },
        "model": {
            "baseline_model": "l2_logistic",
            "residual_model": "l2_logistic",
            "calibration": "platt_if_identifiable",
            "split_strategy": "query_grouped_or_chromosome_blocked",
            "random_seed": 20260629,
        },
    }
