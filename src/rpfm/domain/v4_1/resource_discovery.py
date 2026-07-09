from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import V41IdentifiabilityDataRescueConfig


RESOURCE_SPECS = (
    ("previous_v4_registry", "Previous V4 registry", "previous_v4_registry", "frozen_denominator", "previous_v4_root"),
    ("ABC", "Nasser ABC or equivalent", "ABC", "abc_residualized_s0", "abc_root"),
    ("rE2G", "ENCODE-rE2G or equivalent", "rE2G", "strong_baseline_or_comparator", "re2g_root"),
    ("STING_seq", "STING-seq or equivalent", "STING_seq_or_equivalent", "heldout_variant_region_gene_truth", "sting_root"),
    ("beeSTING_seq", "beeSTING-seq or equivalent", "beeSTING_seq_or_equivalent", "heldout_variant_gene_truth", "beesting_root"),
    (
        "base_editing_variant_effect",
        "Base-editing variant effect",
        "base_editing_variant_effect",
        "new_variant_effect_truth_or_feature",
        "base_editing_root",
    ),
    ("MPRA_variant_effect", "MPRA variant effect", "MPRA_variant_effect", "new_variant_effect_feature", "mpra_root"),
    ("caQTL", "caQTL", "caQTL", "new_variant_effect_feature", "qtl_root"),
    ("hQTL", "hQTL", "hQTL", "new_variant_effect_feature", "qtl_root"),
    ("asQTL", "asQTL", "asQTL", "new_variant_effect_feature", "qtl_root"),
    (
        "allele_specific_accessibility",
        "Allele-specific accessibility",
        "allele_specific_accessibility",
        "new_variant_effect_feature",
        "allele_specific_root",
    ),
    ("motif_disruption", "Motif disruption", "motif_disruption", "new_variant_effect_feature", "motif_root"),
    (
        "sequence_model_delta",
        "Sequence-model delta",
        "sequence_model_delta",
        "new_variant_effect_feature",
        "sequence_model_delta_root",
    ),
    ("contact_map", "Contact map", "contact_map", "direct_support_or_gate", "contact_root"),
    ("CRISPRi_element_gene", "CRISPRi element-gene denominator", "CRISPRi_element_gene", "legacy_pair_truth", "v3_root"),
)


def _files(path: Path | None, limit: int = 5000) -> list[Path]:
    if path is None or not path.exists():
        return []
    if path.is_file():
        return [path]
    return [p for i, p in enumerate(path.rglob("*")) if p.is_file() and i < limit]


def _file_types(files: list[Path]) -> str:
    return ";".join(sorted({p.suffix.lower() or "<none>" for p in files}))


def build_resource_discovery(config: V41IdentifiabilityDataRescueConfig) -> pd.DataFrame:
    rows = []
    for resource_id, resource_name, resource_class, expected_role, attr in RESOURCE_SPECS:
        path = getattr(config, attr)
        files = _files(path)
        if path is None:
            status = "NOT_CONFIGURED"
            reason = "resource_path_not_configured"
        elif not path.exists():
            status = "PATH_MISSING"
            reason = "configured_path_missing"
        elif not files:
            status = "CONFIGURED_BUT_EMPTY"
            reason = "no_files_detected"
        elif resource_id in {"previous_v4_registry", "ABC", "STING_seq", "beeSTING_seq", "contact_map", "CRISPRi_element_gene"}:
            status = "LOADED"
            reason = ""
        else:
            status = "NOT_IMPLEMENTED"
            reason = "resource_discovered_but_no_v4_1_loader_or_schema_adapter"
        rows.append(
            {
                "resource_id": resource_id,
                "resource_name": resource_name,
                "resource_class": resource_class,
                "expected_role": expected_role,
                "configured_path": str(path) if path is not None else "",
                "path_exists": bool(path is not None and path.exists()),
                "files_detected": len(files),
                "file_types": _file_types(files),
                "ingestion_status": status,
                "failure_reason": reason,
                "notes": "resource discovery only; usability is resolved in downstream audits",
            }
        )
    return pd.DataFrame(rows)
