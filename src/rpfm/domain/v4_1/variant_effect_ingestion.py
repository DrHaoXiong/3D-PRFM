from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import V41IdentifiabilityDataRescueConfig
from .denominator_builder import V41BaseTables
from .schemas import VARIANT_EFFECT_EVIDENCE_TYPES

VARIANT_EFFECT_COLUMNS = [
    "variant_id",
    "chromosome",
    "position",
    "ref",
    "alt",
    "element_id",
    "gene_id",
    "context",
    "evidence_type",
    "effect_size",
    "effect_direction",
    "p_value",
    "fdr",
    "score",
    "available",
    "assayed_status",
    "positive_status",
    "nonhit_status",
    "source_resource",
    "leakage_group",
    "coordinate_status",
    "notes",
]


def _candidate_files(root: Path | None) -> list[Path]:
    if root is None or not root.exists():
        return []
    if root.is_file():
        return [root]
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".tsv", ".csv", ".parquet"}]


def build_variant_effect_evidence(
    config: V41IdentifiabilityDataRescueConfig,
    tables: V41BaseTables,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # V4.1 records availability honestly. Generic loaders are deliberately
    # conservative: files without an explicit schema adapter are not interpreted
    # as labels.
    roots = {
        "base_editing_variant_effect": config.base_editing_root,
        "MPRA_variant_effect": config.mpra_root,
        "caQTL_support": config.qtl_root,
        "hQTL_support": config.qtl_root,
        "asQTL_support": config.qtl_root,
        "allele_specific_accessibility": config.allele_specific_root,
        "motif_disruption_score": config.motif_root,
        "sequence_model_delta_accessibility": config.sequence_model_delta_root,
        "sequence_model_delta_expression": config.sequence_model_delta_root,
    }
    evidence = pd.DataFrame(columns=VARIANT_EFFECT_COLUMNS)
    rows = []
    supervised = (
        tables.label_registry.loc[tables.label_registry.label_status.isin(["positive", "assayed_nonhit"])]
        if not tables.label_registry.empty
        else pd.DataFrame()
    )
    for evidence_type in VARIANT_EFFECT_EVIDENCE_TYPES:
        root = roots.get(evidence_type)
        files = _candidate_files(root)
        loaded = 0
        status = "PATH_MISSING" if root is not None and not root.exists() else "NOT_CONFIGURED"
        if root is not None and root.exists() and not files:
            status = "CONFIGURED_BUT_EMPTY"
        elif files:
            status = "NOT_IMPLEMENTED"
        rows.append(
            {
                "evidence_type": evidence_type,
                "configured_path": str(root) if root is not None else "",
                "files_detected": len(files),
                "records_loaded": loaded,
                "available_pair_count": 0,
                "available_fraction_all": 0.0,
                "available_fraction_positives": 0.0,
                "available_fraction_assayed_nonhits": 0.0,
                "available_fraction_distal_pairs": 0.0,
                "available_fraction_direct_supported_pairs": 0.0,
                "available_fraction_abc_overlap_pairs": 0.0,
                "available_fraction_multigene_queries": 0.0,
                "positive_available_count": 0,
                "nonhit_available_count": 0,
                "supervised_pair_count": int(len(supervised)),
                "ingestion_status": status,
                "failure_reason": "no_schema_adapter_or_no_files;missing_is_not_nonhit",
            }
        )
    return evidence, pd.DataFrame(rows)
