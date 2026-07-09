from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import V4Config
from .schemas import FEATURE_ROLE_MAP


EXPECTED_EVIDENCE_RESOURCES = (
    ("STING_seq", "perturbation_benchmark", "external_heldout_variant_or_region_gene_support", "sting_beesting"),
    ("beeSTING_seq", "perturbation_benchmark", "external_heldout_variant_or_region_gene_support", "sting_beesting"),
    ("base_editing_variant_effect", "variant_effect", "new_variant_effect_evidence", "variant_effect"),
    ("motif_disruption", "variant_effect", "new_variant_effect_evidence", "variant_effect"),
    ("caQTL", "qtl", "new_variant_effect_evidence", "qtl"),
    ("hQTL", "qtl", "new_variant_effect_evidence", "qtl"),
    ("asQTL", "qtl", "new_variant_effect_evidence", "qtl"),
    ("allele_specific_accessibility", "variant_effect", "new_variant_effect_evidence", "variant_effect"),
    ("sequence_model_delta_accessibility", "variant_effect", "new_variant_effect_evidence", "variant_effect"),
    ("sequence_model_delta_expression", "variant_effect", "new_variant_effect_evidence", "variant_effect"),
)


PRIMARY_RESIDUAL_FEATURES = tuple(
    feature
    for feature, role in FEATURE_ROLE_MAP.items()
    if role
    in {
        "legacy_regulatory_annotation",
        "legacy_activity_feature",
        "new_variant_effect_evidence",
        "perturbation_derived_residual",
        "context_specific_molecular_evidence",
        "path_specificity_evidence",
    }
)

CONTACT_QC_FEATURES = (
    "contact_available",
    "contact_source",
    "contact_assay_type",
    "contact_context",
    "contact_log1p",
    "contact_distance_residual",
    "contact_source_reliability",
    "contact_gate",
    "contact_degree",
    "promoter_contact_degree",
)

ARTIFACT_ONLY_FEATURES = tuple(
    feature for feature, role in FEATURE_ROLE_MAP.items() if role == "artifact_only"
)

ALL_AUDIT_FEATURES = tuple(FEATURE_ROLE_MAP)


def _selected_contact_path(config: V4Config) -> Path | None:
    root = config.evidence_roots.get("contact")
    if root is None:
        return None
    candidates = [
        root / "v3_3_selected_primary_contact_pairs.parquet",
        root / "v3_2b_primary_contact_pair_scores.parquet",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _configured_resource_path(config: V4Config, resource_key: str) -> Path | None:
    if resource_key == "sting_beesting":
        return config.benchmark_roots.get(resource_key)
    return config.evidence_roots.get(resource_key)


def build_evidence_ingestion_status(config: V4Config) -> pd.DataFrame:
    rows = []
    for resource_name, resource_class, expected_role, config_key in EXPECTED_EVIDENCE_RESOURCES:
        path = _configured_resource_path(config, config_key)
        if path is None:
            status = "NOT_CONFIGURED"
            files = []
            exists = False
            reason = "resource_path_not_configured"
        else:
            exists = path.exists()
            files = [file for file in path.glob("*") if file.is_file()] if exists and path.is_dir() else ([path] if exists and path.is_file() else [])
            if not exists:
                status = "PATH_MISSING"
                reason = "configured_path_missing"
            elif not files:
                status = "CONFIGURED_BUT_EMPTY"
                reason = "no_files_detected"
            else:
                status = "NOT_IMPLEMENTED"
                reason = "v4_scaffold_has_no_loader_for_this_new_evidence_source"
        rows.append(
            {
                "resource_name": resource_name,
                "resource_class": resource_class,
                "expected_role": expected_role,
                "configured_path": str(path) if path is not None else "",
                "path_exists": exists,
                "files_detected": len(files),
                "records_loaded": 0,
                "positive_count": 0,
                "assayed_nonhit_count": 0,
                "variant_effect_records": 0,
                "coordinate_build": "",
                "ingestion_status": status,
                "failure_reason": reason,
            }
        )
    return pd.DataFrame(rows)


def build_evidence_feature_matrix(config: V4Config, universe: pd.DataFrame) -> pd.DataFrame:
    out = universe.copy()
    contact_path = _selected_contact_path(config)
    if contact_path is not None:
        contacts = pd.read_parquet(contact_path)
        if not contacts.empty:
            summary = (
                contacts.groupby(["variant_id", "gene_id"], sort=False)
                .agg(
                    rescued_contact_score_sum=("loop_score_sum", "sum"),
                    rescued_contact_loop_count=("loop_count", "sum"),
                    contact_source=("resource_id", lambda x: ";".join(sorted(set(map(str, x))))),
                    contact_assay_type=("assay", lambda x: ";".join(sorted(set(map(str, x))))),
                    contact_context=("context_id", lambda x: ";".join(sorted(set(map(str, x))))),
                )
                .reset_index()
            )
            out = out.merge(summary, on=["variant_id", "gene_id"], how="left")
    for column in ("rescued_contact_score_sum", "rescued_contact_loop_count"):
        if column not in out.columns:
            out[column] = 0.0
        out[column] = pd.to_numeric(out[column], errors="coerce").fillna(0.0)
    out["contact_log1p"] = np.maximum(
        pd.to_numeric(out.get("contact_score", 0.0), errors="coerce").fillna(0.0),
        np.log1p(out.rescued_contact_score_sum.clip(lower=0.0)),
    )
    out["contact_available"] = out.contact_log1p.gt(0.0)
    out["contact_gate"] = out.contact_available.astype(float)
    out["contact_source_reliability"] = out.contact_gate
    out["contact_distance_residual"] = 0.0
    out["contact_degree"] = out.groupby("gene_id", sort=False).contact_available.transform("sum")
    out["promoter_contact_degree"] = out.contact_degree
    for column in ("contact_source", "contact_assay_type", "contact_context"):
        if column not in out.columns:
            out[column] = ""
        out[column] = out[column].fillna("")
    out["contact_source_count"] = out.contact_source.astype(str).str.split(";").map(
        lambda values: 0 if values == [""] else len(set(values))
    )
    out["coverage_score"] = out.get("coverage_score", 0.0)
    out["assay_quality"] = out.get("assay_quality", 0.0)
    out["assay_depth"] = out.rescued_contact_loop_count
    out["promoter_degree"] = out.promoter_contact_degree
    promoter_degree = pd.to_numeric(out.promoter_degree, errors="coerce").fillna(0.0)
    out["promoter_degree_percentile"] = (
        promoter_degree.rank(method="average", pct=True).fillna(0.0)
        if len(promoter_degree)
        else 0.0
    )
    out["mapping_confidence"] = 1.0
    out["direct_evidence_source_count"] = (
        out.contact_available.astype(int)
        + pd.to_numeric(out.get("ccre_gene_link", 0.0), errors="coerce").fillna(0.0).gt(0.0).astype(int)
        + pd.to_numeric(out.get("enhancer_gene_link", 0.0), errors="coerce").fillna(0.0).gt(0.0).astype(int)
    )
    out["evidence_agreement"] = out.direct_evidence_source_count.gt(1).astype(float)
    for feature in PRIMARY_RESIDUAL_FEATURES:
        if feature not in out.columns:
            out[feature] = 0.0
        out[feature] = pd.to_numeric(out[feature], errors="coerce").fillna(0.0)
    new_variant_features = [
        feature
        for feature, role in FEATURE_ROLE_MAP.items()
        if role == "new_variant_effect_evidence"
    ]
    out["variant_effect_available"] = (
        out.loc[:, new_variant_features].apply(pd.to_numeric, errors="coerce").fillna(0.0).ne(0.0).any(axis=1)
        if new_variant_features
        else False
    )
    for feature in CONTACT_QC_FEATURES:
        if feature not in out.columns:
            out[feature] = 0.0
    for feature in ARTIFACT_ONLY_FEATURES:
        out[feature] = pd.to_numeric(out.get(feature, 0.0), errors="coerce").fillna(0.0)
    return out
