from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import V41IdentifiabilityDataRescueConfig


@dataclass(frozen=True)
class V41BaseTables:
    label_registry: pd.DataFrame
    candidate_universe: pd.DataFrame
    evidence: pd.DataFrame


def _read_optional_parquet(path):
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def load_previous_v4_tables(config: V41IdentifiabilityDataRescueConfig) -> V41BaseTables:
    root = config.previous_v4_root
    label_registry = _read_optional_parquet(root / "v4_label_registry.parquet")
    candidate_universe = _read_optional_parquet(root / "v4_candidate_universe.parquet")
    evidence = _read_optional_parquet(root / "v4_evidence_feature_matrix.parquet")
    return V41BaseTables(label_registry, candidate_universe, evidence)


def supervised_pairs(label_registry: pd.DataFrame) -> pd.DataFrame:
    if label_registry.empty:
        return label_registry.copy()
    return label_registry.loc[
        label_registry.label_status.isin(["positive", "assayed_nonhit"])
    ].copy()


def pair_level_frame(tables: V41BaseTables) -> pd.DataFrame:
    if tables.label_registry.empty:
        return pd.DataFrame()
    base_cols = [
        "pair_id",
        "query_id",
        "variant_id",
        "element_id",
        "gene_id",
        "gene_symbol",
        "dataset_id",
        "cell_context",
        "label_status",
        "label_value",
        "assayed_status",
        "distance_to_tss",
        "is_distal",
        "is_promoter_proximal",
        "is_nearest_gene",
        "candidate_gene_count",
    ]
    out = tables.label_registry.loc[:, [c for c in base_cols if c in tables.label_registry.columns]].copy()
    if not tables.candidate_universe.empty:
        candidate_cols = [
            "pair_id",
            "distance_rank",
            "nearest_tss_flag",
            "promoter_proximal_flag",
            "abc_available",
            "abc_score",
            "abc_rank",
            "re2g_available",
            "re2g_score",
            "contact_available",
            "variant_effect_available",
            "ccre_gene_link",
            "enhancer_gene_link",
            "enhancer_activity_log1p",
        ]
        out = out.merge(
            tables.candidate_universe.loc[:, [c for c in candidate_cols if c in tables.candidate_universe.columns]],
            on="pair_id",
            how="left",
        )
    if not tables.evidence.empty:
        evidence_cols = [
            "pair_id",
            "contact_log1p",
            "contact_available",
            "variant_effect_available",
            "coverage_score",
            "assay_depth",
            "promoter_degree",
            "contact_source_count",
            "direct_evidence_source_count",
            "evidence_agreement",
        ]
        existing = [c for c in evidence_cols if c in tables.evidence.columns]
        ev = tables.evidence.loc[:, existing].copy()
        # Prefer candidate flags when already present; add evidence-only fields with suffix cleanup.
        out = out.merge(ev, on="pair_id", how="left", suffixes=("", "_evidence"))
        for name in ("contact_available", "variant_effect_available"):
            alt = f"{name}_evidence"
            if alt in out.columns:
                out[name] = out.get(name, False).fillna(False).astype(bool) | out[alt].fillna(False).astype(bool)
                out = out.drop(columns=[alt])
    for name in ("abc_available", "re2g_available", "contact_available", "variant_effect_available"):
        if name not in out.columns:
            out[name] = False
        out[name] = out[name].fillna(False).astype(bool)
    for name in ("abc_score", "re2g_score", "contact_log1p", "coverage_score", "assay_depth", "promoter_degree"):
        if name not in out.columns:
            out[name] = 0.0
        out[name] = pd.to_numeric(out[name], errors="coerce").fillna(0.0)
    return out
