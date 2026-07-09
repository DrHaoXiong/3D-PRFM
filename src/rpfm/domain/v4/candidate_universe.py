from __future__ import annotations

import numpy as np
import pandas as pd

from .config import V4Config
from .label_registry import load_v4_candidate_source
from .schemas import FEATURE_ROLE_MAP


def _numeric(frame: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
    if name in frame.columns:
        values = frame[name]
    else:
        values = pd.Series(default, index=frame.index)
    return pd.to_numeric(values, errors="coerce").fillna(default)


def build_candidate_universe(
    config: V4Config,
    label_registry: pd.DataFrame,
    candidates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    values = load_v4_candidate_source(config) if candidates is None else candidates.copy()
    if values.empty:
        return pd.DataFrame()
    base = label_registry.loc[:, ["pair_id", "query_id", "variant_id", "element_id", "gene_id"]].copy()
    out = base.copy()
    out["distance_to_tss"] = _numeric(values, "abs_distance_to_tss", np.nan)
    out["distance_rank"] = _numeric(values, "distance_rank", np.nan)
    out["nearest_tss_flag"] = _numeric(values, "nearest_tss", 0.0).gt(0.0)
    out["promoter_proximal_flag"] = _numeric(values, "promoter_proximal", 0.0).gt(0.0)
    out["abc_available"] = _numeric(values, "abc_missing", 1.0).le(0.0)
    out["abc_score"] = _numeric(values, "abc_score", 0.0)
    out["abc_rank"] = _numeric(values, "abc_rank", np.nan)
    out["re2g_available"] = False
    out["re2g_score"] = 0.0
    out["re2g_rank"] = np.nan
    out["contact_available"] = _numeric(values, "contact_log1p", 0.0).gt(0.0)
    out["contact_score"] = _numeric(values, "contact_log1p", 0.0)
    out["variant_effect_available"] = False
    out["variant_effect_score"] = 0.0
    out["perturbation_prior_available"] = False
    out["perturbation_prior_score"] = 0.0
    out["ccre_gene_link"] = _numeric(values, "ccre_gene_link", 0.0)
    out["enhancer_gene_link"] = _numeric(values, "enhancer_gene_link", 0.0)
    out["enhancer_activity_log1p"] = _numeric(values, "enhancer_activity_log1p", 0.0)
    out["promoter_activity_log1p"] = _numeric(values, "promoter_activity_log1p", 0.0)
    for feature in FEATURE_ROLE_MAP:
        if feature not in out.columns and feature in values.columns:
            out[feature] = _numeric(values, feature, 0.0)
    out["candidate_gene_count"] = _numeric(values, "candidate_count", np.nan)
    flags = []
    for row in out.itertuples(index=False):
        row_flags = ["distance_window"]
        if bool(row.nearest_tss_flag):
            row_flags.append("nearest_tss")
        if bool(row.abc_available):
            row_flags.append("abc")
        if bool(row.contact_available):
            row_flags.append("contact")
        if float(row.ccre_gene_link) > 0:
            row_flags.append("ccre_gene")
        if float(row.enhancer_gene_link) > 0:
            row_flags.append("enhancer_gene")
        flags.append(";".join(sorted(set(row_flags))))
    out["candidate_source_flags"] = flags
    out["candidate_inclusion_reason"] = "pre_label_candidate_universe"
    return out


def candidate_universe_diagnostics(universe: pd.DataFrame) -> dict[str, object]:
    if universe.empty:
        return {"query_count": 0, "pair_count": 0, "median_candidates_per_query": 0.0}
    counts = universe.groupby("query_id", sort=False).gene_id.nunique()
    return {
        "query_count": int(universe.query_id.nunique()),
        "pair_count": int(len(universe)),
        "median_candidates_per_query": float(counts.median()),
        "abc_available_fraction": float(universe.abc_available.mean()),
        "contact_available_fraction": float(universe.contact_available.mean()),
        "variant_effect_available_fraction": float(universe.variant_effect_available.mean()),
    }
