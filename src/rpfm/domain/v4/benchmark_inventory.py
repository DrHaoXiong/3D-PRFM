from __future__ import annotations

import pandas as pd

from .config import V4Config


def _decision(row: dict[str, object], config: V4Config) -> str:
    if int(row["positive_count"]) < config.min_primary_positive_count:
        return "DENOMINATOR_FAILED"
    if int(row["assayed_nonhit_count"]) < config.min_primary_nonhit_count:
        return "DENOMINATOR_FAILED"
    if float(row["abc_available_fraction"]) < config.min_abc_available_fraction:
        return "COVERAGE_FAILED"
    if float(row["contact_available_fraction"]) <= 0 and float(row["variant_effect_available_fraction"]) <= 0:
        return "COVERAGE_FAILED"
    return "PRIMARY_ALLOWED"


def build_benchmark_inventory(
    config: V4Config,
    label_registry: pd.DataFrame,
    candidate_universe: pd.DataFrame,
) -> pd.DataFrame:
    if label_registry.empty:
        return pd.DataFrame()
    rows = []
    grouped = label_registry.groupby(["dataset_id", "cell_context"], sort=False)
    for (dataset_id, context), group in grouped:
        subset_universe = candidate_universe.loc[candidate_universe.pair_id.isin(set(group.pair_id))]
        positives = group.label_status.eq("positive")
        nonhits = group.label_status.eq("assayed_nonhit")
        query_count = int(group.query_id.nunique())
        multi_gene = (
            group.groupby("query_id", sort=False).gene_id.nunique().gt(1).sum()
            if "gene_id" in group.columns
            else 0
        )
        row = {
            "dataset_id": str(dataset_id),
            "dataset_name": str(dataset_id),
            "assay_type": "CRISPR_or_perturbation_registry",
            "cell_context": str(context),
            "coordinate_build": "GRCh38_or_source_reported",
            "query_unit": "element_or_region",
            "pair_unit": "query_gene_pair",
            "positive_definition": "explicit positive label",
            "nonhit_definition": "explicit assayed non-hit label",
            "candidate_universe_definition": "distance/annotation/evidence union independent of labels",
            "positive_count": int(positives.sum()),
            "assayed_nonhit_count": int(nonhits.sum()),
            "query_count": query_count,
            "multi_gene_query_count": int(multi_gene),
            "distal_positive_count": int((positives & group.is_distal).sum()),
            "abc_available_fraction": float(subset_universe.abc_available.mean())
            if "abc_available" in subset_universe.columns and len(subset_universe)
            else 0.0,
            "contact_available_fraction": float(subset_universe.contact_available.mean())
            if "contact_available" in subset_universe.columns and len(subset_universe)
            else 0.0,
            "variant_effect_available_fraction": float(
                subset_universe.variant_effect_available.mean()
            )
            if "variant_effect_available" in subset_universe.columns and len(subset_universe)
            else 0.0,
            "train_allowed": not str(group.split_group.iloc[0]).startswith("heldout"),
            "validation_allowed": True,
            "heldout_allowed": bool(group.split_group.astype(str).eq("heldout").any()),
            "leakage_risk": "ABC/rE2G training provenance must be checked",
            "notes": "V4 inventory row generated from frozen V3/V4 registry",
        }
        row["benchmark_decision"] = _decision(row, config)
        rows.append(row)
    return pd.DataFrame(rows)
