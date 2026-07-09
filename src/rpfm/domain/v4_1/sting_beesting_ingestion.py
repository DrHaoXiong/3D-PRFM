from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import V41IdentifiabilityDataRescueConfig
from .schemas import ALLOWED_LABEL_STATUSES

STING_COLUMNS = [
    "record_id",
    "resource_name",
    "assay_type",
    "cell_context",
    "query_id",
    "variant_id",
    "region_id",
    "element_id",
    "gene_id",
    "gene_symbol",
    "effect_size",
    "p_value",
    "fdr",
    "label_status",
    "assayed_status",
    "positive_status",
    "nonhit_status",
    "candidate_universe_status",
    "coordinate_build",
    "source_build",
    "canonical_build",
    "leakage_group",
    "train_allowed",
    "heldout_allowed",
    "notes",
]


def _registry_path(root: Path | None) -> Path | None:
    if root is None:
        return None
    path = root / "label_registry_sting.parquet"
    return path if path.exists() else None


def ingest_sting_beesting(
    config: V41IdentifiabilityDataRescueConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = _registry_path(config.sting_root)
    if path is None:
        empty = pd.DataFrame(columns=STING_COLUMNS)
        status = "PATH_MISSING" if config.sting_root is not None else "NOT_CONFIGURED"
        audit = pd.DataFrame(
            [
                {
                    "resource_name": "STING_beeSTING",
                    "records_loaded": 0,
                    "positive_count": 0,
                    "assayed_nonhit_count": 0,
                    "ambiguous_count": 0,
                    "unusable_count": 0,
                    "candidate_universe_complete": False,
                    "denominator_status": status,
                    "failure_reason": "label_registry_sting.parquet_not_found",
                }
            ]
        )
        return empty, audit
    raw = pd.read_parquet(path)
    out = pd.DataFrame()
    out["record_id"] = raw.get("query_id", raw.index.astype(str)).astype(str) + "|" + raw.get(
        "candidate_gene_ensembl", raw.get("candidate_gene_symbol", "")
    ).astype(str)
    out["resource_name"] = raw.get("dataset", "STING_beeSTING").astype(str)
    out["assay_type"] = raw.get("perturbation_unit", "STING_or_beeSTING").astype(str)
    out["cell_context"] = raw.get("cell_context", "").astype(str)
    out["query_id"] = raw.get("query_id", "").astype(str)
    out["variant_id"] = raw.get("variant_id", "").astype(str)
    out["region_id"] = raw.get("query_id", "").astype(str)
    out["element_id"] = raw.get("cCRE_id", raw.get("query_id", "")).fillna("").astype(str)
    out["gene_id"] = raw.get("candidate_gene_ensembl", "").fillna("").astype(str)
    out["gene_symbol"] = raw.get("candidate_gene_symbol", "").fillna("").astype(str)
    out["effect_size"] = pd.to_numeric(raw.get("effect_size", np.nan), errors="coerce")
    out["p_value"] = pd.to_numeric(raw.get("p_value", np.nan), errors="coerce")
    out["fdr"] = pd.to_numeric(raw.get("fdr", np.nan), errors="coerce")
    status = raw.get("label_status", "ambiguous").astype(str)
    out["label_status"] = status.where(status.isin(ALLOWED_LABEL_STATUSES), "ambiguous")
    out["assayed_status"] = raw.get("assayed_status", "").astype(str)
    out["positive_status"] = out.label_status.eq("positive")
    out["nonhit_status"] = out.label_status.eq("assayed_nonhit")
    out["candidate_universe_status"] = np.where(
        raw.get("usable_for_ranking", False).fillna(False).astype(bool),
        "available_for_ranking",
        "incomplete_or_diagnostic_only",
    )
    out["coordinate_build"] = raw.get("genome_build", "").astype(str)
    out["source_build"] = raw.get("genome_build", "").astype(str)
    out["canonical_build"] = "GRCh38"
    out["leakage_group"] = out.resource_name + "|" + out.cell_context
    out["train_allowed"] = False
    out["heldout_allowed"] = raw.get("heldout_status", "untouched").astype(str).eq("untouched")
    out["notes"] = raw.get("notes", "").astype(str)
    positive_count = int(out.positive_status.sum())
    nonhit_count = int(out.nonhit_status.sum())
    denominator_status = "LOADED" if positive_count > 0 and nonhit_count > 0 else "DENOMINATOR_INCOMPLETE"
    audit = pd.DataFrame(
        [
            {
                "resource_name": "STING_beeSTING",
                "records_loaded": int(len(out)),
                "positive_count": positive_count,
                "assayed_nonhit_count": nonhit_count,
                "ambiguous_count": int(out.label_status.eq("ambiguous").sum()),
                "unusable_count": int(out.label_status.eq("unusable").sum()),
                "candidate_universe_complete": bool(out.candidate_universe_status.eq("available_for_ranking").any()),
                "denominator_status": denominator_status,
                "failure_reason": ""
                if denominator_status == "LOADED"
                else "positive_or_assayed_nonhit_denominator_incomplete",
            }
        ]
    )
    return out.loc[:, STING_COLUMNS], audit
