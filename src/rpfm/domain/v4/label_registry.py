from __future__ import annotations

import numpy as np
import pandas as pd

from .config import V4Config
from .schemas import ALLOWED_LABEL_STATUSES, SUPERVISED_LABEL_STATUSES


def _candidate_path(config: V4Config) -> object:
    roots = dict(config.benchmark_roots)
    if "encode_re2g" in roots:
        return roots["encode_re2g"] / "encode_re2g_v3_1_candidates.parquet"
    if config.v3_root is not None:
        direct = config.v3_root / "encode_re2g_v3_1_candidates.parquet"
        if direct.exists():
            return direct
    return None


def load_v4_candidate_source(config: V4Config) -> pd.DataFrame:
    path = _candidate_path(config)
    if path is None or not path.exists():
        return pd.DataFrame()
    frame = pd.read_parquet(path).copy()
    frame["v4_source_path"] = str(path)
    return frame


def normalize_label_status(frame: pd.DataFrame) -> pd.Series:
    if "label_status" in frame.columns:
        status = frame.label_status.astype(str).replace({"negative": "assayed_nonhit"})
    else:
        labels = pd.to_numeric(frame.get("label", 0), errors="coerce").fillna(0).astype(int)
        status = pd.Series(np.where(labels.eq(1), "positive", "assayed_nonhit"), index=frame.index)
    status = status.where(status.isin(ALLOWED_LABEL_STATUSES), "ambiguous")
    return status


def build_label_registry(config: V4Config, candidates: pd.DataFrame | None = None) -> pd.DataFrame:
    values = load_v4_candidate_source(config) if candidates is None else candidates.copy()
    if values.empty:
        return pd.DataFrame(
            columns=[
                "pair_id",
                "query_id",
                "dataset_id",
                "cell_context",
                "chromosome",
                "start",
                "end",
                "variant_id",
                "element_id",
                "gene_id",
                "gene_symbol",
                "label_status",
                "label_value",
                "assayed_status",
                "distance_to_tss",
                "is_distal",
                "is_promoter_proximal",
                "is_nearest_gene",
                "candidate_gene_count",
                "source_positive_evidence",
                "source_nonhit_evidence",
                "coordinate_build",
                "split_group",
                "leakage_group",
            ]
        )
    out = pd.DataFrame()
    out["query_id"] = values.get("query_id", values.get("variant_id", "")).astype(str)
    out["dataset_id"] = values.get("dataset", "unknown_dataset").astype(str)
    out["cell_context"] = values.get("context_id", values.get("cell_type", "unknown")).astype(str)
    out["chromosome"] = values.get("chrom", values.get("chromosome", "")).astype(str)
    out["start"] = pd.to_numeric(values.get("chromStart", values.get("start", pd.NA)), errors="coerce")
    out["end"] = pd.to_numeric(values.get("chromEnd", values.get("end", pd.NA)), errors="coerce")
    out["variant_id"] = values.get("variant_id", out.query_id).astype(str)
    out["element_id"] = values.get("element_id", out.variant_id).astype(str)
    out["gene_id"] = values.get("gene_id", "").astype(str)
    out["gene_symbol"] = values.get("gene_symbol", values.get("hgnc_symbol", "")).astype(str)
    out["label_status"] = normalize_label_status(values)
    out["label_value"] = np.where(
        out.label_status.eq("positive"),
        1,
        np.where(out.label_status.eq("assayed_nonhit"), 0, pd.NA),
    )
    out["assayed_status"] = np.where(out.label_status.isin(SUPERVISED_LABEL_STATUSES), "assayed", "not_assayed")
    out["distance_to_tss"] = pd.to_numeric(
        values.get("distance_to_tss", values.get("abs_distance_to_tss", pd.NA)),
        errors="coerce",
    )
    abs_distance = pd.to_numeric(
        values.get("abs_distance_to_tss", values.get("abs_distance", out.distance_to_tss.abs())),
        errors="coerce",
    )
    out["is_distal"] = abs_distance.gt(10_000).fillna(False)
    out["is_promoter_proximal"] = pd.to_numeric(
        values.get("promoter_proximal", values.get("within_2kb_tss", 0.0)),
        errors="coerce",
    ).fillna(0.0).gt(0.0)
    out["is_nearest_gene"] = pd.to_numeric(
        values.get("nearest_tss", values.get("is_nearest_gene", 0.0)),
        errors="coerce",
    ).fillna(0.0).gt(0.0)
    out["candidate_gene_count"] = (
        values.get("candidate_count", out.groupby("query_id").gene_id.transform("nunique"))
    )
    out["candidate_gene_count"] = pd.to_numeric(out.candidate_gene_count, errors="coerce").fillna(0).astype(int)
    out["source_positive_evidence"] = np.where(out.label_status.eq("positive"), "explicit_positive", "")
    out["source_nonhit_evidence"] = np.where(out.label_status.eq("assayed_nonhit"), "explicit_assayed_nonhit", "")
    out["coordinate_build"] = "GRCh38_or_source_reported"
    split = values.get("split", "unknown_split").astype(str)
    out["split_group"] = np.where(split.str.contains("heldout", case=False, na=False), "heldout", "train_oof")
    out["leakage_group"] = out.chromosome.astype(str).where(out.chromosome.astype(str).ne(""), out.query_id)
    out["pair_id"] = out.query_id.astype(str) + "|" + out.gene_id.astype(str)
    return out[
        [
            "pair_id",
            "query_id",
            "dataset_id",
            "cell_context",
            "chromosome",
            "start",
            "end",
            "variant_id",
            "element_id",
            "gene_id",
            "gene_symbol",
            "label_status",
            "label_value",
            "assayed_status",
            "distance_to_tss",
            "is_distal",
            "is_promoter_proximal",
            "is_nearest_gene",
            "candidate_gene_count",
            "source_positive_evidence",
            "source_nonhit_evidence",
            "coordinate_build",
            "split_group",
            "leakage_group",
        ]
    ]


def validate_label_registry(registry: pd.DataFrame, *, allow_missing_as_negative: bool = False) -> None:
    if missing := {"label_status", "label_value", "assayed_status"}.difference(registry.columns):
        raise ValueError(f"label registry missing columns: {sorted(missing)}")
    invalid = set(registry.label_status.astype(str)).difference(ALLOWED_LABEL_STATUSES)
    if invalid:
        raise ValueError(f"invalid label_status values: {sorted(invalid)}")
    bad_negative = registry.label_value.eq(0) & ~registry.label_status.eq("assayed_nonhit")
    if bool(bad_negative.any()) and not allow_missing_as_negative:
        raise ValueError("non-assayed rows were encoded as negatives")
    bad_positive = registry.label_value.eq(1) & ~registry.label_status.eq("positive")
    if bool(bad_positive.any()):
        raise ValueError("non-positive rows were encoded as positives")

