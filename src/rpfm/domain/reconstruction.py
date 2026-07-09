from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rpfm.errors import SchemaError
from rpfm.learning.crispr import gencode_gene_map


MODEL_FEATURES = (
    "contact_log1p",
    "enhancer_activity_log1p",
    "promoter_activity_quantile",
    "distance_log1p",
    "contact_coverage",
)


@dataclass(frozen=True)
class ReconstructionResult:
    candidates: pd.DataFrame
    queries: pd.DataFrame
    labels: pd.DataFrame
    identifiability: pd.DataFrame
    diagnostics: dict[str, object]


def _read_nasser(path: str | Path, symbol_map: dict[str, str]) -> pd.DataFrame:
    usecols = [
        "chr",
        "start",
        "end",
        "name",
        "activity_base",
        "TargetGene",
        "TargetGenePromoterActivityQuantile",
        "distance",
        "hic_contact",
        "ABC.Score",
    ]
    frame = pd.read_csv(path, sep="\t", usecols=usecols)
    frame["gene_id"] = frame["TargetGene"].astype(str).map(symbol_map)
    frame["distance"] = pd.to_numeric(frame["distance"], errors="coerce")
    frame = frame[frame["distance"].abs().le(1_000_000) & frame.gene_id.notna()].copy()
    for column in (
        "activity_base",
        "TargetGenePromoterActivityQuantile",
        "hic_contact",
        "ABC.Score",
    ):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def reconstruct_fulco_queries(
    assayed_pairs: pd.DataFrame,
    *,
    nasser_k562_path: str | Path,
    gencode_gtf_path: str | Path,
    min_assay_completeness: float = 0.80,
) -> ReconstructionResult:
    assayed_pairs = assayed_pairs.copy()
    assayed_pairs["label_state"] = assayed_pairs.label_state.replace(
        {"activating_hit": "assayed_hit"}
    )
    required = {
        "query_id",
        "chrom",
        "batch",
        "element_id",
        "gene_id",
        "gene_symbol",
        "label",
        "label_state",
        "nasser_element_id",
    }.union(MODEL_FEATURES)
    missing = required.difference(assayed_pairs.columns)
    if missing:
        raise SchemaError(f"Fulco pairs missing reconstruction columns: {sorted(missing)}")
    if not set(assayed_pairs.label_state.astype(str)).issubset(
        {"assayed_hit", "assayed_nonhit"}
    ):
        raise SchemaError("Fulco training pairs must contain only conclusive assayed labels")

    symbol_map, symbol_conflicts = gencode_gene_map(gencode_gtf_path)
    nasser = _read_nasser(nasser_k562_path, symbol_map)
    query_map = (
        assayed_pairs[
            ["query_id", "chrom", "batch", "element_id", "nasser_element_id"]
        ]
        .drop_duplicates()
        .copy()
    )
    if query_map.query_id.duplicated().any():
        raise SchemaError("a Fulco query maps to multiple element records")
    candidate_source = query_map.merge(
        nasser,
        left_on="nasser_element_id",
        right_on="name",
        how="left",
    )
    candidate_source = candidate_source[candidate_source.gene_id.notna()].copy()
    candidate_source["contact_log1p"] = np.log1p(
        candidate_source.hic_contact.fillna(0.0).clip(lower=0.0)
    )
    candidate_source["enhancer_activity_log1p"] = np.log1p(
        candidate_source.activity_base.fillna(0.0).clip(lower=0.0)
    )
    candidate_source["promoter_activity_quantile"] = candidate_source[
        "TargetGenePromoterActivityQuantile"
    ].fillna(0.0)
    candidate_source["distance_log1p"] = np.log1p(candidate_source.distance.abs())
    candidate_source["contact_coverage"] = candidate_source.hic_contact.notna().astype(float)
    candidate_source["abc_score"] = candidate_source["ABC.Score"].fillna(0.0).clip(lower=0.0)
    candidate_source["contact_supported"] = candidate_source.hic_contact.fillna(0.0).gt(0.0)
    candidate_source["abc_supported"] = candidate_source.abc_score.gt(0.0)
    candidate_source["pchic_supported"] = False
    candidate_source["distance_only"] = ~(
        candidate_source.contact_supported | candidate_source.abc_supported
    )
    candidate_source["context_id"] = "K562"
    candidate_source["assay_quality"] = 1.0
    candidate_source["source_count"] = (
        candidate_source.contact_supported.astype(int)
        + candidate_source.abc_supported.astype(int)
        + 1
    )

    aggregated = (
        candidate_source.groupby(
            ["query_id", "chrom", "batch", "element_id", "nasser_element_id", "gene_id"],
            as_index=False,
            dropna=False,
        )
        .agg(
            contact_log1p=("contact_log1p", "max"),
            enhancer_activity_log1p=("enhancer_activity_log1p", "max"),
            promoter_activity_quantile=("promoter_activity_quantile", "max"),
            distance_log1p=("distance_log1p", "min"),
            contact_coverage=("contact_coverage", "max"),
            abc_score=("abc_score", "max"),
            contact_supported=("contact_supported", "max"),
            abc_supported=("abc_supported", "max"),
            pchic_supported=("pchic_supported", "max"),
            distance_only=("distance_only", "min"),
            context_count=("context_id", "nunique"),
            source_count=("source_count", "max"),
            path_count=("gene_id", "size"),
            assay_quality=("assay_quality", "mean"),
        )
    )

    labels = assayed_pairs[
        ["query_id", "gene_id", "gene_symbol", "label", "label_state"]
    ].drop_duplicates(["query_id", "gene_id"])
    candidates = aggregated.merge(
        labels,
        on=["query_id", "gene_id"],
        how="left",
        validate="one_to_one",
    )
    candidates["label_state"] = candidates.label_state.fillna("masked_unassayed")
    candidates["label"] = pd.to_numeric(candidates.label, errors="coerce")
    candidates["gene_symbol"] = candidates.gene_symbol.fillna("")
    candidates["feature_complete"] = np.isfinite(
        candidates.loc[:, MODEL_FEATURES].to_numpy(float)
    ).all(axis=1)
    if not candidates.feature_complete.all():
        raise SchemaError("reconstructed candidates contain incomplete model features")

    observed_assayed = set(
        zip(assayed_pairs.query_id.astype(str), assayed_pairs.gene_id.astype(str), strict=True)
    )
    reconstructed_assayed = set(
        zip(
            candidates.loc[candidates.label_state.ne("masked_unassayed"), "query_id"].astype(str),
            candidates.loc[candidates.label_state.ne("masked_unassayed"), "gene_id"].astype(str),
            strict=True,
        )
    )
    missing_assayed = observed_assayed.difference(reconstructed_assayed)
    if missing_assayed:
        # Preserve every assayed pair. These rows use the audited Phase-4 feature projection.
        fallback = assayed_pairs[
            [
                "query_id",
                "chrom",
                "batch",
                "element_id",
                "nasser_element_id",
                "gene_id",
                "gene_symbol",
                "label",
                "label_state",
                *MODEL_FEATURES,
                "abc_score",
                "assay_quality",
            ]
        ].copy()
        fallback = fallback[
            [
                (str(row.query_id), str(row.gene_id)) in missing_assayed
                for row in fallback.itertuples(index=False)
            ]
        ]
        fallback["contact_supported"] = fallback.contact_coverage.gt(0.0)
        fallback["abc_supported"] = fallback.abc_score.gt(0.0)
        fallback["pchic_supported"] = False
        fallback["distance_only"] = ~(
            fallback.contact_supported | fallback.abc_supported
        )
        fallback["context_count"] = 1
        fallback["source_count"] = (
            fallback.contact_supported.astype(int) + fallback.abc_supported.astype(int) + 1
        )
        fallback["path_count"] = 1
        fallback["feature_complete"] = True
        candidates = pd.concat([candidates, fallback[candidates.columns]], ignore_index=True)

    if candidates.duplicated(["query_id", "gene_id"]).any():
        raise SchemaError("reconstructed candidate table is not query-gene unique")
    query_rows: list[dict[str, object]] = []
    for query_id, group in candidates.groupby("query_id", sort=True):
        assayed = group.label_state.ne("masked_unassayed")
        hits = group.label_state.eq("assayed_hit")
        nonhits = group.label_state.eq("assayed_nonhit")
        completeness = float(assayed.mean())
        query_rows.append(
            {
                "query_id": str(query_id),
                "chrom": str(group.chrom.iloc[0]),
                "candidate_count": int(len(group)),
                "assayed_candidate_count": int(assayed.sum()),
                "assay_completeness": completeness,
                "positive_count": int(hits.sum()),
                "assayed_nonhit_count": int(nonhits.sum()),
                "masked_count": int((~assayed).sum()),
                "distance_only_fraction": float(group.distance_only.mean()),
                "contact_supported_fraction": float(group.contact_supported.mean()),
                "abc_supported_fraction": float(group.abc_supported.mean()),
                "pchic_supported_fraction": float(group.pchic_supported.mean()),
                "missingness_fraction": float(1.0 - group.feature_complete.mean()),
                "assay_quality_mean": float(group.assay_quality.mean()),
                "assay_quality_max": float(group.assay_quality.max()),
                "assay_quality_missing_fraction": float(group.assay_quality.isna().mean()),
                "context_count": int(group.context_count.max()),
                "source_count": int(group.source_count.max()),
                "path_count": int(group.path_count.sum()),
                "eligible_by_completeness": completeness >= min_assay_completeness,
            }
        )
    queries = pd.DataFrame(query_rows)
    identifiability = queries[
        [
            "query_id",
            "chrom",
            "assay_completeness",
            "candidate_count",
            "assayed_candidate_count",
            "positive_count",
            "assayed_nonhit_count",
            "masked_count",
            "eligible_by_completeness",
        ]
    ].copy()
    diagnostics = {
        "schema_version": "2.0.0",
        "query_count": int(queries.shape[0]),
        "candidate_count": int(candidates.shape[0]),
        "assayed_pair_count": int(candidates.label_state.ne("masked_unassayed").sum()),
        "masked_pair_count": int(candidates.label_state.eq("masked_unassayed").sum()),
        "eligible_query_count": int(queries.eligible_by_completeness.sum()),
        "median_assay_completeness": float(queries.assay_completeness.median()),
        "gene_symbol_conflict_count": len(symbol_conflicts),
        "pchic_projection_status": "candidate_union_covered_by_distance_window_flags_unavailable",
        "unassayed_negative_count": 0,
    }
    return ReconstructionResult(candidates, queries, labels, identifiability, diagnostics)


def write_reconstruction(result: ReconstructionResult, output_dir: str | Path) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    result.candidates.to_parquet(root / "fulco_query_candidates.parquet", index=False)
    result.queries.to_parquet(root / "fulco_reconstructed_queries.parquet", index=False)
    result.labels.to_parquet(root / "fulco_query_labels.parquet", index=False)
    result.identifiability.to_parquet(root / "fulco_query_identifiability.parquet", index=False)
    (root / "reconstruction_diagnostics.json").write_text(
        json.dumps(result.diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
