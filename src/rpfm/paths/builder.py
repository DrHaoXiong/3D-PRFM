from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from rpfm.contracts import SCHEMA_VERSION, TABLE_CONTRACTS, write_parquet
from rpfm.errors import SchemaError


RAW_COLUMNS = (
    "source_record_id", "variant_id_grch38", "element_id", "element_type", "gene_id",
    "hgnc_symbol", "context_id", "evidence_source", "contact_raw",
    "enhancer_activity_raw", "promoter_activity_raw", "distance_genomic_signed_bp",
    "abc_score_baseline",
    "distance_strand_signed_bp", "distance_abs_bp", "promoter_degree_raw",
    "coverage_binary", "coverage_score", "assay_quality", "mapping_confidence",
    "source_build", "source_version", "source_checksum",
)


@dataclass(frozen=True)
class PathBuildResult:
    raw_evidence: tuple[dict[str, object], ...]
    features: tuple[dict[str, object], ...]
    coverage: tuple[dict[str, object], ...]
    diagnostics: dict[str, object]


def versionless_ensembl(value: object) -> str:
    result = str(value).split(".", 1)[0]
    if not result.startswith("ENSG") or not result[4:].isdigit():
        raise SchemaError(f"gene_id is not a canonical Ensembl gene ID: {value}")
    return result


def _variant_parts(variant_id: str) -> tuple[str, int, str, str]:
    parts = str(variant_id).split(":")
    if len(parts) != 4:
        raise SchemaError(f"variant_id_grch38 must be chrom:pos:ref:alt: {variant_id}")
    chrom, pos, ref, alt = parts
    return chrom.removeprefix("chr"), int(pos), ref.upper(), alt.upper()


def _stable_record_id(row: pd.Series) -> str:
    payload = "\t".join(str(row.get(column, "")) for column in RAW_COLUMNS if column != "source_record_id")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalize_evidence(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame.copy()
    aliases = {"variant_id": "variant_id_grch38", "cell_context": "context_id"}
    values = values.rename(columns={key: value for key, value in aliases.items() if key in values})
    defaults: dict[str, object] = {
        "hgnc_symbol": None,
        "element_type": "unknown",
        "context_id": "UNSPECIFIED",
        "contact_raw": None,
        "enhancer_activity_raw": None,
        "promoter_activity_raw": None,
        "abc_score_baseline": None,
        "distance_genomic_signed_bp": None,
        "distance_strand_signed_bp": None,
        "distance_abs_bp": None,
        "promoter_degree_raw": 0.0,
        "coverage_binary": True,
        "coverage_score": 1.0,
        "assay_quality": 1.0,
        "mapping_confidence": 1.0,
        "source_build": "GRCh38",
        "source_version": "unknown",
        "source_checksum": "unknown",
    }
    for column, default in defaults.items():
        if column not in values:
            values[column] = default
    required = {"variant_id_grch38", "element_id", "gene_id", "evidence_source"}
    missing = required.difference(values.columns)
    if missing:
        raise SchemaError(f"path evidence missing columns: {', '.join(sorted(missing))}")
    values["gene_id"] = values.gene_id.map(versionless_ensembl)
    values["variant_id_grch38"] = values.variant_id_grch38.astype(str)
    for variant_id in values.variant_id_grch38.unique():
        _variant_parts(variant_id)
    if (values.source_build.astype(str) != "GRCh38").any():
        raise SchemaError("build-paths accepts only evidence normalized to GRCh38")
    bounded = ["coverage_score", "assay_quality", "mapping_confidence"]
    for column in bounded:
        numeric = pd.to_numeric(values[column], errors="coerce")
        if numeric.isna().any() or ((numeric < 0.0) | (numeric > 1.0)).any():
            raise SchemaError(f"{column} must be finite and within [0,1]")
        values[column] = numeric.astype(float)
    values["coverage_binary"] = values.coverage_binary.astype(bool)
    if "source_record_id" not in values:
        values["source_record_id"] = values.apply(_stable_record_id, axis=1)
    duplicate_ids = values.source_record_id.duplicated(keep=False)
    if duplicate_ids.any():
        for _, group in values.loc[duplicate_ids].groupby("source_record_id", sort=False):
            comparison = group.drop(columns=["source_record_id"]).astype(str).drop_duplicates()
            if len(comparison) > 1:
                raise SchemaError(f"conflicting source_record_id: {group.source_record_id.iloc[0]}")
        values = values.drop_duplicates()
    return values.loc[:, RAW_COLUMNS]


def distance_evidence(
    variants: pd.DataFrame,
    promoters: pd.DataFrame,
    *,
    window_bp: int = 1_000_000,
    context_id: str = "DISTANCE_ONLY",
) -> pd.DataFrame:
    required_promoters = {"chrom", "tss", "strand", "gene_id", "promoter_id"}
    missing = required_promoters.difference(promoters.columns)
    if missing:
        raise SchemaError(f"promoter table missing columns: {', '.join(sorted(missing))}")
    rows: list[dict[str, object]] = []
    by_chrom = {str(chrom).removeprefix("chr"): group for chrom, group in promoters.groupby("chrom")}
    for variant_id in variants.variant_id_grch38.astype(str):
        chrom, pos, _, _ = _variant_parts(variant_id)
        genes = by_chrom.get(chrom)
        if genes is None:
            continue
        selected = genes.loc[(genes.tss.astype(int) - pos).abs() <= window_bp]
        for promoter in selected.itertuples(index=False):
            genomic = pos - int(promoter.tss)
            strand = str(promoter.strand)
            strand_signed = genomic if strand == "+" else -genomic
            rows.append(
                {
                    "variant_id_grch38": variant_id,
                    "element_id": str(promoter.promoter_id),
                    "element_type": "promoter",
                    "gene_id": versionless_ensembl(promoter.gene_id),
                    "hgnc_symbol": getattr(promoter, "hgnc_symbol", None),
                    "context_id": context_id,
                    "evidence_source": "distance",
                    "distance_genomic_signed_bp": genomic,
                    "distance_strand_signed_bp": strand_signed,
                    "distance_abs_bp": abs(genomic),
                    "coverage_binary": True,
                    "coverage_score": 1.0,
                    "assay_quality": 1.0,
                    "mapping_confidence": 1.0,
                    "source_build": "GRCh38",
                    "source_version": str(getattr(promoter, "source_version", "pinned")),
                    "source_checksum": str(getattr(promoter, "source_checksum", "unknown")),
                }
            )
    return pd.DataFrame(rows)


def _max_or_none(series: pd.Series) -> float | None:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    return float(numeric.max()) if not numeric.empty else None


def _aggregate_path_features(raw: pd.DataFrame) -> pd.DataFrame:
    key = ["variant_id_grch38", "element_id", "gene_id", "context_id"]
    duplicate_key = raw.duplicated(key, keep=False)
    unique = raw.loc[~duplicate_key].copy()
    features = pd.DataFrame(
        {
            "schema_version": SCHEMA_VERSION,
            "variant_id_grch38": unique.variant_id_grch38.astype(str),
            "element_id": unique.element_id.astype(str),
            "element_type": unique.element_type.astype(str),
            "gene_id": unique.gene_id.astype(str),
            "hgnc_symbol": unique.hgnc_symbol,
            "context_id": unique.context_id.astype(str),
            "evidence_sources": [[str(value)] for value in unique.evidence_source],
            "contact_raw": pd.to_numeric(unique.contact_raw, errors="coerce"),
            "enhancer_activity_raw": pd.to_numeric(
                unique.enhancer_activity_raw, errors="coerce"
            ),
            "promoter_activity_raw": pd.to_numeric(
                unique.promoter_activity_raw, errors="coerce"
            ),
            "abc_score_baseline": pd.to_numeric(
                unique.abc_score_baseline, errors="coerce"
            ),
            "distance_genomic_signed_bp": pd.to_numeric(
                unique.distance_genomic_signed_bp, errors="coerce"
            ),
            "distance_strand_signed_bp": pd.to_numeric(
                unique.distance_strand_signed_bp, errors="coerce"
            ),
            "distance_abs_bp": pd.to_numeric(unique.distance_abs_bp, errors="coerce"),
            "promoter_degree_raw": pd.to_numeric(
                unique.promoter_degree_raw, errors="coerce"
            ).fillna(0.0),
            "coverage_binary": unique.coverage_binary.astype(bool),
            "coverage_score": unique.coverage_score.astype(float),
            "assay_quality": unique.assay_quality.astype(float),
            "mapping_confidence": unique.mapping_confidence.astype(float),
        }
    )

    repeated_rows: list[dict[str, object]] = []
    for values, group in raw.loc[duplicate_key].groupby(key, sort=True, dropna=False):
        variant_id, element_id, gene_id, context_id_value = values
        element_types = sorted(set(group.element_type.astype(str)))
        if len(element_types) != 1:
            raise SchemaError(f"conflicting element_type for {values}")
        symbols = sorted(set(group.hgnc_symbol.dropna().astype(str)))
        if len(symbols) > 1:
            raise SchemaError(f"conflicting HGNC symbols for {values}")
        repeated_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "variant_id_grch38": str(variant_id),
                "element_id": str(element_id),
                "element_type": element_types[0],
                "gene_id": str(gene_id),
                "hgnc_symbol": symbols[0] if symbols else None,
                "context_id": str(context_id_value),
                "evidence_sources": sorted(set(group.evidence_source.astype(str))),
                "contact_raw": _max_or_none(group.contact_raw),
                "enhancer_activity_raw": _max_or_none(group.enhancer_activity_raw),
                "promoter_activity_raw": _max_or_none(group.promoter_activity_raw),
                "abc_score_baseline": _max_or_none(group.abc_score_baseline),
                "distance_genomic_signed_bp": _max_or_none(
                    group.distance_genomic_signed_bp
                ),
                "distance_strand_signed_bp": _max_or_none(group.distance_strand_signed_bp),
                "distance_abs_bp": _max_or_none(group.distance_abs_bp),
                "promoter_degree_raw": _max_or_none(group.promoter_degree_raw) or 0.0,
                "coverage_binary": bool(group.coverage_binary.any()),
                "coverage_score": float(group.coverage_score.max()),
                "assay_quality": float(group.assay_quality.max()),
                "mapping_confidence": float(group.mapping_confidence.max()),
            }
        )
    if repeated_rows:
        features = pd.concat([features, pd.DataFrame(repeated_rows)], ignore_index=True)
    if features.empty:
        return features
    for raw_column, transformed_column in (
        ("contact_raw", "contact_log1p"),
        ("enhancer_activity_raw", "enhancer_activity_log1p"),
        ("promoter_activity_raw", "promoter_activity_log1p"),
    ):
        values = pd.to_numeric(features.pop(raw_column), errors="coerce")
        features[transformed_column] = values.map(
            lambda value: (
                math.log1p(max(float(value), 0.0)) if pd.notna(value) else np.nan
            )
        )
    for column in (
        "distance_genomic_signed_bp",
        "distance_strand_signed_bp",
        "distance_abs_bp",
    ):
        features[column] = pd.to_numeric(features[column], errors="coerce").astype(float)
    features["distance_log1p_abs"] = features.distance_abs_bp.map(
        lambda value: math.log1p(float(value)) if pd.notna(value) else np.nan
    )
    features["promoter_degree_percentile"] = 0.0
    features["projection_weight"] = 0.0
    return features.loc[:, TABLE_CONTRACTS["path_features"]]


def build_paths(
    variants: pd.DataFrame,
    evidence_tables: Sequence[pd.DataFrame],
    *,
    promoters: pd.DataFrame | None = None,
    window_bp: int = 1_000_000,
    expected_sources: Sequence[str] = ("contact", "pchic", "abc", "distance"),
) -> PathBuildResult:
    if "variant_id_grch38" not in variants:
        raise SchemaError("variant manifest requires variant_id_grch38")
    variant_ids = tuple(dict.fromkeys(variants.variant_id_grch38.astype(str)))
    if len(variant_ids) != len(variants):
        raise SchemaError("variant manifest contains duplicate variant IDs")
    normalized: list[pd.DataFrame] = []
    for table in evidence_tables:
        if not table.empty:
            normalized.append(_normalize_evidence(table))
    if promoters is not None:
        generated = distance_evidence(variants, promoters, window_bp=window_bp)
        if not generated.empty:
            normalized.append(_normalize_evidence(generated))
    raw = pd.concat(normalized, ignore_index=True) if normalized else pd.DataFrame(columns=RAW_COLUMNS)
    unknown = set(raw.variant_id_grch38).difference(variant_ids)
    if unknown:
        raise SchemaError(f"path evidence contains {len(unknown)} variants absent from manifest")
    raw = raw.drop_duplicates().sort_values(
        ["variant_id_grch38", "element_id", "gene_id", "context_id", "evidence_source", "source_record_id"]
    )
    raw_records = [
        {"schema_version": SCHEMA_VERSION, **row}
        for row in raw.to_dict(orient="records")
    ]

    key = ["variant_id_grch38", "element_id", "gene_id", "context_id"]
    features = _aggregate_path_features(raw)
    if not features.empty:
        features["promoter_degree_percentile"] = features.groupby("context_id")[
            "promoter_degree_raw"
        ].rank(method="average", pct=True)
        element_projection = features[
            ["variant_id_grch38", "element_id", "context_id", "coverage_score", "assay_quality", "mapping_confidence"]
        ].drop_duplicates(["variant_id_grch38", "element_id", "context_id"])
        element_projection["q"] = (
            element_projection.coverage_score
            * element_projection.assay_quality
            * element_projection.mapping_confidence
        )
        totals = element_projection.groupby(["variant_id_grch38", "context_id"]).q.transform("sum")
        counts = element_projection.groupby(["variant_id_grch38", "context_id"]).q.transform("size")
        element_projection["projection_weight"] = np.where(
            totals > 0.0, element_projection.q / totals, 1.0 / counts
        )
        features = features.drop(columns=["projection_weight"]).merge(
            element_projection[
                ["variant_id_grch38", "element_id", "context_id", "projection_weight"]
            ],
            on=["variant_id_grch38", "element_id", "context_id"],
            how="left",
            validate="many_to_one",
        )
        if features.duplicated(key).any():
            raise SchemaError("aggregated path feature key is not unique")
        features = features.sort_values(key).reset_index(drop=True)
    feature_records = features.to_dict(orient="records") if not features.empty else []

    coverage_rows: list[dict[str, object]] = []
    expected = set(expected_sources)
    for variant_id in variant_ids:
        subset = features.loc[features.variant_id_grch38 == variant_id] if not features.empty else features
        covered = set(source for values in subset.get("evidence_sources", []) for source in values)
        missing = sorted(expected - covered)
        genes = set(subset.gene_id) if not subset.empty else set()
        reasons: list[str] = []
        if not genes:
            reasons.append("NO_CANDIDATE_GENE")
        if missing:
            reasons.append("MISSING_COVERAGE")
        coverage_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "variant_id_grch38": variant_id,
                "candidate_gene_count": len(genes),
                "path_count": len(subset),
                "context_count": subset.context_id.nunique() if not subset.empty else 0,
                "covered_sources": sorted(covered),
                "missing_sources": missing,
                "reason_codes": reasons,
                "drop_count": 0,
                "qc_status": "PASS" if genes else "NO_CANDIDATE",
            }
        )
    return PathBuildResult(
        tuple(raw_records),
        tuple(feature_records),
        tuple(coverage_rows),
        {
            "schema_version": SCHEMA_VERSION,
            "variant_count": len(variant_ids),
            "raw_evidence_count": len(raw_records),
            "path_count": len(feature_records),
            "exact_duplicates_removed": sum(len(frame) for frame in normalized) - len(raw),
            "conflicting_duplicates": 0,
        },
    )


def write_path_build(result: PathBuildResult, output_dir: str | Path) -> None:
    root = Path(output_dir)
    write_parquet("path_evidence_raw", result.raw_evidence, root / "path_evidence_raw.parquet")
    write_parquet("path_features", result.features, root / "path_features.parquet")
    write_parquet("path_coverage", result.coverage, root / "path_coverage.parquet")
