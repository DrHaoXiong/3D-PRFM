from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import ks_2samp, wasserstein_distance

from rpfm.pilot.phase5 import FrozenModelScorer

from .selective import apply_domain_gate, build_query_features


AUDIT_FEATURES = (
    "max_score",
    "top1_top2_gap",
    "top_probability",
    "entropy",
    "effective_candidate_count",
    "candidate_count",
    "regulatory_element_coverage",
    "contact_coverage",
    "pchic_coverage",
    "abc_coverage",
    "distance_only_fraction",
    "missingness_fraction",
    "no_candidate_flag",
    "path_count_per_variant",
    "path_count_per_gene",
    "context_count",
    "source_count",
    "promoter_degree_raw",
    "promoter_degree_percentile",
    "distance_only_count",
    "contact_supported_count",
    "abc_supported_count",
    "pchic_supported_count",
    "assay_quality_mean",
    "assay_quality_max",
    "assay_quality_missing_fraction",
    "context_assay_depth",
    "source_specific_quality",
)


@dataclass(frozen=True)
class DomainAuditResult:
    inference_queries: pd.DataFrame
    feature_summary: pd.DataFrame
    shift_metrics: pd.DataFrame
    out_of_range_flags: pd.DataFrame
    signal_status: pd.DataFrame
    summary: dict[str, object]


def _sources(value: object) -> set[str]:
    if isinstance(value, (list, tuple, np.ndarray)):
        return {str(item).upper() for item in value}
    return {str(value).upper()}


def extract_inference_query_features(
    path_files: Iterable[tuple[str, Path]],
    variants_by_locus: dict[str, set[str]],
    frozen_model_path: str | Path,
) -> pd.DataFrame:
    scorer = FrozenModelScorer(Path(frozen_model_path))
    results: list[pd.DataFrame] = []
    columns = [
        "variant_id_grch38",
        "gene_id",
        "context_id",
        "evidence_sources",
        "contact_log1p",
        "enhancer_activity_log1p",
        "promoter_activity_log1p",
        "distance_log1p_abs",
        "promoter_degree_raw",
        "promoter_degree_percentile",
        "coverage_score",
        "assay_quality",
        "projection_weight",
    ]
    for locus_id, path_file in path_files:
        variants = variants_by_locus.get(locus_id, set())
        paths = pd.read_parquet(path_file, columns=columns)
        paths = paths[paths.variant_id_grch38.astype(str).isin(variants)].copy()
        if paths.empty:
            continue
        paths["path_logit"] = scorer.path_logits(paths)
        weights = pd.to_numeric(paths.projection_weight, errors="coerce").fillna(0.0)
        paths = paths[weights.gt(0.0)].copy()
        paths["log_weighted_score"] = np.log(weights[weights.gt(0.0)]) + paths.path_logit
        source_sets = paths.evidence_sources.map(_sources)
        paths["contact_supported"] = source_sets.map(
            lambda values: any("CONTACT" in value for value in values)
        )
        paths["pchic_supported"] = source_sets.map(
            lambda values: any("PCHIC" in value or "PCHI-C" in value for value in values)
        )
        paths["abc_supported"] = source_sets.map(
            lambda values: any("ABC" in value for value in values)
        )
        paths["distance_only"] = ~(
            paths.contact_supported | paths.pchic_supported | paths.abc_supported
        )
        paths["source_count_row"] = source_sets.map(len)
        paths["feature_complete"] = np.isfinite(
            scorer.path_feature_frame(paths).to_numpy(float)
        ).all(axis=1)
        pair = (
            paths.groupby(["variant_id_grch38", "gene_id"], as_index=False, sort=False)
            .agg(
                gene_score=("log_weighted_score", lambda x: float(logsumexp(x))),
                contact_supported=("contact_supported", "max"),
                pchic_supported=("pchic_supported", "max"),
                abc_supported=("abc_supported", "max"),
                distance_only=("distance_only", "min"),
                feature_complete=("feature_complete", "max"),
                path_count=("gene_id", "size"),
                context_count=("context_id", "nunique"),
                source_count=("source_count_row", "max"),
                assay_quality=("assay_quality", "mean"),
                promoter_degree_raw=("promoter_degree_raw", "max"),
                promoter_degree_percentile=("promoter_degree_percentile", "max"),
            )
            .rename(columns={"variant_id_grch38": "query_id"})
        )
        pair["chrom"] = pair.query_id.str.split(":").str[0]
        pair["split"] = "inference"
        pair["outer_fold"] = pd.NA
        pair["label_state"] = "masked_unassayed"
        query = build_query_features(pair)
        promoter = pair.groupby("query_id").agg(
            promoter_degree_raw=("promoter_degree_raw", "max"),
            promoter_degree_percentile=("promoter_degree_percentile", "max"),
        )
        query = query.drop(
            columns=["promoter_degree_raw", "promoter_degree_percentile"]
        ).merge(promoter, left_on="query_id", right_index=True, how="left")
        query["locus_id"] = locus_id
        query["accession"] = locus_id.split(":", maxsplit=1)[0]
        results.append(query)
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def _finite(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(float)
    return values[np.isfinite(values)]


def _psi(reference: np.ndarray, observed: np.ndarray) -> float | None:
    if len(reference) < 200 or len(observed) < 200:
        return None
    edges = np.unique(np.quantile(reference, np.linspace(0.0, 1.0, 11)))
    if len(edges) < 6:
        return None
    edges[0], edges[-1] = -np.inf, np.inf
    left = np.histogram(reference, bins=edges)[0].astype(float)
    right = np.histogram(observed, bins=edges)[0].astype(float)
    left = np.clip(left / left.sum(), 1e-6, 1.0)
    right = np.clip(right / right.sum(), 1e-6, 1.0)
    return float(np.sum((right - left) * np.log(right / left)))


def audit_domains(
    development: pd.DataFrame,
    calibration: pd.DataFrame,
    inference: pd.DataFrame,
    domain_artifact: dict[str, object],
    domain_reference: pd.DataFrame,
    signal_alpha: pd.DataFrame,
) -> DomainAuditResult:
    inference = apply_domain_gate(inference, domain_artifact, domain_reference)
    cohorts = {
        "FULCO_DEVELOPMENT_OOF": development,
        "FULCO_CALIBRATION": calibration,
        **{
            str(accession): group
            for accession, group in inference.groupby("accession", sort=True)
        },
    }
    summary_rows: list[dict[str, object]] = []
    shift_rows: list[dict[str, object]] = []
    flags: list[pd.DataFrame] = []
    for feature in AUDIT_FEATURES:
        reference = _finite(development[feature])
        q01 = float(np.quantile(reference, 0.01)) if len(reference) else math.nan
        q99 = float(np.quantile(reference, 0.99)) if len(reference) else math.nan
        ref_iqr = (
            float(np.quantile(reference, 0.75) - np.quantile(reference, 0.25))
            if len(reference)
            else math.nan
        )
        for cohort, frame in cohorts.items():
            values = pd.to_numeric(frame[feature], errors="coerce").to_numpy(float)
            finite = values[np.isfinite(values)]
            summary_rows.append(
                {
                    "feature": feature,
                    "cohort": cohort,
                    "n": len(frame),
                    "finite_n": len(finite),
                    "median": float(np.median(finite)) if len(finite) else math.nan,
                    "q25": float(np.quantile(finite, 0.25)) if len(finite) else math.nan,
                    "q75": float(np.quantile(finite, 0.75)) if len(finite) else math.nan,
                    "missing_fraction": float(pd.isna(values).mean()),
                    "nonfinite_count": int((~np.isfinite(values) & ~pd.isna(values)).sum()),
                }
            )
            if cohort == "FULCO_DEVELOPMENT_OOF" or not len(reference) or not len(finite):
                continue
            out_of_range = float(((finite < q01) | (finite > q99)).mean())
            wasserstein = float(wasserstein_distance(reference, finite))
            shift_rows.append(
                {
                    "feature": feature,
                    "cohort": cohort,
                    "out_of_training_range_fraction": out_of_range,
                    "ks_statistic": float(ks_2samp(reference, finite).statistic),
                    "wasserstein_distance": wasserstein,
                    "wasserstein_iqr_normalized": wasserstein / ref_iqr
                    if ref_iqr > 0
                    else math.nan,
                    "population_stability_index": _psi(reference, finite),
                    "psi_status": "COMPUTED"
                    if _psi(reference, finite) is not None
                    else "UNSTABLE_OR_INSUFFICIENT",
                }
            )
        values = pd.to_numeric(inference[feature], errors="coerce")
        flag = inference[["query_id", "locus_id", "accession"]].copy()
        flag["feature"] = feature
        flag["value"] = values
        flag["training_q01"] = q01
        flag["training_q99"] = q99
        flag["out_of_training_range"] = values.lt(q01) | values.gt(q99)
        sorted_reference = np.sort(reference)
        flag["inference_quantile_in_fulco_oof"] = values.map(
            lambda value: float(np.searchsorted(sorted_reference, value, side="right") / len(sorted_reference))
            if np.isfinite(value) and len(sorted_reference)
            else math.nan
        )
        flags.append(flag)

    alpha = signal_alpha[
        signal_alpha.variant_qc_status.eq("PASS")
    ][["locus_id", "signal_id", "variant_id_grch38", "alpha_retained_norm"]].copy()
    alpha = alpha.merge(
        inference[["query_id", "domain_status", "a_domain"]],
        left_on="variant_id_grch38",
        right_on="query_id",
        how="left",
        validate="many_to_one",
    )
    signal_rows = []
    for (locus_id, signal_id), group in alpha.groupby(["locus_id", "signal_id"], sort=True):
        assessable = group.domain_status.notna() & group.domain_status.ne("UNASSESSABLE_DOMAIN")
        assessable_mass = float(group.loc[assessable, "alpha_retained_norm"].sum())
        strong_mass = float(
            group.loc[group.domain_status.eq("STRONGLY_OUT_OF_DOMAIN"), "alpha_retained_norm"].sum()
        )
        weak_mass = float(
            group.loc[group.domain_status.eq("WEAKLY_OUT_OF_DOMAIN"), "alpha_retained_norm"].sum()
        )
        weighted_support = float(
            (group.alpha_retained_norm * group.a_domain.fillna(0.0)).sum()
        )
        if assessable_mass < 0.80:
            status = "UNASSESSABLE_DOMAIN"
        elif strong_mass >= 0.50 or weighted_support < 0.20:
            status = "STRONGLY_OUT_OF_DOMAIN"
        elif strong_mass + weak_mass >= 0.20 or weighted_support < 0.80:
            status = "WEAKLY_OUT_OF_DOMAIN"
        else:
            status = "IN_DOMAIN"
        signal_rows.append(
            {
                "locus_id": locus_id,
                "signal_id": signal_id,
                "accession": str(locus_id).split(":", maxsplit=1)[0],
                "assessable_alpha_mass": assessable_mass,
                "strong_ood_alpha_mass": strong_mass,
                "weak_ood_alpha_mass": weak_mass,
                "alpha_weighted_domain_support": weighted_support,
                "domain_status": status,
            }
        )
    signal_status = pd.DataFrame(signal_rows)
    summary = {
        "schema_version": "2.0.0",
        "inference_query_count": len(inference),
        "signal_count": len(signal_status),
        "query_domain_status_counts": {
            str(key): int(value)
            for key, value in inference.domain_status.value_counts().to_dict().items()
        },
        "signal_domain_status_counts": {
            str(key): int(value)
            for key, value in signal_status.domain_status.value_counts().to_dict().items()
        },
        "classification_thresholds": {
            "in_domain_knn_percentile_max": 0.90,
            "in_domain_oor_fraction_max": 0.10,
            "weak_knn_percentile_max": 0.99,
            "weak_oor_fraction_max": 0.25,
            "signal_min_assessable_alpha_mass": 0.80,
        },
    }
    return DomainAuditResult(
        inference,
        pd.DataFrame(summary_rows),
        pd.DataFrame(shift_rows),
        pd.concat(flags, ignore_index=True),
        signal_status,
        summary,
    )


def write_domain_audit(result: DomainAuditResult, output_dir: str | Path) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    result.inference_queries.to_parquet(root / "inference_query_features.parquet", index=False)
    result.feature_summary.to_parquet(root / "domain_feature_summary.parquet", index=False)
    result.shift_metrics.to_parquet(root / "domain_feature_shift_metrics.parquet", index=False)
    result.out_of_range_flags.to_parquet(root / "domain_out_of_range_flags.parquet", index=False)
    result.signal_status.to_parquet(root / "domain_signal_status.parquet", index=False)
    (root / "domain_audit_summary.json").write_text(
        json.dumps(result.summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
