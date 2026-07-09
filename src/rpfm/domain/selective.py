from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from rpfm.errors import LeakageError, SchemaError
from rpfm.inference.distributions import distribution_entropy, temperature_softmax
from rpfm.learning.training import _extract_linear, _pipeline, _select_c

from .reconstruction import MODEL_FEATURES


DISCRIMINATION_FEATURES = (
    "max_score",
    "top1_top2_gap",
    "entropy",
    "effective_candidate_count",
    "source_agreement",
    "score_concentration",
)
DOMAIN_FEATURES = (
    "max_score",
    "top1_top2_gap",
    "top_probability",
    "entropy",
    "effective_candidate_count",
    "candidate_count_log1p",
    "regulatory_element_coverage",
    "contact_coverage",
    "pchic_coverage",
    "abc_coverage",
    "distance_only_fraction",
    "missingness_fraction",
    "assay_quality_mean",
    "context_count_log1p",
    "source_count_log1p",
    "path_count_log1p",
)


@dataclass(frozen=True)
class SelectiveTrainingResult:
    artifact: dict[str, object]
    candidates: pd.DataFrame
    development_queries: pd.DataFrame
    calibration_queries: pd.DataFrame
    domain_reference: pd.DataFrame
    coefficients: pd.DataFrame
    diagnostics: dict[str, object]


def _query_features(group: pd.DataFrame) -> dict[str, object]:
    scores = dict(zip(group.gene_id.astype(str), group.gene_score.astype(float), strict=True))
    probabilities = temperature_softmax(scores, 1.0)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    top_gene = ordered[0][0] if ordered else ""
    second_gene = ordered[1][0] if len(ordered) > 1 else ""
    top_score = ordered[0][1] if ordered else 0.0
    second_score = ordered[1][1] if len(ordered) > 1 else 0.0
    entropy = distribution_entropy(probabilities)
    top_row = group[group.gene_id.astype(str).eq(top_gene)]
    source_agreement = 0.0
    if not top_row.empty:
        source_agreement = float(
            (
                top_row.contact_supported.astype(int)
                + top_row.abc_supported.astype(int)
                + top_row.pchic_supported.astype(int)
            ).max()
            / 3.0
        )
    assayed = group.label_state.ne("masked_unassayed")
    top_state = str(top_row.label_state.iloc[0]) if not top_row.empty else ""
    second_rows = group[group.gene_id.astype(str).eq(second_gene)]
    second_state = str(second_rows.label_state.iloc[0]) if not second_rows.empty else ""
    completeness = float(assayed.mean())
    return {
        "query_id": str(group.query_id.iloc[0]),
        "chrom": str(group.chrom.iloc[0]),
        "split": str(group.split.iloc[0]),
        "outer_fold": group.outer_fold.iloc[0],
        "max_score": float(top_score),
        "top1_top2_gap": float(top_score - second_score),
        "top_probability": float(max(probabilities.values(), default=0.0)),
        "entropy": float(entropy),
        "effective_candidate_count": float(math.exp(entropy)),
        "candidate_count": int(len(group)),
        "candidate_count_log1p": float(math.log1p(len(group))),
        "regulatory_element_coverage": float((~group.distance_only).mean()),
        "contact_coverage": float(group.contact_supported.mean()),
        "pchic_coverage": float(group.pchic_supported.mean()),
        "abc_coverage": float(group.abc_supported.mean()),
        "distance_only_fraction": float(group.distance_only.mean()),
        "missingness_fraction": float(1.0 - group.feature_complete.mean()),
        "no_candidate_flag": int(group.empty),
        "path_count_per_variant": int(group.path_count.sum()),
        "path_count_per_gene": float(group.path_count.mean()),
        "context_count": int(group.context_count.max()),
        "context_count_log1p": float(math.log1p(group.context_count.max())),
        "source_count": int(group.source_count.max()),
        "source_count_log1p": float(math.log1p(group.source_count.max())),
        "path_count": int(group.path_count.sum()),
        "path_count_log1p": float(math.log1p(group.path_count.sum())),
        "promoter_degree_raw": 0.0,
        "promoter_degree_percentile": 0.0,
        "distance_only_count": int(group.distance_only.sum()),
        "contact_supported_count": int(group.contact_supported.sum()),
        "abc_supported_count": int(group.abc_supported.sum()),
        "pchic_supported_count": int(group.pchic_supported.sum()),
        "assay_quality_mean": float(group.assay_quality.mean()),
        "assay_quality_max": float(group.assay_quality.max()),
        "assay_quality_missing_fraction": float(group.assay_quality.isna().mean()),
        "context_assay_depth": float(group.path_count.sum()),
        "source_specific_quality": float(group.assay_quality.mean()),
        "source_agreement": source_agreement,
        "score_concentration": float(top_score - group.gene_score.mean()),
        "assay_completeness": completeness,
        "assayed_candidate_count": int(assayed.sum()),
        "positive_count": int(group.label_state.eq("assayed_hit").sum()),
        "assayed_nonhit_count": int(group.label_state.eq("assayed_nonhit").sum()),
        "masked_count": int(group.label_state.eq("masked_unassayed").sum()),
        "top_gene_id": top_gene,
        "top_label_state": top_state,
        "top2_label_state": second_state,
        "top1_assayed": top_state in {"assayed_hit", "assayed_nonhit"},
        "top2_assayed": second_state in {"assayed_hit", "assayed_nonhit"},
        "label_discrimination": int(top_state == "assayed_hit"),
    }


def build_query_features(candidates: pd.DataFrame) -> pd.DataFrame:
    required = {
        "query_id",
        "chrom",
        "split",
        "outer_fold",
        "gene_id",
        "gene_score",
        "label_state",
        "contact_supported",
        "abc_supported",
        "pchic_supported",
        "distance_only",
        "feature_complete",
        "path_count",
        "context_count",
        "source_count",
        "assay_quality",
    }
    missing = required.difference(candidates.columns)
    if missing:
        raise SchemaError(f"candidate table missing query feature columns: {sorted(missing)}")
    return pd.DataFrame(
        [_query_features(group) for _, group in candidates.groupby("query_id", sort=True)]
    )


def coverage_gate(frame: pd.DataFrame) -> np.ndarray:
    candidate = frame.candidate_count.to_numpy(float) > 0
    missingness = frame.missingness_fraction.to_numpy(float)
    quality = frame.assay_quality_mean.fillna(0.0).to_numpy(float)
    distance_only = frame.distance_only_fraction.to_numpy(float)
    value = candidate * (1.0 - missingness) * quality * (0.25 + 0.75 * (1.0 - distance_only))
    return np.clip(value, 0.0, 1.0)


def _domain_matrix(
    frame: pd.DataFrame,
    medians: np.ndarray,
    scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    raw = frame.loc[:, DOMAIN_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    missing = ~np.isfinite(raw)
    filled = np.where(missing, medians, raw)
    return (filled - medians) / scales, missing.mean(axis=1)


def fit_domain_reference(development: pd.DataFrame) -> tuple[dict[str, object], pd.DataFrame]:
    raw = development.loc[:, DOMAIN_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    medians = np.nanmedian(raw, axis=0)
    q01 = np.nanquantile(raw, 0.01, axis=0)
    q25 = np.nanquantile(raw, 0.25, axis=0)
    q75 = np.nanquantile(raw, 0.75, axis=0)
    q99 = np.nanquantile(raw, 0.99, axis=0)
    scales = q75 - q25
    scales[~np.isfinite(scales) | (scales <= 0.0)] = 1.0
    matrix, _ = _domain_matrix(development, medians, scales)
    n = len(development)
    if n < 5:
        raise SchemaError("at least five development queries are required for domain reference")
    k = 15 if n >= 150 else max(5, int(math.floor(math.sqrt(n))))
    k = min(k, n - 1)
    distances: list[float] = []
    chromosomes = development.chrom.astype(str).to_numpy()
    for index in range(n):
        eligible = np.flatnonzero(chromosomes != chromosomes[index])
        if len(eligible) < k:
            eligible = np.delete(np.arange(n), index)
        delta = matrix[eligible] - matrix[index]
        euclidean = np.sqrt(np.square(delta).sum(axis=1))
        distances.append(float(np.partition(euclidean, k - 1)[k - 1]))
    reference = development[["query_id", "chrom"]].copy()
    for offset, feature in enumerate(DOMAIN_FEATURES):
        reference[feature] = matrix[:, offset]
    reference["crossfit_knn_distance"] = distances
    artifact = {
        "feature_names": list(DOMAIN_FEATURES),
        "medians": medians.tolist(),
        "scales": scales.tolist(),
        "q01": q01.tolist(),
        "q99": q99.tolist(),
        "k": k,
        "distance_reference": sorted(float(value) for value in distances),
        "reference_query_count": n,
    }
    return artifact, reference


def apply_domain_gate(
    frame: pd.DataFrame,
    artifact: dict[str, object],
    reference: pd.DataFrame,
) -> pd.DataFrame:
    result = frame.copy()
    medians = np.asarray(artifact["medians"], dtype=float)
    scales = np.asarray(artifact["scales"], dtype=float)
    q01 = np.asarray(artifact["q01"], dtype=float)
    q99 = np.asarray(artifact["q99"], dtype=float)
    matrix, missing_fraction = _domain_matrix(result, medians, scales)
    reference_matrix = reference.loc[:, DOMAIN_FEATURES].to_numpy(float)
    k = int(artifact["k"])
    neighbors = NearestNeighbors(n_neighbors=min(k, len(reference_matrix))).fit(reference_matrix)
    distances = neighbors.kneighbors(matrix, return_distance=True)[0][:, -1]
    raw = result.loc[:, DOMAIN_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    oor = ((raw < q01) | (raw > q99)).sum(axis=1) / len(DOMAIN_FEATURES)
    reference_distances = np.asarray(artifact["distance_reference"], dtype=float)
    percentile = (
        np.searchsorted(reference_distances, distances, side="left")
        + np.searchsorted(reference_distances, distances, side="right")
    ) / (2.0 * len(reference_distances))
    p_support = np.where(percentile <= 0.90, 1.0, np.clip((0.99 - percentile) / 0.09, 0, 1))
    o_support = np.where(oor <= 0.10, 1.0, np.clip((0.25 - oor) / 0.15, 0, 1))
    assessable = (
        result.candidate_count.to_numpy(int) > 0
    ) & (missing_fraction <= 0.20) & (int(artifact["reference_query_count"]) >= 100)
    support = np.where(assessable, np.minimum(p_support, o_support), 0.0)
    status = np.full(len(result), "STRONGLY_OUT_OF_DOMAIN", dtype=object)
    status[(percentile <= 0.99) & (oor <= 0.25)] = "WEAKLY_OUT_OF_DOMAIN"
    status[(percentile <= 0.90) & (oor <= 0.10)] = "IN_DOMAIN"
    status[~assessable] = "UNASSESSABLE_DOMAIN"
    result["domain_knn_distance"] = distances
    result["domain_distance_percentile"] = percentile
    result["domain_out_of_range_fraction"] = oor
    result["domain_missing_fraction"] = missing_fraction
    result["a_domain"] = support
    result["domain_status"] = status
    return result


def _fit_discrimination(
    development: pd.DataFrame,
    calibration: pd.DataFrame,
    min_class_count: int,
    seed: int,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    eligible_development = development[
        development.assay_completeness.ge(0.80)
        & development.assayed_candidate_count.ge(2)
        & development.top1_assayed
        & development.top2_assayed
    ].copy()
    eligible_calibration = calibration[
        calibration.assay_completeness.ge(0.80)
        & calibration.assayed_candidate_count.ge(2)
        & calibration.top1_assayed
        & calibration.top2_assayed
    ].copy()
    development_counts = eligible_development.label_discrimination.value_counts().to_dict()
    identifiable = all(development_counts.get(label, 0) >= min_class_count for label in (0, 1))
    artifact: dict[str, object] = {
        "feature_names": list(DISCRIMINATION_FEATURES),
        "identifiable": identifiable,
        "development_class_counts": {str(k): int(v) for k, v in development_counts.items()},
        "platt_calibrated": False,
        "platt_coefficient": 1.0,
        "platt_intercept": 0.0,
    }
    if not identifiable:
        development["a_discrimination"] = 1.0
        calibration["a_discrimination"] = 1.0
        artifact["status"] = "not_identifiable_neutral_component"
        return artifact, development, calibration
    model = _pipeline(1.0, seed)
    model.fit(
        eligible_development.loc[:, DISCRIMINATION_FEATURES],
        eligible_development.label_discrimination,
    )
    mean, scale, coef, intercept = _extract_linear(model)
    artifact.update(
        {
            "status": "fitted_l2_logistic",
            "scaler_mean": list(mean),
            "scaler_scale": list(scale),
            "coefficients": list(coef),
            "intercept": intercept,
        }
    )
    for target in (development, calibration):
        target["a_discrimination"] = model.predict_proba(
            target.loc[:, DISCRIMINATION_FEATURES]
        )[:, 1]
    calibration_counts = eligible_calibration.label_discrimination.value_counts().to_dict()
    platt_ready = all(calibration_counts.get(label, 0) >= min_class_count for label in (0, 1))
    artifact["calibration_class_counts"] = {
        str(k): int(v) for k, v in calibration_counts.items()
    }
    if platt_ready:
        probabilities = eligible_calibration.a_discrimination.to_numpy(float)
        logits = np.log(np.clip(probabilities, 1e-8, 1 - 1e-8) / np.clip(1 - probabilities, 1e-8, 1))
        platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
        platt.fit(logits.reshape(-1, 1), eligible_calibration.label_discrimination)
        artifact["platt_calibrated"] = True
        artifact["platt_coefficient"] = float(platt.coef_[0, 0])
        artifact["platt_intercept"] = float(platt.intercept_[0])
        for target in (development, calibration):
            raw = target.a_discrimination.to_numpy(float)
            raw_logit = np.log(np.clip(raw, 1e-8, 1 - 1e-8) / np.clip(1 - raw, 1e-8, 1))
            target["a_discrimination"] = expit(
                float(artifact["platt_coefficient"]) * raw_logit
                + float(artifact["platt_intercept"])
            )
    return artifact, development, calibration


def train_selective_assignment(
    candidates: pd.DataFrame,
    split_assignments: pd.DataFrame,
    *,
    regularization_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
    min_class_count: int = 50,
    assignment_threshold: float = 0.80,
    seed: int = 20260620,
) -> SelectiveTrainingResult:
    split = split_assignments[["query_id", "split", "outer_fold"]].drop_duplicates("query_id")
    values = candidates.merge(split, on="query_id", how="left", validate="many_to_one")
    if values.split.isna().any():
        raise LeakageError("reconstructed query lacks frozen Phase-4 split assignment")
    values["gene_score"] = np.nan
    development = values[values.split.eq("development")]
    calibration = values[values.split.eq("calibration")]
    folds = sorted(int(value) for value in development.outer_fold.dropna().unique())
    selected_c: list[float] = []
    for fold in folds:
        train = development[
            development.outer_fold.ne(fold) & development.label_state.ne("masked_unassayed")
        ]
        heldout = development[development.outer_fold.eq(fold)]
        if train.label.nunique() < 2:
            raise LeakageError(f"gene model fold {fold} lacks both labels")
        c_value = _select_c(
            train.assign(row_id=train.query_id.astype(str) + "|" + train.gene_id.astype(str)),
            MODEL_FEATURES,
            regularization_grid,
            seed + fold,
        )
        selected_c.append(c_value)
        model = _pipeline(c_value, seed + fold)
        model.fit(train.loc[:, MODEL_FEATURES], train.label.astype(int))
        values.loc[heldout.index, "gene_score"] = model.decision_function(
            heldout.loc[:, MODEL_FEATURES]
        )
    final_c = float(np.median(selected_c))
    final_gene = _pipeline(final_c, seed)
    assayed_development = development[development.label_state.ne("masked_unassayed")]
    final_gene.fit(assayed_development.loc[:, MODEL_FEATURES], assayed_development.label.astype(int))
    values.loc[calibration.index, "gene_score"] = final_gene.decision_function(
        calibration.loc[:, MODEL_FEATURES]
    )
    if values.gene_score.isna().any():
        raise LeakageError("full-query OOF scores are incomplete")
    query_features = build_query_features(values)
    dev_queries = query_features[query_features.split.eq("development")].copy()
    cal_queries = query_features[query_features.split.eq("calibration")].copy()
    domain_artifact, domain_reference = fit_domain_reference(dev_queries)
    dev_queries = apply_domain_gate(dev_queries, domain_artifact, domain_reference)
    cal_queries = apply_domain_gate(cal_queries, domain_artifact, domain_reference)
    discrimination, dev_queries, cal_queries = _fit_discrimination(
        dev_queries, cal_queries, min_class_count, seed
    )
    for target in (dev_queries, cal_queries):
        target["a_coverage"] = coverage_gate(target)
        target["a_combined"] = (
            target.a_coverage * target.a_discrimination * target.a_domain
        ).clip(0.0, 1.0)
        target["assignment_status"] = np.where(
            target.candidate_count.eq(0),
            "UNASSIGNED_NO_CANDIDATE",
            np.where(
                target.domain_status.eq("UNASSESSABLE_DOMAIN"),
                "UNASSIGNED_OUT_OF_DOMAIN",
                np.where(
                    target.a_combined.ge(assignment_threshold), "ASSIGNABLE_CALL", "ABSTAIN"
                ),
            ),
        )
    gene_mean, gene_scale, gene_coef, gene_intercept = _extract_linear(final_gene)
    artifact = {
        "schema_version": "2.0.0",
        "artifact_version": "phase4b-selective-assignment/1.0.0",
        "assignment_architecture": "coverage_x_discrimination_x_domain",
        "model_type": "element_first_l2_logistic_with_domain_selective_assignment",
        "feature_names": list(MODEL_FEATURES),
        "gene_scaler_mean": list(gene_mean),
        "gene_scaler_scale": list(gene_scale),
        "gene_coefficients": list(gene_coef),
        "gene_intercept": gene_intercept,
        "temperature": 1.0,
        "temperature_identifiable": False,
        "coverage_component": {
            "formula": "I(candidate_count>0)*(1-missingness)*quality*(0.25+0.75*(1-distance_only_fraction))",
            "deterministic": True,
        },
        "discrimination_component": discrimination,
        "domain_component": domain_artifact,
        "assignment_call_threshold": assignment_threshold,
        "confidence_interpretation": "domain_aware_selective_assignment_confidence_not_calibrated_probability",
        "release_status": (
            "production_candidate"
            if bool(discrimination["identifiable"])
            else "diagnostic_only_not_identifiable"
        ),
        "random_seed": seed,
        "selected_gene_regularization": selected_c,
        "split_fingerprint": hashlib.sha256(
            "\n".join(
                f"{row.query_id}\t{row.split}\t{row.outer_fold}"
                for row in split.sort_values("query_id").itertuples(index=False)
            ).encode("utf-8")
        ).hexdigest(),
        "gasperini_used": False,
        "tap_seq_used": False,
    }
    coefficient_rows = [
        {"component": "gene_ranking", "feature": name, "coefficient": value}
        for name, value in zip(MODEL_FEATURES, gene_coef, strict=True)
    ]
    if discrimination.get("identifiable"):
        coefficient_rows.extend(
            {
                "component": "discrimination",
                "feature": name,
                "coefficient": value,
            }
            for name, value in zip(
                DISCRIMINATION_FEATURES,
                discrimination["coefficients"],
                strict=True,
            )
        )
    diagnostics = {
        "development_query_count": len(dev_queries),
        "calibration_query_count": len(cal_queries),
        "eligible_discrimination_development_count": int(
            (
                dev_queries.assay_completeness.ge(0.80)
                & dev_queries.top1_assayed
                & dev_queries.top2_assayed
            ).sum()
        ),
        "discrimination_identifiable": bool(discrimination["identifiable"]),
        "temperature_identifiable": False,
        "masked_candidates_used_as_negatives": 0,
        "release_status": artifact["release_status"],
    }
    return SelectiveTrainingResult(
        artifact,
        values,
        dev_queries,
        cal_queries,
        domain_reference,
        pd.DataFrame(coefficient_rows),
        diagnostics,
    )


def write_selective_training(result: SelectiveTrainingResult, output_dir: str | Path) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    (root / "model_artifact.json").write_text(
        json.dumps(result.artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    result.coefficients.to_parquet(root / "model_coefficients.parquet", index=False)
    result.domain_reference.to_parquet(root / "domain_reference.parquet", index=False)
    result.development_queries.to_parquet(
        root / "development_query_features.parquet", index=False
    )
    result.calibration_queries.to_parquet(
        root / "calibration_query_features.parquet", index=False
    )
    result.candidates.to_parquet(root / "scored_full_candidates.parquet", index=False)
    (root / "training_diagnostics.json").write_text(
        json.dumps(result.diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
