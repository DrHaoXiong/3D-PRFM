from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rpfm.contracts import SCHEMA_VERSION
from rpfm.errors import LeakageError, SchemaError

from .assignability import GeneRankingSummary, validate_assignability_training_rows
from .crossfit import crossfit_fingerprint, grouped_fold_assignment
from .gene_ranker import summarize_gene_scores


@dataclass(frozen=True)
class TrainingConfig:
    random_seed: int = 20260620
    calibration_fraction: float = 0.20
    outer_folds: int = 5
    regularization_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    min_assay_completeness: float = 0.80
    min_calibration_class_count: int = 50
    min_temperature_queries: int = 50
    assignment_call_threshold: float = 0.80


@dataclass(frozen=True)
class FrozenModelArtifact:
    schema_version: str
    model_type: str
    training_unit: str
    feature_names: tuple[str, ...]
    gene_scaler_mean: tuple[float, ...]
    gene_scaler_scale: tuple[float, ...]
    gene_coefficients: tuple[float, ...]
    gene_intercept: float
    assignability_feature_names: tuple[str, ...]
    assignability_scaler_mean: tuple[float, ...]
    assignability_scaler_scale: tuple[float, ...]
    assignability_coefficients: tuple[float, ...]
    assignability_intercept: float
    platt_coefficient: float
    platt_intercept: float
    platt_calibrated: bool
    temperature: float
    temperature_identifiable: bool
    assignment_call_threshold: float
    confidence_interpretation: str
    random_seed: int
    development_fold_fingerprint: str
    calibration_group_fingerprint: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ElementFirstTrainingResult:
    artifact: FrozenModelArtifact
    oof_pair_predictions: tuple[dict[str, object], ...]
    oof_assignability_rows: tuple[dict[str, object], ...]
    split_assignments: tuple[dict[str, object], ...]
    diagnostics: dict[str, object]


PAIR_REQUIRED = {
    "row_id", "query_id", "chrom", "batch", "gene_id", "label",
    "assay_completeness", "coverage", "missingness", "assay_quality",
}
ASSIGNABILITY_FEATURES = (
    "max_gene_score", "top1_top2_gap", "entropy", "top_gene_probability",
    "candidate_count", "coverage", "missingness", "assay_quality",
)


def _validate_pairs(frame: pd.DataFrame, feature_names: Sequence[str]) -> pd.DataFrame:
    missing = PAIR_REQUIRED.union(feature_names).difference(frame.columns)
    if missing:
        raise SchemaError(f"training pairs missing columns: {', '.join(sorted(missing))}")
    values = frame.copy()
    if values.row_id.duplicated().any():
        raise LeakageError("training row_id values must be unique")
    values["label"] = values.label.astype(int)
    if not set(values.label).issubset({0, 1}):
        raise SchemaError("training labels must be 0/1")
    numeric = values.loc[:, list(feature_names)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(float)).all():
        raise SchemaError("training features must be finite; imputation must be explicit upstream")
    values.loc[:, list(feature_names)] = numeric
    if ((values.assay_completeness < 0.0) | (values.assay_completeness > 1.0)).any():
        raise SchemaError("assay_completeness must be in [0,1]")
    return values


def _calibration_groups(frame: pd.DataFrame, fraction: float, seed: int) -> set[str]:
    groups = sorted(frame.chrom.astype(str).unique())
    if len(groups) < 3:
        raise LeakageError("at least three chromosome groups are required")
    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(groups))
    target = max(1, round(len(groups) * fraction))
    return set(shuffled[:target])


def _pipeline(c_value: float, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=c_value, l1_ratio=0.0, solver="lbfgs", max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )


def _select_c(
    frame: pd.DataFrame,
    feature_names: Sequence[str],
    grid: Sequence[float],
    seed: int,
) -> float:
    groups = sorted(frame.chrom.astype(str).unique())
    if len(groups) < 2:
        return float(grid[0])
    inner_folds = min(3, len(groups))
    assignments = grouped_fold_assignment(
        dict(zip(frame.row_id.astype(str), frame.chrom.astype(str), strict=True)),
        inner_folds,
        seed=seed,
    )
    best: tuple[float, float] | None = None
    for c_value in grid:
        losses: list[float] = []
        for fold in range(inner_folds):
            validation_mask = frame.row_id.astype(str).map(assignments) == fold
            training = frame.loc[~validation_mask]
            validation = frame.loc[validation_mask]
            if training.label.nunique() < 2 or validation.empty:
                continue
            model = _pipeline(float(c_value), seed)
            model.fit(training.loc[:, feature_names], training.label)
            probabilities = model.predict_proba(validation.loc[:, feature_names])[:, 1]
            losses.append(log_loss(validation.label, probabilities, labels=[0, 1]))
        score = math.fsum(losses) / len(losses) if losses else float("inf")
        candidate = (score, float(c_value))
        if best is None or candidate < best:
            best = candidate
    if best is None or not math.isfinite(best[0]):
        raise LeakageError("inner grouped CV could not fit a valid gene-ranking model")
    return best[1]


def _query_summaries(
    pairs: pd.DataFrame,
    score_column: str,
    fold_by_row: dict[str, int],
    min_completeness: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for query_id, group in pairs.groupby("query_id", sort=True):
        folds = set(group.row_id.astype(str).map(fold_by_row))
        if len(folds) != 1:
            raise LeakageError(f"query {query_id} crosses outer folds")
        scores = dict(zip(group.gene_id.astype(str), group[score_column].astype(float), strict=True))
        summary = summarize_gene_scores(scores)
        rows.append(
            {
                "row_id": str(query_id),
                "outer_fold": int(next(iter(folds))),
                "generated_out_of_fold": True,
                **summary,
                "coverage": float(group.coverage.mean()),
                "missingness": float(group.missingness.mean()),
                "assay_quality": float(group.assay_quality.mean()),
                "assay_completeness": float(group.assay_completeness.min()),
                # Experimental assignability is a query-level property. It must
                # not depend on which candidate the OOF model ranks first.
                "label_assignable": int(group.label.max()),
            }
        )
    result = pd.DataFrame(rows)
    result = result.loc[result.assay_completeness >= min_completeness].reset_index(drop=True)
    safety_rows = [
        GeneRankingSummary(
            row_id=str(row.row_id), outer_fold=int(row.outer_fold),
            generated_out_of_fold=bool(row.generated_out_of_fold),
            max_gene_score=float(row.max_gene_score), top1_top2_gap=float(row.top1_top2_gap),
            entropy=float(row.entropy), top_gene_probability=float(row.top_gene_probability),
            candidate_count=int(row.candidate_count), coverage=float(row.coverage),
            missingness=float(row.missingness), label_assignable=int(row.label_assignable),
        )
        for row in result.itertuples(index=False)
    ]
    validate_assignability_training_rows(safety_rows)
    return result


def _temperature(calibration: pd.DataFrame, min_queries: int) -> tuple[float, bool, int]:
    eligible = []
    for _, group in calibration.groupby("query_id", sort=False):
        if len(group) >= 2 and group.label.sum() >= 1:
            eligible.append(group)
    if len(eligible) < min_queries:
        return 1.0, False, len(eligible)

    def objective(log_temperature: float) -> float:
        temperature = math.exp(log_temperature)
        loss = 0.0
        for group in eligible:
            scores = group.gene_score.to_numpy(float) / temperature
            scores -= scores.max()
            probabilities = np.exp(scores)
            probabilities /= probabilities.sum()
            hit_probability = float(probabilities[group.label.to_numpy(int) == 1].sum())
            loss -= math.log(max(hit_probability, 1e-15))
        return loss / len(eligible)

    result = minimize_scalar(objective, bounds=(math.log(0.1), math.log(10.0)), method="bounded")
    return (float(math.exp(result.x)), bool(result.success), len(eligible))


def _extract_linear(model: Pipeline) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], float]:
    scaler: StandardScaler = model.named_steps["scale"]
    logistic: LogisticRegression = model.named_steps["model"]
    return (
        tuple(float(value) for value in scaler.mean_),
        tuple(float(value) for value in scaler.scale_),
        tuple(float(value) for value in logistic.coef_[0]),
        float(logistic.intercept_[0]),
    )


def train_element_first(
    pairs: pd.DataFrame,
    feature_names: Sequence[str],
    *,
    config: TrainingConfig = TrainingConfig(),
) -> ElementFirstTrainingResult:
    values = _validate_pairs(pairs, feature_names)
    calibration_chromosomes = _calibration_groups(
        values, config.calibration_fraction, config.random_seed
    )
    calibration = values.loc[values.chrom.astype(str).isin(calibration_chromosomes)].copy()
    development = values.loc[~values.chrom.astype(str).isin(calibration_chromosomes)].copy()
    if development.label.nunique() < 2:
        raise LeakageError("development split must contain both labels")
    n_folds = min(config.outer_folds, development.chrom.astype(str).nunique())
    query_to_chrom = development.groupby("query_id").chrom.nunique()
    if (query_to_chrom > 1).any():
        raise LeakageError("a query_id may not cross chromosomes")
    gene_to_chrom = values.groupby("gene_id").chrom.nunique()
    if (gene_to_chrom > 1).any():
        raise LeakageError("a target gene may not cross chromosome groups")
    row_to_group = dict(zip(development.row_id.astype(str), development.chrom.astype(str), strict=True))
    fold_by_row = grouped_fold_assignment(row_to_group, n_folds, seed=config.random_seed)
    development["outer_fold"] = development.row_id.astype(str).map(fold_by_row)
    development["gene_score"] = np.nan
    selected_cs: list[float] = []
    for fold in range(n_folds):
        training = development.loc[development.outer_fold != fold]
        validation = development.loc[development.outer_fold == fold]
        selected_c = _select_c(
            training, feature_names, config.regularization_grid, config.random_seed + fold
        )
        selected_cs.append(selected_c)
        model = _pipeline(selected_c, config.random_seed + fold)
        model.fit(training.loc[:, feature_names], training.label)
        development.loc[validation.index, "gene_score"] = model.decision_function(
            validation.loc[:, feature_names]
        )
    if development.gene_score.isna().any():
        raise LeakageError("OOF gene scores are incomplete")

    summaries = _query_summaries(
        development, "gene_score", fold_by_row, config.min_assay_completeness
    )
    if summaries.label_assignable.nunique() < 2:
        raise LeakageError("OOF assignability rows require both labels")
    assignability_model = _pipeline(1.0, config.random_seed)
    assignability_model.fit(summaries.loc[:, ASSIGNABILITY_FEATURES], summaries.label_assignable)

    final_c = float(np.median(selected_cs))
    gene_model = _pipeline(final_c, config.random_seed)
    gene_model.fit(development.loc[:, feature_names], development.label)
    calibration["gene_score"] = gene_model.decision_function(calibration.loc[:, feature_names])
    calibration_fold = {str(row_id): 0 for row_id in calibration.row_id}
    calibration_summaries = _query_summaries(
        calibration, "gene_score", calibration_fold, config.min_assay_completeness
    )
    raw_assignability = assignability_model.predict_proba(
        calibration_summaries.loc[:, ASSIGNABILITY_FEATURES]
    )[:, 1]
    calibration_summaries["raw_assignability"] = raw_assignability
    counts = calibration_summaries.label_assignable.value_counts().to_dict()
    platt_ready = all(counts.get(label, 0) >= config.min_calibration_class_count for label in (0, 1))
    platt_coefficient = 1.0
    platt_intercept = 0.0
    if platt_ready:
        logits = np.log(np.clip(raw_assignability, 1e-8, 1 - 1e-8) / np.clip(1 - raw_assignability, 1e-8, 1))
        platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
        platt.fit(logits.reshape(-1, 1), calibration_summaries.label_assignable)
        platt_coefficient = float(platt.coef_[0, 0])
        platt_intercept = float(platt.intercept_[0])
    temperature, temperature_identifiable, temperature_query_count = _temperature(
        calibration.loc[calibration.assay_completeness >= config.min_assay_completeness],
        config.min_temperature_queries,
    )

    gene_mean, gene_scale, gene_coef, gene_intercept = _extract_linear(gene_model)
    assign_mean, assign_scale, assign_coef, assign_intercept = _extract_linear(assignability_model)
    calibration_fingerprint = hashlib.sha256(
        "\n".join(sorted(calibration_chromosomes)).encode("utf-8")
    ).hexdigest()
    development_split = development[
        ["row_id", "query_id", "gene_id", "chrom", "batch", "outer_fold"]
    ].copy()
    development_split["split"] = "development"
    calibration_split = calibration[["row_id", "query_id", "gene_id", "chrom", "batch"]].copy()
    calibration_split["outer_fold"] = pd.NA
    calibration_split["split"] = "calibration"
    split_assignments = pd.concat(
        [development_split, calibration_split], ignore_index=True
    ).sort_values(["split", "chrom", "query_id", "gene_id"], kind="stable")
    artifact = FrozenModelArtifact(
        schema_version=SCHEMA_VERSION,
        model_type="element_first_l2_logistic",
        training_unit="experimentally_assayed_element_gene_pair",
        feature_names=tuple(feature_names),
        gene_scaler_mean=gene_mean,
        gene_scaler_scale=gene_scale,
        gene_coefficients=gene_coef,
        gene_intercept=gene_intercept,
        assignability_feature_names=ASSIGNABILITY_FEATURES,
        assignability_scaler_mean=assign_mean,
        assignability_scaler_scale=assign_scale,
        assignability_coefficients=assign_coef,
        assignability_intercept=assign_intercept,
        platt_coefficient=platt_coefficient,
        platt_intercept=platt_intercept,
        platt_calibrated=platt_ready,
        temperature=temperature,
        temperature_identifiable=temperature_identifiable,
        assignment_call_threshold=config.assignment_call_threshold,
        confidence_interpretation=(
            "calibrated_experimental_domain_assignment_confidence"
            if platt_ready
            else "experimental_domain_assignment_confidence"
        ),
        random_seed=config.random_seed,
        development_fold_fingerprint=crossfit_fingerprint(fold_by_row),
        calibration_group_fingerprint=calibration_fingerprint,
    )
    return ElementFirstTrainingResult(
        artifact=artifact,
        oof_pair_predictions=tuple(
            development[
                ["row_id", "query_id", "gene_id", "label", "outer_fold", "gene_score"]
            ].to_dict(orient="records")
        ),
        oof_assignability_rows=tuple(summaries.to_dict(orient="records")),
        split_assignments=tuple(split_assignments.to_dict(orient="records")),
        diagnostics={
            "schema_version": SCHEMA_VERSION,
            "development_pair_count": len(development),
            "calibration_pair_count": len(calibration),
            "oof_query_count": len(summaries),
            "calibration_query_count": len(calibration_summaries),
            "calibration_class_counts": {str(key): int(value) for key, value in counts.items()},
            "temperature_query_count": temperature_query_count,
            "temperature_identifiable": temperature_identifiable,
            "platt_calibrated": platt_ready,
            "selected_regularization": selected_cs,
            "calibration_chromosomes": sorted(calibration_chromosomes),
            "development_chromosomes": sorted(
                development.chrom.astype(str).unique().tolist()
            ),
            "outer_fold_count": n_folds,
            "assignability_label": "any_successful_assayed_candidate_is_hit",
            "batch_held_out_sensitivity": (
                "not_evaluable_single_batch"
                if values.batch.astype(str).nunique() < 2
                else "requires_separate_sensitivity_run"
            ),
            "gasperini_used": False,
            "pseudo_variant_primary_training": False,
        },
    )


def write_training_result(result: ElementFirstTrainingResult, output_dir: str | Path) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.json").write_text(
        json.dumps(result.artifact.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(result.oof_pair_predictions).to_parquet(root / "oof_pair_predictions.parquet", index=False)
    pd.DataFrame(result.oof_assignability_rows).to_parquet(
        root / "oof_assignability_rows.parquet", index=False
    )
    pd.DataFrame(result.split_assignments).to_parquet(
        root / "split_assignments.parquet", index=False
    )
    (root / "training_diagnostics.json").write_text(
        json.dumps(result.diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
