from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from rpfm.inference.distributions import temperature_softmax

from .external import require_external_validation_freeze
from .reconstruction import MODEL_FEATURES
from .selective import apply_domain_gate, build_query_features, coverage_gate


def _gene_logits(frame: pd.DataFrame, artifact: dict[str, object]) -> np.ndarray:
    features = frame.loc[:, MODEL_FEATURES].to_numpy(float)
    mean = np.asarray(artifact["gene_scaler_mean"], dtype=float)
    scale = np.asarray(artifact["gene_scaler_scale"], dtype=float)
    coefficients = np.asarray(artifact["gene_coefficients"], dtype=float)
    return (features - mean).dot(coefficients / scale) + float(artifact["gene_intercept"])


def prepare_external_candidates(pairs: pd.DataFrame, artifact: dict[str, object]) -> pd.DataFrame:
    frame = pairs.copy()
    frame["chrom"] = frame.query_id.astype(str).str.extract(r"chr([^:]+)", expand=False)
    frame["split"] = "external_validation"
    frame["outer_fold"] = pd.NA
    frame["label_state"] = np.where(frame.label.astype(int).eq(1), "assayed_hit", "assayed_nonhit")
    frame["contact_supported"] = frame.contact_coverage.gt(0.0)
    frame["abc_supported"] = frame.abc_score.gt(0.0)
    frame["pchic_supported"] = False
    frame["distance_only"] = ~(frame.contact_supported | frame.abc_supported)
    frame["feature_complete"] = np.isfinite(frame.loc[:, MODEL_FEATURES].to_numpy(float)).all(axis=1)
    frame["path_count"] = 1
    frame["context_count"] = 1
    frame["source_count"] = (
        frame.contact_supported.astype(int) + frame.abc_supported.astype(int) + 1
    )
    frame["gene_score"] = _gene_logits(frame, artifact)
    return frame


def _query_probabilities(frame: pd.DataFrame) -> pd.DataFrame:
    outputs = []
    for _, group in frame.groupby("query_id", sort=False):
        distribution = temperature_softmax(
            dict(zip(group.gene_id.astype(str), group.gene_score.astype(float), strict=True)),
            1.0,
        )
        output = group.copy()
        output["conditional_probability"] = output.gene_id.astype(str).map(distribution)
        abc = output.abc_score.clip(lower=0.0)
        output["abc_probability"] = abc / abc.sum() if abc.sum() > 0 else 1.0 / len(output)
        distance = np.exp(-output.distance_log1p)
        output["distance_probability"] = distance / distance.sum()
        outputs.append(output)
    return pd.concat(outputs, ignore_index=True)


def _query_accuracy(frame: pd.DataFrame, score: str, k: int) -> float:
    values = []
    for _, group in frame.groupby("query_id", sort=False):
        if len(group) < 2 or group.label.sum() <= 0:
            continue
        ranked = group.sort_values([score, "gene_id"], ascending=[False, True]).head(k)
        values.append(int(ranked.label.max() == 1))
    return float(np.mean(values)) if values else math.nan


def evaluate_external_pairs(
    pairs: pd.DataFrame,
    *,
    model_artifact_path: str | Path,
    domain_reference_path: str | Path,
    freeze_manifest_path: str | Path,
    validation_name: str,
    exposure_status: str,
    bootstrap_replicates: int = 2000,
    seed: int = 20260620,
    min_confirmatory_positive_pairs: int = 20,
    min_confirmatory_nonhit_pairs: int = 200,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
]:
    require_external_validation_freeze(freeze_manifest_path, model_artifact_path)
    artifact = json.loads(Path(model_artifact_path).read_text(encoding="utf-8"))
    reference = pd.read_parquet(domain_reference_path)
    candidates = prepare_external_candidates(pairs, artifact)
    candidates = _query_probabilities(candidates)
    queries = build_query_features(candidates)
    queries = apply_domain_gate(queries, artifact["domain_component"], reference)
    queries["a_coverage"] = coverage_gate(queries)
    queries["a_discrimination"] = 1.0
    queries["a_combined"] = queries.a_coverage * queries.a_domain
    candidates = candidates.merge(
        queries[["query_id", "a_coverage", "a_discrimination", "a_domain", "a_combined", "domain_status"]],
        on="query_id",
        how="left",
        validate="many_to_one",
    )
    candidates["selective_score"] = candidates.conditional_probability * candidates.a_combined
    methods = {
        "conditional_ranking": "conditional_probability",
        "selective_assignment": "selective_score",
        "ABC": "abc_probability",
        "distance": "distance_probability",
    }
    metric_rows = []
    labels = candidates.label.astype(int).to_numpy()
    for method, column in methods.items():
        score = candidates[column].to_numpy(float)
        clipped = np.clip(score, 1e-8, 1 - 1e-8)
        ranking_column = "conditional_probability" if method == "selective_assignment" else column
        metric_rows.append(
            {
                "validation_name": validation_name,
                "exposure_status": exposure_status,
                "method": method,
                "auprc": float(average_precision_score(labels, score)),
                "log_loss": float(log_loss(labels, clipped, labels=[0, 1])),
                "brier": float(brier_score_loss(labels, clipped)),
                "top1_accuracy": _query_accuracy(candidates, ranking_column, 1),
                "top3_accuracy": _query_accuracy(candidates, ranking_column, 3),
            }
        )
    metrics = pd.DataFrame(metric_rows)

    top = candidates.sort_values(
        ["query_id", "conditional_probability", "gene_id"], ascending=[True, False, True]
    ).drop_duplicates("query_id")
    top["correct"] = top.label.astype(int)
    top = top.sort_values(["a_combined", "query_id"], ascending=[False, True]).reset_index(drop=True)
    risk_rows = []
    for coverage in np.linspace(0.1, 1.0, 10):
        count = max(1, int(math.ceil(len(top) * coverage)))
        retained = top.head(count)
        risk_rows.append(
            {
                "validation_name": validation_name,
                "coverage": float(coverage),
                "retained_query_count": count,
                "risk": float(1.0 - retained.correct.mean()),
                "precision": float(retained.correct.mean()),
                "minimum_a_combined": float(retained.a_combined.min()),
            }
        )
    risk = pd.DataFrame(risk_rows)

    rng = np.random.default_rng(seed)
    query_ids = candidates.query_id.astype(str).unique()
    query_codes = pd.Categorical(
        candidates.query_id.astype(str), categories=query_ids
    ).codes
    bootstrap = []
    for replicate in range(bootstrap_replicates):
        sampled_codes = rng.integers(0, len(query_ids), size=len(query_ids))
        multiplicity = np.bincount(sampled_codes, minlength=len(query_ids))
        sample_weight = multiplicity[query_codes]
        included = sample_weight > 0
        if np.unique(labels[included]).size < 2:
            continue
        bootstrap.append(
            {
                "replicate": replicate,
                "delta_auprc_conditional_vs_abc": float(
                    average_precision_score(
                        labels,
                        candidates.conditional_probability.to_numpy(float),
                        sample_weight=sample_weight,
                    )
                    - average_precision_score(
                        labels,
                        candidates.abc_probability.to_numpy(float),
                        sample_weight=sample_weight,
                    )
                ),
                "delta_auprc_selective_vs_abc": float(
                    average_precision_score(
                        labels,
                        candidates.selective_score.to_numpy(float),
                        sample_weight=sample_weight,
                    )
                    - average_precision_score(
                        labels,
                        candidates.abc_probability.to_numpy(float),
                        sample_weight=sample_weight,
                    )
                ),
                "improvement_log_loss_conditional_vs_abc": float(
                    log_loss(
                        labels,
                        np.clip(candidates.abc_probability.to_numpy(float), 1e-8, 1 - 1e-8),
                        labels=[0, 1],
                        sample_weight=sample_weight,
                    )
                    - log_loss(
                        labels,
                        np.clip(
                            candidates.conditional_probability.to_numpy(float),
                            1e-8,
                            1 - 1e-8,
                        ),
                        labels=[0, 1],
                        sample_weight=sample_weight,
                    )
                ),
                "improvement_log_loss_selective_vs_abc": float(
                    log_loss(
                        labels,
                        np.clip(candidates.abc_probability.to_numpy(float), 1e-8, 1 - 1e-8),
                        labels=[0, 1],
                        sample_weight=sample_weight,
                    )
                    - log_loss(
                        labels,
                        np.clip(candidates.selective_score.to_numpy(float), 1e-8, 1 - 1e-8),
                        labels=[0, 1],
                        sample_weight=sample_weight,
                    )
                ),
            }
        )
    bootstrap_frame = pd.DataFrame(bootstrap)

    def ci95(column: str) -> list[float]:
        values = bootstrap_frame[column]
        return [float(values.quantile(0.025)), float(values.quantile(0.975))]

    selective_auprc_ci = ci95("delta_auprc_selective_vs_abc")
    selective_log_loss_ci = ci95("improvement_log_loss_selective_vs_abc")
    hard_gate_pass = selective_auprc_ci[0] > 0.0 and selective_log_loss_ci[0] > 0.0
    query_sizes = candidates.groupby("query_id").size()
    multi_candidate_ids = set(query_sizes[query_sizes >= 2].index.astype(str))
    multi_candidate = candidates[candidates.query_id.astype(str).isin(multi_candidate_ids)]
    multi_positive_count = int(multi_candidate.label.sum())
    multi_nonhit_count = int((1 - multi_candidate.label).sum())
    overlap_powered = (
        multi_positive_count >= min_confirmatory_positive_pairs
        and multi_nonhit_count >= min_confirmatory_nonhit_pairs
    )
    if not overlap_powered:
        gain_gate = "UNASSESSABLE_INSUFFICIENT_MULTI_CANDIDATE_OVERLAP"
    elif hard_gate_pass:
        gain_gate = "FAIL_PIP_X_ABC_NOT_EVALUABLE"
    else:
        gain_gate = "FAIL_ABC_METRICS_AND_PIP_X_ABC_NOT_EVALUABLE"
    summary = {
        "schema_version": "2.0.0",
        "validation_name": validation_name,
        "exposure_status": exposure_status,
        "pair_count": len(candidates),
        "query_count": int(candidates.query_id.nunique()),
        "positive_pair_count": int(candidates.label.sum()),
        "assayed_nonhit_pair_count": int((1 - candidates.label).sum()),
        "multi_candidate_query_count": len(multi_candidate_ids),
        "multi_candidate_positive_pair_count": multi_positive_count,
        "multi_candidate_nonhit_pair_count": multi_nonhit_count,
        "confirmatory_overlap_powered": overlap_powered,
        "domain_status_counts": {
            str(key): int(value) for key, value in queries.domain_status.value_counts().items()
        },
        "median_a_combined": float(queries.a_combined.median()),
        "delta_auprc_conditional_vs_abc_ci95": ci95(
            "delta_auprc_conditional_vs_abc"
        ),
        "delta_auprc_selective_vs_abc_ci95": selective_auprc_ci,
        "improvement_log_loss_conditional_vs_abc_ci95": ci95(
            "improvement_log_loss_conditional_vs_abc"
        ),
        "improvement_log_loss_selective_vs_abc_ci95": selective_log_loss_ci,
        "pip_x_abc_comparator_status": "NOT_EVALUABLE_NO_VARIANT_PIP_IN_ELEMENT_SCREEN",
        "pre_registered_external_gain_gate": gain_gate,
        "bootstrap_replicates": len(bootstrap_frame),
        "calibration_metrics_interpretation": "descriptive_only_not_identifiable",
    }
    return candidates, metrics, risk, bootstrap_frame, summary


def write_external_validation(
    candidates: pd.DataFrame,
    metrics: pd.DataFrame,
    risk: pd.DataFrame,
    bootstrap: pd.DataFrame,
    summary: dict[str, object],
    output_dir: str | Path,
) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    candidates.to_parquet(root / "scored_pairs.parquet", index=False)
    metrics.to_parquet(root / "metric_by_model.parquet", index=False)
    risk.to_parquet(root / "risk_coverage.parquet", index=False)
    bootstrap.to_parquet(root / "grouped_bootstrap.parquet", index=False)
    (root / "validation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
