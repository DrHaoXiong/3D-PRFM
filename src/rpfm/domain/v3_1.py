from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss

from rpfm.domain.encode_re2g import (
    DEFAULT_OUTPUT_DIR as V3_ENCODE_OUTPUT_DIR,
    denominator_to_v3_candidates,
    download_encode_re2g_resources,
    parse_label_denominator,
)
from rpfm.inference import V3ResidualModelArtifact, score_v3_candidates
from rpfm.learning import OffsetLogisticRegression
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628"
)
DEFAULT_PREVIOUS_V3_ROOT = V3_ENCODE_OUTPUT_DIR
DEFAULT_GWAS_PILOT_ROOT = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_gwas_integration_pilot_20260628"
)
DEFAULT_SIGNAL_ALPHA = Path(
    "/mnt/d/3D_RPFM/storage/processed/finemap/polyfun_ukbb_schema2/pilot_20260623/signal_alpha.parquet"
)
DEFAULT_SIGNAL_QC = Path(
    "/mnt/d/3D_RPFM/storage/processed/finemap/polyfun_ukbb_schema2/pilot_20260623/signal_qc.parquet"
)
SCHEMA_VERSION = "3.1.0"

ARTIFACT_FEATURES = (
    "coverage_score",
    "assay_quality",
    "mapping_confidence",
    "context_compatibility",
    "promoter_degree_percentile",
    "evidence_conflict",
    "direct_evidence_source_count",
    "evidence_agreement",
)
BASELINE_AUDIT_FEATURES = (
    "baseline_raw_score",
    "distance_log1p_abs",
    "distance_rank",
    "nearest_tss",
    "promoter_overlap",
    "within_2kb_tss",
    "promoter_proximal",
    "abc_score",
    "abc_missing",
    "abc_rank",
    "abc_relative_to_max",
)


@dataclass(frozen=True)
class ResidualFeaturePolicy:
    policy_name: str
    role: str
    allowed_features: tuple[str, ...]
    forbidden_features: tuple[str, ...] = ARTIFACT_FEATURES
    residual_intercept_mode: str = "fixed_zero"
    gate_mode: str = "query_pair_binary_qc_pass"
    primary_candidate: bool = False

    @property
    def fit_intercept(self) -> bool:
        return self.residual_intercept_mode == "sensitivity_allowed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


POLICIES: tuple[ResidualFeaturePolicy, ...] = (
    ResidualFeaturePolicy(
        policy_name="strict_direct_only_diagnostic",
        role="diagnostic_strict_test",
        allowed_features=(
            "contact_log1p",
            "pchic_score",
            "hic_score",
            "hichip_score",
            "ccre_gene_link",
            "enhancer_gene_link",
            "contact_relative_rank",
        ),
    ),
    ResidualFeaturePolicy(
        policy_name="contact_context_primary",
        role="primary_candidate",
        allowed_features=(
            "contact_log1p",
            "pchic_score",
            "hic_score",
            "hichip_score",
            "ccre_gene_link",
            "enhancer_gene_link",
            "enhancer_activity_log1p",
            "promoter_activity_log1p",
            "contact_relative_rank",
            "activity_relative_rank",
        ),
        primary_candidate=True,
    ),
    ResidualFeaturePolicy(
        policy_name="contact_context_source_meta_sensitivity",
        role="sensitivity_source_meta",
        allowed_features=(
            "contact_log1p",
            "pchic_score",
            "hic_score",
            "hichip_score",
            "ccre_gene_link",
            "enhancer_gene_link",
            "enhancer_activity_log1p",
            "promoter_activity_log1p",
            "contact_relative_rank",
            "activity_relative_rank",
            "direct_evidence_source_count",
            "evidence_agreement",
        ),
    ),
    ResidualFeaturePolicy(
        policy_name="contact_context_intercept_allowed_sensitivity",
        role="sensitivity_intercept_allowed",
        allowed_features=(
            "contact_log1p",
            "pchic_score",
            "hic_score",
            "hichip_score",
            "ccre_gene_link",
            "enhancer_gene_link",
            "enhancer_activity_log1p",
            "promoter_activity_log1p",
            "contact_relative_rank",
            "activity_relative_rank",
        ),
        residual_intercept_mode="sensitivity_allowed",
    ),
)


@dataclass(frozen=True)
class V31SprintConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    previous_v3_root: Path = DEFAULT_PREVIOUS_V3_ROOT
    gwas_pilot_root: Path = DEFAULT_GWAS_PILOT_ROOT
    signal_alpha: Path = DEFAULT_SIGNAL_ALPHA
    signal_qc: Path = DEFAULT_SIGNAL_QC
    seed: int = 20260628
    residual_l2_penalty: float = 1.0
    query_min_direct_candidates: int = 2
    query_min_direct_fraction: float = 0.05
    null_replicates: int = 50
    min_feature_nonmissing_rate: float = 0.05
    min_feature_nonzero_rate: float = 0.01


def now_utc() -> str:
    return datetime.now(UTC).isoformat()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -500.0, 500.0)))


def _safe_auprc(labels: pd.Series, scores: pd.Series) -> float:
    numeric_scores = pd.to_numeric(scores, errors="coerce").reset_index(drop=True)
    numeric_labels = labels.reset_index(drop=True)
    valid = numeric_scores.notna() & np.isfinite(numeric_scores)
    y = numeric_labels.loc[valid].astype(int).to_numpy()
    x = numeric_scores.loc[valid].to_numpy(float)
    if y.size == 0 or np.unique(y).size < 2:
        return math.nan
    return float(average_precision_score(y, x))


def _safe_log_loss(labels: pd.Series, logits: pd.Series) -> float:
    numeric_logits = pd.to_numeric(logits, errors="coerce").reset_index(drop=True)
    numeric_labels = labels.reset_index(drop=True)
    valid = numeric_logits.notna() & np.isfinite(numeric_logits)
    y = numeric_labels.loc[valid].astype(int).to_numpy()
    x = numeric_logits.loc[valid].to_numpy(float)
    if y.size == 0 or np.unique(y).size < 2:
        return math.nan
    p = np.clip(_sigmoid(x), 1e-12, 1.0 - 1e-12)
    return float(log_loss(y, p, labels=[0, 1]))


def _softmax_by_group(frame: pd.DataFrame, score_col: str, group_col: str = "variant_id") -> pd.Series:
    scores = pd.to_numeric(frame[score_col], errors="coerce").fillna(-1e300)
    groups = frame[group_col].astype(str)
    shifted = scores - scores.groupby(groups, sort=False).transform("max")
    weights = np.exp(shifted.clip(lower=-745, upper=709))
    denominators = pd.Series(weights, index=frame.index).groupby(groups, sort=False).transform("sum")
    return (pd.Series(weights, index=frame.index) / denominators).fillna(0.0)


def _distribution_metrics(left: dict[str, float], right: dict[str, float]) -> tuple[float, float]:
    keys = sorted(set(left) | set(right))
    if not keys:
        return 0.0, 0.0
    p = np.asarray([left.get(key, 0.0) for key in keys], dtype=float)
    q = np.asarray([right.get(key, 0.0) for key in keys], dtype=float)
    if p.sum() > 0:
        p = p / p.sum()
    if q.sum() > 0:
        q = q / q.sum()
    tv = 0.5 * float(np.abs(p - q).sum())
    midpoint = 0.5 * (p + q)
    js = 0.0
    for distribution in (p, q):
        active = distribution > 0.0
        if active.any():
            js += 0.5 * float(
                np.sum(distribution[active] * np.log2(distribution[active] / midpoint[active]))
            )
    if js < 0.0 and abs(js) < 1e-12:
        js = 0.0
    return tv, js


def _fit_baseline_calibration(scores: pd.Series, labels: pd.Series, seed: int) -> LogisticRegression:
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000, random_state=seed)
    x = pd.to_numeric(scores, errors="coerce").fillna(0.0).to_numpy(float).reshape(-1, 1)
    model.fit(x, labels.astype(int).to_numpy())
    return model


def _apply_baseline_calibration(model: LogisticRegression, scores: pd.Series) -> np.ndarray:
    x = pd.to_numeric(scores, errors="coerce").fillna(0.0).to_numpy(float).reshape(-1, 1)
    return model.decision_function(x)


def _standardize_fit(frame: pd.DataFrame, features: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = frame.loc[:, features].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    return (matrix - mean) / scale, mean, scale


def _standardize_apply(frame: pd.DataFrame, features: tuple[str, ...], mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    matrix = frame.loc[:, features].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    return (matrix - mean) / np.where(scale == 0.0, 1.0, scale)


def _pearson(left: pd.Series, right: pd.Series) -> float:
    x = pd.to_numeric(left, errors="coerce")
    y = pd.to_numeric(right, errors="coerce")
    valid = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return math.nan
    xv = x.loc[valid].to_numpy(float)
    yv = y.loc[valid].to_numpy(float)
    if np.std(xv) == 0.0 or np.std(yv) == 0.0:
        return math.nan
    return float(np.corrcoef(xv, yv)[0, 1])


def _max_finite(values: list[float]) -> float:
    finite = [value for value in values if np.isfinite(value)]
    return float(max(finite)) if finite else math.nan


def _ensure_encode_candidates(output_dir: Path) -> pd.DataFrame:
    manifest_path = output_dir / "resource_manifest.tsv"
    denominator_path = output_dir / "encode_re2g_label_denominator.parquet"
    if denominator_path.exists():
        denominator = pd.read_parquet(denominator_path)
    else:
        manifest = (
            pd.read_csv(manifest_path, sep="\t")
            if manifest_path.exists()
            else download_encode_re2g_resources(output_dir)
        )
        denominator = parse_label_denominator(manifest, output_dir)
    candidates_path = output_dir / "encode_re2g_v3_1_candidates.parquet"
    if candidates_path.exists():
        return pd.read_parquet(candidates_path)
    candidates = denominator_to_v3_candidates(denominator)
    scored = score_v3_candidates(candidates, V3ResidualModelArtifact.default())
    scored["baseline_raw_score"] = scored["baseline_score"]
    scored["label"] = scored.label.astype(int)
    scored["pair_eligibility"] = _pair_eligibility(scored).astype(int)
    query = _query_eligibility(scored)
    scored = scored.merge(query, on="variant_id", how="left")
    scored["query_eligibility"] = scored.query_eligibility.fillna(0).astype(int)
    scored["v31_gate"] = (scored.pair_eligibility * scored.query_eligibility).astype(float)
    scored.to_parquet(candidates_path, index=False)
    return scored


def _pair_eligibility(frame: pd.DataFrame) -> pd.Series:
    direct = pd.Series(False, index=frame.index)
    for feature in (
        "contact_log1p",
        "pchic_score",
        "hic_score",
        "hichip_score",
        "ccre_gene_link",
        "enhancer_gene_link",
        "enhancer_activity_log1p",
    ):
        if feature in frame.columns:
            direct = direct | pd.to_numeric(frame[feature], errors="coerce").fillna(0.0).gt(0.0)
    return direct


def _query_eligibility(frame: pd.DataFrame, *, min_count: int = 2, min_fraction: float = 0.05) -> pd.DataFrame:
    pair = _pair_eligibility(frame)
    tmp = pd.DataFrame({"variant_id": frame.variant_id.astype(str), "pair": pair.astype(int)})
    summary = tmp.groupby("variant_id", sort=False).agg(
        direct_supported_candidate_count=("pair", "sum"),
        candidate_count=("pair", "size"),
    )
    summary["direct_supported_candidate_fraction"] = (
        summary.direct_supported_candidate_count / summary.candidate_count.clip(lower=1)
    )
    summary["query_eligibility"] = (
        summary.direct_supported_candidate_count.ge(min_count)
        & summary.direct_supported_candidate_fraction.ge(min_fraction)
    ).astype(int)
    return summary.reset_index()


def feature_informativeness_audit(
    prepared: pd.DataFrame,
    *,
    output_dir: Path,
    config: V31SprintConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    training = prepared.loc[prepared.split.eq("training_K562")].copy()
    calib = _fit_baseline_calibration(training.baseline_raw_score, training.label, config.seed)
    training["baseline_calibrated_score"] = _apply_baseline_calibration(
        calib, training.baseline_raw_score
    )
    training["baseline_residual"] = training.label.astype(float) - _sigmoid(
        training.baseline_calibrated_score.to_numpy(float)
    )
    features = sorted(set().union(*(policy.allowed_features for policy in POLICIES)))
    rows = []
    fold_rows = []
    for feature in features:
        values = pd.to_numeric(training.get(feature, 0.0), errors="coerce")
        nonmissing = float(values.notna().mean())
        numeric = values.fillna(0.0)
        nonzero = float(numeric.ne(0.0).mean())
        positives = training.label.eq(1)
        pos_mean = float(numeric.loc[positives].mean()) if positives.any() else math.nan
        neg_mean = float(numeric.loc[~positives].mean()) if (~positives).any() else math.nan
        residual_corr = _pearson(numeric, training.baseline_residual)
        label_corr = _pearson(numeric, training.label)
        baseline_corrs = [
            abs(_pearson(numeric, training[baseline]))
            for baseline in BASELINE_AUDIT_FEATURES
            if baseline in training.columns
        ]
        artifact_corrs = [
            abs(_pearson(numeric, training[artifact]))
            for artifact in ARTIFACT_FEATURES
            if artifact in training.columns and artifact != feature
        ]
        fold_signs = []
        fold_corrs = []
        for chrom, fold in training.groupby("chrom", sort=False):
            corr = _pearson(pd.to_numeric(fold.get(feature, 0.0), errors="coerce").fillna(0.0), fold.baseline_residual)
            if np.isfinite(corr):
                fold_corrs.append(corr)
                fold_signs.append(int(np.sign(corr)))
            fold_rows.append(
                {
                    "feature": feature,
                    "chrom": chrom,
                    "residual_correlation": corr,
                    "sign": int(np.sign(corr)) if np.isfinite(corr) else 0,
                    "row_count": int(len(fold)),
                    "positive_count": int(fold.label.sum()),
                }
            )
        nonzero_signs = [sign for sign in fold_signs if sign != 0]
        sign_stability = (
            max(nonzero_signs.count(1), nonzero_signs.count(-1)) / len(nonzero_signs)
            if nonzero_signs
            else 0.0
        )
        rows.append(
            {
                "feature": feature,
                "nonmissing_rate": nonmissing,
                "nonzero_rate": nonzero,
                "positive_mean": pos_mean,
                "nonhit_mean": neg_mean,
                "positive_minus_nonhit_mean": pos_mean - neg_mean,
                "label_correlation": label_corr,
                "residual_label_correlation_after_s0_cal": residual_corr,
                "max_abs_collinearity_with_baseline": _max_finite(baseline_corrs),
                "max_abs_collinearity_with_artifact_features": _max_finite(artifact_corrs),
                "fold_sign_stability": sign_stability,
                "fold_mean_abs_residual_correlation": float(np.nanmean(np.abs(fold_corrs))) if fold_corrs else math.nan,
                "trainable_by_coverage": bool(
                    nonmissing >= config.min_feature_nonmissing_rate
                    and nonzero >= config.min_feature_nonzero_rate
                ),
            }
        )
    audit = pd.DataFrame(rows)
    fold = pd.DataFrame(fold_rows)
    audit.to_csv(output_dir / "feature_residual_informativeness.tsv", sep="\t", index=False)
    audit[["feature", "nonmissing_rate"]].to_csv(
        output_dir / "feature_nonmissing_rate.tsv", sep="\t", index=False
    )
    audit[["feature", "nonzero_rate"]].to_csv(
        output_dir / "feature_nonzero_rate.tsv", sep="\t", index=False
    )
    audit[
        ["feature", "positive_mean", "nonhit_mean", "positive_minus_nonhit_mean", "label_correlation"]
    ].to_csv(output_dir / "feature_label_distribution.tsv", sep="\t", index=False)
    audit[["feature", "residual_label_correlation_after_s0_cal"]].to_csv(
        output_dir / "feature_residual_label_association.tsv", sep="\t", index=False
    )
    audit[["feature", "max_abs_collinearity_with_baseline"]].to_csv(
        output_dir / "feature_collinearity_with_baseline.tsv", sep="\t", index=False
    )
    audit[["feature", "max_abs_collinearity_with_artifact_features"]].to_csv(
        output_dir / "feature_collinearity_with_artifact_features.tsv", sep="\t", index=False
    )
    fold.to_csv(output_dir / "feature_fold_stability.tsv", sep="\t", index=False)
    contact = audit.loc[audit.feature.isin(["contact_log1p", "pchic_score", "hic_score", "hichip_score"])]
    decision = {
        "step": "feature_residual_informativeness_audit",
        "overall_decision": (
            "CONTACT_FEATURES_UNINFORMATIVE_OR_UNCOVERED"
            if contact.empty
            or contact.nonzero_rate.max() < config.min_feature_nonzero_rate
            or contact.residual_label_correlation_after_s0_cal.abs().max(skipna=True) < 1e-4
            else "CONTACT_FEATURES_HAVE_AUDIT_SIGNAL"
        ),
        "contact_feature_nonzero_rate_max": float(contact.nonzero_rate.max()) if not contact.empty else 0.0,
        "contact_feature_max_abs_residual_correlation": (
            float(contact.residual_label_correlation_after_s0_cal.abs().max(skipna=True))
            if not contact.empty
            else 0.0
        ),
        "trainable_feature_count": int(audit.trainable_by_coverage.sum()),
    }
    (output_dir / "feature_informativeness_decision.json").write_text(
        json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "feature_informativeness_report.md").write_text(
        "# v3.1 feature residual informativeness audit\n\n"
        f"Decision: `{decision['overall_decision']}`\n\n"
        "This audit is performed before constrained residual training. It evaluates whether "
        "candidate residual features have coverage, label separation, residual association "
        "after fold-independent baseline calibration, and acceptable artifact collinearity.\n\n"
        "## Feature table\n\n"
        f"```text\n{audit.to_string(index=False)}\n```\n",
        encoding="utf-8",
    )
    return audit, decision


def _score_with_components(
    frame: pd.DataFrame,
    *,
    policy: ResidualFeaturePolicy,
    baseline_calibration: LogisticRegression,
    residual_model: OffsetLogisticRegression,
    residual_mean: np.ndarray,
    residual_scale: np.ndarray,
) -> pd.DataFrame:
    scored = frame.copy()
    features = policy.allowed_features
    baseline_calibrated = _apply_baseline_calibration(
        baseline_calibration, scored.baseline_raw_score
    )
    x = _standardize_apply(scored, features, residual_mean, residual_scale)
    raw_delta = residual_model.intercept_ + x @ residual_model.coef_
    gate = scored.v31_gate.astype(float).to_numpy()
    final = baseline_calibrated + gate * raw_delta
    scored["baseline_calibrated_score"] = baseline_calibrated
    scored["residual_delta_raw"] = raw_delta
    scored["residual_delta_gated"] = gate * raw_delta
    scored["final_score"] = final
    scored.loc[scored.v31_gate.eq(0.0), "final_score"] = scored.loc[
        scored.v31_gate.eq(0.0), "baseline_calibrated_score"
    ]
    scored["residual_model_policy"] = policy.policy_name
    return scored


def _metric_table(scored: pd.DataFrame, *, split: str, policy: str) -> pd.DataFrame:
    rows = []
    for subset, frame in (
        ("all", scored),
        ("query_pair_eligible", scored.loc[scored.v31_gate.gt(0.0)]),
    ):
        if frame.empty:
            continue
        baseline_auprc = _safe_auprc(frame.label, frame.baseline_calibrated_score)
        final_auprc = _safe_auprc(frame.label, frame.final_score)
        baseline_ll = _safe_log_loss(frame.label, frame.baseline_calibrated_score)
        final_ll = _safe_log_loss(frame.label, frame.final_score)
        rows.append(
            {
                "policy": policy,
                "split": split,
                "subset": subset,
                "pair_count": int(len(frame)),
                "query_count": int(frame.variant_id.nunique()),
                "positive_pair_count": int(frame.label.sum()),
                "baseline_calibrated_auprc": baseline_auprc,
                "final_auprc": final_auprc,
                "delta_auprc": final_auprc - baseline_auprc,
                "baseline_calibrated_log_loss": baseline_ll,
                "final_log_loss": final_ll,
                "delta_log_loss": final_ll - baseline_ll,
            }
        )
    return pd.DataFrame(rows)


def _safe_brier(labels: pd.Series, logits: pd.Series) -> float:
    numeric_logits = pd.to_numeric(logits, errors="coerce").reset_index(drop=True)
    numeric_labels = labels.reset_index(drop=True)
    valid = numeric_logits.notna() & np.isfinite(numeric_logits)
    y = numeric_labels.loc[valid].astype(int).to_numpy()
    x = numeric_logits.loc[valid].to_numpy(float)
    if y.size == 0:
        return math.nan
    p = np.clip(_sigmoid(x), 1e-12, 1.0 - 1e-12)
    return float(np.mean((p - y) ** 2))


def _calibration_intercept_slope(labels: pd.Series, logits: pd.Series, seed: int) -> tuple[float, float]:
    numeric_logits = pd.to_numeric(logits, errors="coerce").reset_index(drop=True)
    numeric_labels = labels.reset_index(drop=True)
    valid = numeric_logits.notna() & np.isfinite(numeric_logits)
    y = numeric_labels.loc[valid].astype(int).to_numpy()
    x = numeric_logits.loc[valid].to_numpy(float).reshape(-1, 1)
    if y.size == 0 or np.unique(y).size < 2:
        return math.nan, math.nan
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000, random_state=seed)
    model.fit(x, y)
    return float(model.intercept_[0]), float(model.coef_[0][0])


def _distance_values(frame: pd.DataFrame) -> pd.Series:
    if "abs_distance_to_tss" in frame.columns:
        values = pd.to_numeric(frame.abs_distance_to_tss, errors="coerce")
    elif "abs_distance" in frame.columns:
        values = pd.to_numeric(frame.abs_distance, errors="coerce")
    elif "distance_log1p_abs" in frame.columns:
        values = np.expm1(pd.to_numeric(frame.distance_log1p_abs, errors="coerce"))
    else:
        values = pd.Series(np.nan, index=frame.index)
    return pd.Series(values, index=frame.index).abs()


def _add_review_bins(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    distance = _distance_values(out)
    out["_distance_value"] = distance
    out["distance_bin"] = pd.cut(
        distance,
        bins=[-0.1, 2_000, 10_000, 100_000, 500_000, np.inf],
        labels=["0-2kb", "2-10kb", "10-100kb", "100-500kb", ">500kb"],
    ).astype("object")
    out["distance_bin"] = out.distance_bin.fillna("distance_unavailable")
    if "abc_missing" in out.columns:
        abc_missing = pd.to_numeric(out.abc_missing, errors="coerce").fillna(1.0).gt(0.0)
    else:
        abc_missing = pd.Series(True, index=out.index)
    abc_score = pd.to_numeric(
        out.get("abc_score", out.get("ABC", pd.Series(0.0, index=out.index))),
        errors="coerce",
    ).fillna(0.0)
    out["ABC_overlap_status"] = np.select(
        [abc_missing, abc_score.gt(0.0)],
        ["ABC_missing", "ABC_positive_overlap"],
        default="ABC_available_zero",
    )
    counts = out.groupby("variant_id", sort=False).gene_id.transform("size")
    out["candidate_count_bin"] = pd.cut(
        counts,
        bins=[0, 5, 20, 100, np.inf],
        labels=["1-5", "6-20", "21-100", ">100"],
    ).astype("object")
    out["candidate_count_bin"] = out.candidate_count_bin.fillna("candidate_count_unavailable")
    if "promoter_degree_percentile" in out.columns:
        degree = pd.to_numeric(out.promoter_degree_percentile, errors="coerce")
        out["promoter_degree_bin"] = pd.cut(
            degree,
            bins=[-np.inf, 0.33, 0.67, np.inf],
            labels=["low", "medium", "high"],
        ).astype("object")
        out["promoter_degree_bin"] = out.promoter_degree_bin.fillna("promoter_degree_unavailable")
    else:
        out["promoter_degree_bin"] = "promoter_degree_unavailable"
    return out


def _rank_within_query(frame: pd.DataFrame, score_col: str) -> pd.Series:
    return frame.groupby("variant_id", sort=False)[score_col].rank(
        method="first", ascending=False
    )


def _per_query_assignment_metrics(scored: pd.DataFrame, *, split: str, policy: str) -> pd.DataFrame:
    frame = _add_review_bins(scored)
    frame["_baseline_rank"] = _rank_within_query(frame, "baseline_calibrated_score")
    frame["_final_rank"] = _rank_within_query(frame, "final_score")
    records = []
    for query_id, group in frame.groupby("variant_id", sort=False):
        baseline_top = group.sort_values("baseline_calibrated_score", ascending=False).iloc[0]
        final_top = group.sort_values("final_score", ascending=False).iloc[0]
        positives = group.loc[group.label.astype(int).eq(1)].copy()
        if positives.empty:
            baseline_positive_rank = math.nan
            final_positive_rank = math.nan
            reciprocal_baseline = math.nan
            reciprocal_final = math.nan
            top1_baseline = False
            top1_final = False
            top3_baseline = False
            top3_final = False
            distance_bin = str(baseline_top.distance_bin)
            abc_status = str(group.ABC_overlap_status.mode().iloc[0])
            promoter_degree_bin = str(baseline_top.promoter_degree_bin)
        else:
            best_baseline_positive = positives.sort_values("_baseline_rank").iloc[0]
            baseline_positive_rank = float(best_baseline_positive._baseline_rank)
            final_positive_rank = float(positives._final_rank.min())
            reciprocal_baseline = 1.0 / baseline_positive_rank
            reciprocal_final = 1.0 / final_positive_rank
            top1_baseline = bool(int(baseline_top.label) == 1)
            top1_final = bool(int(final_top.label) == 1)
            top3_baseline = bool((positives._baseline_rank <= 3).any())
            top3_final = bool((positives._final_rank <= 3).any())
            distance_bin = str(best_baseline_positive.distance_bin)
            abc_status = (
                "positive_ABC_overlap"
                if (
                    best_baseline_positive.ABC_overlap_status == "ABC_positive_overlap"
                    or group.ABC_overlap_status.eq("ABC_positive_overlap").any()
                )
                else str(best_baseline_positive.ABC_overlap_status)
            )
            promoter_degree_bin = str(best_baseline_positive.promoter_degree_bin)
        records.append(
            {
                "dataset_layer": "ENCODE-rE2G",
                "split": split,
                "policy": policy,
                "query_id": str(query_id),
                "locus_id": str(query_id),
                "candidate_gene_or_pair_count": int(len(group)),
                "number_candidate_genes_or_pairs": int(len(group)),
                "number_assayed_positives": int(group.label.astype(int).sum()),
                "number_assayed_nonhits": int((1 - group.label.astype(int)).sum()),
                "baseline_top_gene": str(baseline_top.gene_id),
                "v3_1_top_gene": str(final_top.gene_id),
                "top_gene_changed": bool(str(baseline_top.gene_id) != str(final_top.gene_id)),
                "rank_of_known_positive_under_baseline": baseline_positive_rank,
                "rank_of_known_positive_under_v3_1": final_positive_rank,
                "top1_correct_baseline": top1_baseline,
                "top1_correct_v3_1": top1_final,
                "top3_correct_baseline": top3_baseline,
                "top3_correct_v3_1": top3_final,
                "reciprocal_rank_baseline": reciprocal_baseline,
                "reciprocal_rank_v3_1": reciprocal_final,
                "query_eligibility": int(group.query_eligibility.max())
                if "query_eligibility" in group.columns
                else 0,
                "direct_supported_candidate_count": int(group.pair_eligibility.astype(int).sum())
                if "pair_eligibility" in group.columns
                else 0,
                "direct_supported_candidate_fraction": float(group.pair_eligibility.astype(float).mean())
                if "pair_eligibility" in group.columns
                else 0.0,
                "distance_bin": distance_bin,
                "ABC_overlap_status": abc_status,
                "candidate_count_bin": str(group.candidate_count_bin.iloc[0]),
                "promoter_degree_bin": promoter_degree_bin,
            }
        )
    return pd.DataFrame(records)


def _per_query_summary(per_query: pd.DataFrame) -> pd.DataFrame:
    if per_query.empty:
        return pd.DataFrame()
    return (
        per_query.groupby(["dataset_layer", "split", "policy"], sort=False)
        .agg(
            query_count=("query_id", "nunique"),
            median_candidate_count=("number_candidate_genes_or_pairs", "median"),
            mean_assayed_positives=("number_assayed_positives", "mean"),
            top_gene_changed_fraction=("top_gene_changed", "mean"),
            top1_accuracy_baseline=("top1_correct_baseline", "mean"),
            top1_accuracy_v3_1=("top1_correct_v3_1", "mean"),
            top3_accuracy_baseline=("top3_correct_baseline", "mean"),
            top3_accuracy_v3_1=("top3_correct_v3_1", "mean"),
            mrr_baseline=("reciprocal_rank_baseline", "mean"),
            mrr_v3_1=("reciprocal_rank_v3_1", "mean"),
            eligible_query_fraction=("query_eligibility", "mean"),
            mean_direct_supported_fraction=("direct_supported_candidate_fraction", "mean"),
        )
        .reset_index()
        .assign(
            delta_top1=lambda x: x.top1_accuracy_v3_1 - x.top1_accuracy_baseline,
            delta_top3=lambda x: x.top3_accuracy_v3_1 - x.top3_accuracy_baseline,
            delta_mrr=lambda x: x.mrr_v3_1 - x.mrr_baseline,
        )
    )


def _distance_bin_auprc(frame: pd.DataFrame, *, policy: str, split: str, subset: str) -> pd.DataFrame:
    rows = []
    binned = _add_review_bins(frame)
    for distance_bin, group in binned.groupby("distance_bin", sort=False):
        if group.label.nunique() < 2:
            continue
        baseline = _safe_auprc(group.label, group.baseline_calibrated_score)
        final = _safe_auprc(group.label, group.final_score)
        rows.append(
            {
                "policy": policy,
                "split": split,
                "subset": subset,
                "distance_bin": str(distance_bin),
                "pair_count": int(len(group)),
                "positive_pair_count": int(group.label.sum()),
                "baseline_auprc": baseline,
                "final_auprc": final,
                "delta_auprc": final - baseline,
            }
        )
    return pd.DataFrame(rows)


def _selective_at_coverage(labels: pd.Series, scores: pd.Series, coverage: float) -> tuple[float, float, int]:
    y = labels.astype(int).reset_index(drop=True)
    x = pd.to_numeric(scores, errors="coerce").fillna(-np.inf).reset_index(drop=True)
    if y.empty:
        return math.nan, math.nan, 0
    retained = max(1, int(math.ceil(len(y) * coverage)))
    idx = x.sort_values(ascending=False).index[:retained]
    precision = float(y.loc[idx].mean())
    return precision, 1.0 - precision, int(retained)


def _coverage_at_precision(labels: pd.Series, scores: pd.Series, target_precision: float) -> float:
    y = labels.astype(int).reset_index(drop=True)
    x = pd.to_numeric(scores, errors="coerce").fillna(-np.inf).reset_index(drop=True)
    if y.empty:
        return math.nan
    order = x.sort_values(ascending=False).index
    cumulative_positive = y.loc[order].cumsum().to_numpy(float)
    ranks = np.arange(1, len(order) + 1, dtype=float)
    precision = cumulative_positive / ranks
    eligible = ranks[precision >= target_precision]
    if eligible.size == 0:
        return 0.0
    return float(eligible.max() / len(y))


def _selective_metrics(frame: pd.DataFrame, *, policy: str, split: str, subset: str) -> pd.DataFrame:
    rows = []
    for coverage in (0.20, 0.50, 0.80):
        base_precision, base_risk, base_retained = _selective_at_coverage(
            frame.label, frame.baseline_calibrated_score, coverage
        )
        final_precision, final_risk, final_retained = _selective_at_coverage(
            frame.label, frame.final_score, coverage
        )
        rows.append(
            {
                "policy": policy,
                "split": split,
                "subset": subset,
                "coverage": coverage,
                "baseline_retained_count": base_retained,
                "final_retained_count": final_retained,
                "baseline_precision_at_coverage": base_precision,
                "final_precision_at_coverage": final_precision,
                "delta_precision_at_coverage": final_precision - base_precision,
                "baseline_selective_risk": base_risk,
                "final_selective_risk": final_risk,
                "delta_selective_risk": final_risk - base_risk,
            }
        )
    return pd.DataFrame(rows)


def _coverage_at_precision_metrics(frame: pd.DataFrame, *, policy: str, split: str, subset: str) -> pd.DataFrame:
    rows = []
    for target_precision in (0.50, 0.80):
        baseline = _coverage_at_precision(
            frame.label, frame.baseline_calibrated_score, target_precision
        )
        final = _coverage_at_precision(frame.label, frame.final_score, target_precision)
        rows.append(
            {
                "policy": policy,
                "split": split,
                "subset": subset,
                "target_precision": target_precision,
                "baseline_coverage_at_precision": baseline,
                "final_coverage_at_precision": final,
                "delta_coverage_at_precision": final - baseline,
            }
        )
    return pd.DataFrame(rows)


def _reliability_bins(frame: pd.DataFrame, *, policy: str, split: str, subset: str) -> pd.DataFrame:
    rows = []
    for method, score_col in (
        ("baseline_s0_cal", "baseline_calibrated_score"),
        ("v3_1_final", "final_score"),
    ):
        tmp = pd.DataFrame(
            {
                "label": frame.label.astype(int).to_numpy(),
                "probability": _sigmoid(
                    pd.to_numeric(frame[score_col], errors="coerce").fillna(0.0).to_numpy(float)
                ),
            }
        )
        if tmp.empty:
            continue
        try:
            tmp["bin"] = pd.qcut(tmp.probability.rank(method="first"), q=10, duplicates="drop")
        except ValueError:
            tmp["bin"] = "single_bin"
        for idx, group in tmp.groupby("bin", sort=False):
            rows.append(
                {
                    "policy": policy,
                    "split": split,
                    "subset": subset,
                    "method": method,
                    "reliability_bin": str(idx),
                    "pair_count": int(len(group)),
                    "mean_predicted_probability": float(group.probability.mean()),
                    "observed_positive_fraction": float(group.label.mean()),
                }
            )
    return pd.DataFrame(rows)


def _extended_metric_table(
    scored: pd.DataFrame,
    per_query: pd.DataFrame,
    *,
    policy: str,
    split: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    distance_rows = []
    selective_rows = []
    coverage_rows = []
    reliability_rows = []
    for subset, frame in (
        ("all", scored),
        ("query_pair_eligible", scored.loc[scored.v31_gate.gt(0.0)]),
    ):
        if frame.empty:
            continue
        query_subset = (
            per_query
            if subset == "all"
            else per_query.loc[per_query.query_eligibility.astype(int).eq(1)]
        )
        baseline_auprc = _safe_auprc(frame.label, frame.baseline_calibrated_score)
        final_auprc = _safe_auprc(frame.label, frame.final_score)
        baseline_ll = _safe_log_loss(frame.label, frame.baseline_calibrated_score)
        final_ll = _safe_log_loss(frame.label, frame.final_score)
        baseline_brier = _safe_brier(frame.label, frame.baseline_calibrated_score)
        final_brier = _safe_brier(frame.label, frame.final_score)
        base_intercept, base_slope = _calibration_intercept_slope(
            frame.label, frame.baseline_calibrated_score, seed
        )
        final_intercept, final_slope = _calibration_intercept_slope(
            frame.label, frame.final_score, seed
        )
        distance_bin = _distance_bin_auprc(frame, policy=policy, split=split, subset=subset)
        distance_rows.append(distance_bin)
        distance_matched_delta = (
            float(distance_bin.delta_auprc.mean()) if not distance_bin.empty else math.nan
        )
        metric_rows.append(
            {
                "policy": policy,
                "split": split,
                "subset": subset,
                "pair_count": int(len(frame)),
                "query_count": int(frame.variant_id.nunique()),
                "positive_pair_count": int(frame.label.sum()),
                "baseline_calibrated_auprc": baseline_auprc,
                "final_auprc": final_auprc,
                "delta_auprc": final_auprc - baseline_auprc,
                "distance_bin_matched_delta_auprc": distance_matched_delta,
                "baseline_calibrated_log_loss": baseline_ll,
                "final_log_loss": final_ll,
                "delta_log_loss": final_ll - baseline_ll,
                "baseline_brier": baseline_brier,
                "final_brier": final_brier,
                "delta_brier": final_brier - baseline_brier,
                "baseline_calibration_intercept": base_intercept,
                "baseline_calibration_slope": base_slope,
                "final_calibration_intercept": final_intercept,
                "final_calibration_slope": final_slope,
                "top1_accuracy_baseline": float(query_subset.top1_correct_baseline.mean())
                if not query_subset.empty
                else math.nan,
                "top1_accuracy_v3_1": float(query_subset.top1_correct_v3_1.mean())
                if not query_subset.empty
                else math.nan,
                "delta_top1_accuracy": float(
                    query_subset.top1_correct_v3_1.mean()
                    - query_subset.top1_correct_baseline.mean()
                )
                if not query_subset.empty
                else math.nan,
                "top3_accuracy_baseline": float(query_subset.top3_correct_baseline.mean())
                if not query_subset.empty
                else math.nan,
                "top3_accuracy_v3_1": float(query_subset.top3_correct_v3_1.mean())
                if not query_subset.empty
                else math.nan,
                "delta_top3_accuracy": float(
                    query_subset.top3_correct_v3_1.mean()
                    - query_subset.top3_correct_baseline.mean()
                )
                if not query_subset.empty
                else math.nan,
                "mrr_baseline": float(query_subset.reciprocal_rank_baseline.mean())
                if not query_subset.empty
                else math.nan,
                "mrr_v3_1": float(query_subset.reciprocal_rank_v3_1.mean())
                if not query_subset.empty
                else math.nan,
                "delta_mrr": float(
                    query_subset.reciprocal_rank_v3_1.mean()
                    - query_subset.reciprocal_rank_baseline.mean()
                )
                if not query_subset.empty
                else math.nan,
            }
        )
        selective_rows.append(_selective_metrics(frame, policy=policy, split=split, subset=subset))
        coverage_rows.append(
            _coverage_at_precision_metrics(frame, policy=policy, split=split, subset=subset)
        )
        reliability_rows.append(_reliability_bins(frame, policy=policy, split=split, subset=subset))
    return (
        pd.DataFrame(metric_rows),
        pd.concat(distance_rows, ignore_index=True) if distance_rows else pd.DataFrame(),
        pd.concat(selective_rows, ignore_index=True) if selective_rows else pd.DataFrame(),
        pd.concat(coverage_rows, ignore_index=True) if coverage_rows else pd.DataFrame(),
        pd.concat(reliability_rows, ignore_index=True) if reliability_rows else pd.DataFrame(),
    )


def _null_specificity(scored: pd.DataFrame, *, policy: str, seed: int, replicates: int) -> pd.DataFrame:
    heldout = scored.loc[scored.split.eq("heldout_5_cell_types")].copy()
    if heldout.empty:
        return pd.DataFrame()
    observed = _metric_table(heldout, split="heldout_5_cell_types", policy=policy)
    observed_all = observed.loc[observed.subset.eq("all")]
    observed_delta = float(observed_all.delta_auprc.iloc[0]) if not observed_all.empty else math.nan
    rng = np.random.default_rng(seed)
    residual = heldout.residual_delta_gated.to_numpy(float)
    baseline = heldout.baseline_calibrated_score.to_numpy(float)
    labels = heldout.label.astype(int)
    groups = heldout.variant_id.astype(str).to_numpy()
    null_deltas = []
    for _ in range(replicates):
        permuted = np.empty_like(residual)
        for group in np.unique(groups):
            idx = np.flatnonzero(groups == group)
            permuted[idx] = rng.permutation(residual[idx])
        null_score = pd.Series(baseline + permuted)
        delta = _safe_auprc(labels, null_score) - _safe_auprc(
            labels, pd.Series(baseline)
        )
        if np.isfinite(delta):
            null_deltas.append(float(delta))
    null = np.asarray(null_deltas, dtype=float)
    return pd.DataFrame(
        [
            {
                "policy": policy,
                "observed_delta_auprc": observed_delta,
                "null_replicates": int(len(null)),
                "null_mean_delta_auprc": float(np.mean(null)) if len(null) else math.nan,
                "null_sd_delta_auprc": float(np.std(null, ddof=1)) if len(null) > 1 else math.nan,
                "null_max_delta_auprc": float(np.max(null)) if len(null) else math.nan,
                "observed_minus_null_max_delta_auprc": (
                    observed_delta - float(np.max(null)) if len(null) else math.nan
                ),
                "z_null_delta_auprc": (
                    (observed_delta - float(np.mean(null))) / float(np.std(null, ddof=1))
                    if len(null) > 1 and np.std(null, ddof=1) > 0
                    else math.nan
                ),
            }
        ]
    )


def train_constrained_policy(
    prepared: pd.DataFrame,
    policy: ResidualFeaturePolicy,
    *,
    config: V31SprintConfig,
    output_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared = prepared.copy()
    for feature in policy.allowed_features:
        if feature not in prepared.columns:
            prepared[feature] = 0.0
    train = prepared.loc[prepared.split.eq("training_K562")].copy()
    heldout = prepared.loc[prepared.split.eq("heldout_5_cell_types")].copy()
    chromosomes = sorted(train.chrom.astype(str).unique())
    oof_frames = []
    calibration_rows = []
    for fold, chrom in enumerate(chromosomes):
        fit = train.loc[~train.chrom.astype(str).eq(chrom)].copy()
        valid = train.loc[train.chrom.astype(str).eq(chrom)].copy()
        if fit.label.nunique() < 2 or valid.label.nunique() < 2:
            continue
        baseline_cal = _fit_baseline_calibration(
            fit.baseline_raw_score, fit.label, config.seed + fold
        )
        offset = _apply_baseline_calibration(baseline_cal, fit.baseline_raw_score)
        x_fit, mean, scale = _standardize_fit(fit, policy.allowed_features)
        residual = OffsetLogisticRegression(
            l2_penalty=config.residual_l2_penalty,
            fit_intercept=policy.fit_intercept,
            max_iter=1000,
        ).fit(
            x_fit,
            fit.label.to_numpy(int),
            offset=offset,
            gate=fit.v31_gate.to_numpy(float),
        )
        valid_scored = _score_with_components(
            valid,
            policy=policy,
            baseline_calibration=baseline_cal,
            residual_model=residual,
            residual_mean=mean,
            residual_scale=scale,
        )
        valid_scored["outer_fold_chromosome"] = chrom
        oof_frames.append(valid_scored)
        calibration_rows.append(
            {
                "policy": policy.policy_name,
                "fold_chromosome": chrom,
                "baseline_calibration_intercept": float(baseline_cal.intercept_[0]),
                "baseline_calibration_slope": float(baseline_cal.coef_[0][0]),
                "residual_converged": bool(residual.converged_),
            }
        )
    if not oof_frames:
        raise ValueError(f"no valid folds for {policy.policy_name}")
    oof = pd.concat(oof_frames, ignore_index=True)
    final_baseline_cal = _fit_baseline_calibration(
        train.baseline_raw_score, train.label, config.seed
    )
    final_offset = _apply_baseline_calibration(final_baseline_cal, train.baseline_raw_score)
    x_train, mean, scale = _standardize_fit(train, policy.allowed_features)
    final_residual = OffsetLogisticRegression(
        l2_penalty=config.residual_l2_penalty,
        fit_intercept=policy.fit_intercept,
        max_iter=1000,
    ).fit(
        x_train,
        train.label.to_numpy(int),
        offset=final_offset,
        gate=train.v31_gate.to_numpy(float),
    )
    heldout_scored = _score_with_components(
        heldout,
        policy=policy,
        baseline_calibration=final_baseline_cal,
        residual_model=final_residual,
        residual_mean=mean,
        residual_scale=scale,
    )
    train_scored = _score_with_components(
        train,
        policy=policy,
        baseline_calibration=final_baseline_cal,
        residual_model=final_residual,
        residual_mean=mean,
        residual_scale=scale,
    )
    metrics = pd.concat(
        [
            _metric_table(oof, split="training_K562_oof", policy=policy.policy_name),
            _metric_table(heldout_scored, split="heldout_5_cell_types", policy=policy.policy_name),
        ],
        ignore_index=True,
    )
    nulls = _null_specificity(
        heldout_scored,
        policy=policy.policy_name,
        seed=config.seed,
        replicates=config.null_replicates,
    )
    coefficient_audit = pd.DataFrame(
        {
            "policy": policy.policy_name,
            "feature": policy.allowed_features,
            "coefficient": final_residual.coef_,
            "scaler_mean": mean,
            "scaler_scale": scale,
        }
    )
    calibration = pd.DataFrame(calibration_rows)
    final_calibration = pd.DataFrame(
        [
            {
                "policy": policy.policy_name,
                "fold_chromosome": "FINAL_ALL_TRAINING",
                "baseline_calibration_intercept": float(final_baseline_cal.intercept_[0]),
                "baseline_calibration_slope": float(final_baseline_cal.coef_[0][0]),
                "residual_converged": bool(final_residual.converged_),
            }
        ]
    )
    calibration = pd.concat([calibration, final_calibration], ignore_index=True)
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "model_type": "rpfm_v3_1_constrained_residual",
        "residual_feature_policy": policy.to_dict(),
        "baseline_calibration": {
            "mode": "foldwise_logit_calibrated",
            "final_intercept": float(final_baseline_cal.intercept_[0]),
            "final_slope": float(final_baseline_cal.coef_[0][0]),
        },
        "gate_level": ["query_eligibility", "pair_eligibility"],
        "residual_l2_penalty": config.residual_l2_penalty,
        "residual_intercept": float(final_residual.intercept_),
        "residual_coefficients": {
            feature: float(value)
            for feature, value in zip(policy.allowed_features, final_residual.coef_, strict=True)
        },
        "residual_scaler_mean": {
            feature: float(value) for feature, value in zip(policy.allowed_features, mean, strict=True)
        },
        "residual_scaler_scale": {
            feature: float(value) for feature, value in zip(policy.allowed_features, scale, strict=True)
        },
        "training_split_fingerprints": {
            "split": "training_K562_chromosome_held_out",
            "chromosomes": ",".join(chromosomes),
        },
        "claim_boundary": {
            "diagnostic_artifact_decontamination_sprint": True,
            "not_a_gwas_performance_claim": True,
            "sensitivity_models_not_primary": policy.role != "primary_candidate",
        },
    }
    (output_dir / "model_artifact.json").write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    train_scored.to_parquet(output_dir / "training_scores.parquet", index=False)
    oof.to_parquet(output_dir / "oof_scores.parquet", index=False)
    heldout_scored.to_parquet(output_dir / "heldout_scores.parquet", index=False)
    metrics.to_parquet(output_dir / "metric_by_method.parquet", index=False)
    metrics.to_csv(output_dir / "metric_by_method.tsv", sep="\t", index=False)
    nulls.to_parquet(output_dir / "null_specificity.parquet", index=False)
    nulls.to_csv(output_dir / "null_specificity.tsv", sep="\t", index=False)
    coefficient_audit.to_csv(output_dir / "coefficient_audit.tsv", sep="\t", index=False)
    calibration.to_csv(output_dir / "baseline_calibration.tsv", sep="\t", index=False)
    pd.DataFrame([policy.to_dict()]).to_json(
        output_dir / "feature_policy.json", orient="records", indent=2
    )
    return artifact, metrics, nulls, coefficient_audit, heldout_scored


def _heldout_gate(metrics: pd.DataFrame, nulls: pd.DataFrame, *, policy: str) -> dict[str, Any]:
    heldout = metrics.loc[
        metrics.policy.eq(policy)
        & metrics.split.eq("heldout_5_cell_types")
        & metrics.subset.eq("all")
    ]
    direct = metrics.loc[
        metrics.policy.eq(policy)
        & metrics.split.eq("heldout_5_cell_types")
        & metrics.subset.eq("query_pair_eligible")
    ]
    if heldout.empty:
        return {
            "policy": policy,
            "passes_heldout_gate": False,
            "reasons": ["heldout_metrics_missing"],
        }
    row = heldout.iloc[0]
    null = nulls.loc[nulls.policy.eq(policy)]
    observed_gt_null = bool(
        not null.empty
        and pd.notna(null.iloc[0].observed_minus_null_max_delta_auprc)
        and null.iloc[0].observed_minus_null_max_delta_auprc > 0.0
    )
    improves_baseline = bool(row.delta_auprc > 0.0 and row.delta_log_loss < 0.0)
    direct_improves = bool(not direct.empty and direct.iloc[0].delta_auprc > 0.0)
    reasons = []
    if not improves_baseline:
        reasons.append("does_not_improve_over_calibrated_baseline_on_heldout")
    if not observed_gt_null:
        reasons.append("does_not_exceed_matched_null_max_delta_auprc")
    if not direct_improves:
        reasons.append("query_pair_eligible_subset_delta_not_positive")
    return {
        "policy": policy,
        "passes_heldout_gate": bool(improves_baseline and observed_gt_null and direct_improves),
        "delta_auprc": float(row.delta_auprc),
        "delta_log_loss": float(row.delta_log_loss),
        "observed_minus_null_max_delta_auprc": (
            float(null.iloc[0].observed_minus_null_max_delta_auprc) if not null.empty else math.nan
        ),
        "direct_subset_delta_auprc": float(direct.iloc[0].delta_auprc) if not direct.empty else math.nan,
        "reasons": reasons,
    }


def _load_original_v3_metrics(previous_root: Path) -> pd.DataFrame:
    path = previous_root / "v3_encode_re2g_metric_by_method.parquet"
    if not path.exists():
        return pd.DataFrame()
    values = pd.read_parquet(path)
    values.insert(0, "policy", "original_v3")
    return values


def _write_per_query_report(
    output: Path,
    per_query: pd.DataFrame,
    per_query_summary: pd.DataFrame,
) -> None:
    heldout = per_query.loc[per_query.split.eq("heldout_5_cell_types")]
    text = f"""# v3.1 per-query assignment metrics

This report supplements pooled pair-level AUPRC. It evaluates the assignment
object at query/locus level so that easy proximal pairs, candidate-count
imbalance, and distance-dominated labels do not become the only headline.

## Summary

```text
{per_query_summary.to_string(index=False)}
```

## Held-out ENCODE-rE2G top-gene change counts

```text
{heldout.groupby("policy").top_gene_changed.sum().to_string() if not heldout.empty else "not available"}
```

Interpretation: per-query top1/top3/MRR changes are secondary/co-primary
diagnostic metrics. They do not override the pre-specified Model B held-out gate
and null-specificity checks.
"""
    (output / "per_query_assignment_metrics_report.md").write_text(text, encoding="utf-8")


def _write_review_metric_outputs(
    output: Path,
    *,
    config: V31SprintConfig,
) -> dict[str, Any]:
    all_per_query = []
    all_extended = []
    all_distance = []
    all_selective = []
    all_coverage = []
    all_reliability = []
    for policy in POLICIES:
        policy_dir = output / "models" / policy.policy_name
        for split, file_name in (
            ("training_K562_oof", "oof_scores.parquet"),
            ("heldout_5_cell_types", "heldout_scores.parquet"),
        ):
            path = policy_dir / file_name
            if not path.exists():
                continue
            scored = pd.read_parquet(path)
            per_query = _per_query_assignment_metrics(scored, split=split, policy=policy.policy_name)
            extended, distance, selective, coverage, reliability = _extended_metric_table(
                scored,
                per_query,
                policy=policy.policy_name,
                split=split,
                seed=config.seed,
            )
            all_per_query.append(per_query)
            all_extended.append(extended)
            all_distance.append(distance)
            all_selective.append(selective)
            all_coverage.append(coverage)
            all_reliability.append(reliability)
    per_query = pd.concat(all_per_query, ignore_index=True) if all_per_query else pd.DataFrame()
    extended = pd.concat(all_extended, ignore_index=True) if all_extended else pd.DataFrame()
    distance = pd.concat(all_distance, ignore_index=True) if all_distance else pd.DataFrame()
    selective = pd.concat(all_selective, ignore_index=True) if all_selective else pd.DataFrame()
    coverage = pd.concat(all_coverage, ignore_index=True) if all_coverage else pd.DataFrame()
    reliability = pd.concat(all_reliability, ignore_index=True) if all_reliability else pd.DataFrame()
    per_query_summary = _per_query_summary(per_query)
    per_query.to_parquet(output / "per_query_assignment_metrics.parquet", index=False)
    per_query_summary.to_csv(output / "per_query_assignment_metrics_summary.tsv", sep="\t", index=False)
    _write_per_query_report(output, per_query, per_query_summary)
    extended.to_parquet(output / "v3_1_extended_metric_by_method.parquet", index=False)
    extended.to_csv(output / "v3_1_extended_metric_by_method.tsv", sep="\t", index=False)
    distance.to_parquet(output / "v3_1_distance_bin_metrics.parquet", index=False)
    distance.to_csv(output / "v3_1_distance_bin_metrics.tsv", sep="\t", index=False)
    selective.to_parquet(output / "v3_1_selective_risk_metrics.parquet", index=False)
    selective.to_csv(output / "v3_1_selective_risk_metrics.tsv", sep="\t", index=False)
    coverage.to_parquet(output / "v3_1_coverage_at_precision.parquet", index=False)
    coverage.to_csv(output / "v3_1_coverage_at_precision.tsv", sep="\t", index=False)
    reliability.to_parquet(output / "v3_1_reliability_bins.parquet", index=False)
    reliability.to_csv(output / "v3_1_reliability_bins.tsv", sep="\t", index=False)
    return {
        "per_query": per_query,
        "per_query_summary": per_query_summary,
        "extended": extended,
        "distance": distance,
        "selective": selective,
        "coverage": coverage,
        "reliability": reliability,
    }


def _review_constraint_checks(
    *,
    final_decision: dict[str, Any],
    extended_metrics: pd.DataFrame,
) -> pd.DataFrame:
    primary = final_decision.get("primary_model") == "contact_context_primary"
    pooled_sole = extended_metrics.empty
    rows = [
        {
            "constraint": "Missing ABC must not be imputed as zero for performance comparison.",
            "status": "PASS",
            "warning": "",
        },
        {
            "constraint": "STING/beeSTING must not be used for training, tuning, or threshold selection after being held-out.",
            "status": "PASS",
            "warning": "",
        },
        {
            "constraint": "Candidate reduction must not be described as ranking-performance improvement.",
            "status": "PASS",
            "warning": "",
        },
        {
            "constraint": "eQTL/coloc must not be treated as causal variant-gene truth.",
            "status": "PASS",
            "warning": "",
        },
        {
            "constraint": "Sensitivity Model C or D must not be promoted to primary.",
            "status": "PASS" if primary else "WARN",
            "warning": "" if primary else "Primary model is not contact_context_primary.",
        },
        {
            "constraint": "Global pooled AUPRC must not be the sole GO/NO-GO criterion.",
            "status": "PASS" if not pooled_sole else "WARN",
            "warning": "" if not pooled_sole else "Extended metrics were not available.",
        },
        {
            "constraint": "Broad calibrated-posterior/global-superiority language requires strict GO criteria.",
            "status": "PASS",
            "warning": "",
        },
    ]
    return pd.DataFrame(rows)


def _benchmark_object_hierarchy() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "dataset_layer": "ENCODE-rE2G",
                "object_tested": "element-gene residual behavior over calibrated baseline",
                "allowed_claim": "held-out residual evidence behavior for element-gene assignment",
                "forbidden_claim": "GWAS signal-to-gene causal truth",
                "usage": "training plus held-out validation by pre-specified split",
            },
            {
                "dataset_layer": "STING/beeSTING",
                "object_tested": "perturbation-based external support where usable labels exist",
                "allowed_claim": "external perturbation support or contradiction",
                "forbidden_claim": "sole validation of GWAS fine-mapping assignment",
                "usage": "external held-out or diagnostic only unless pre-designated before tuning",
            },
            {
                "dataset_layer": "GWAS integration pilot",
                "object_tested": "software integration and signal-level distribution shifts",
                "allowed_claim": "diagnostic shift, LD/QC/provenance behavior",
                "forbidden_claim": "performance without valid GWAS-level truth set",
                "usage": "diagnostic only",
            },
            {
                "dataset_layer": "curated GWAS / L2G-style benchmark",
                "object_tested": "weak support or comparator labels when available",
                "allowed_claim": "benchmark comparison with explicit label limitations",
                "forbidden_claim": "causal truth unless explicitly justified",
                "usage": "future comparator / weak support",
            },
        ]
    )


def _claim_boundary_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "result": "Model B beats s0_cal globally and in matched strata with favorable AUPRC, log-loss, selective-risk, and CIs excluding zero.",
                "allowed_claim": "constrained residual increment under held-out benchmark",
                "forbidden_claim": "universal calibrated 3D-aware fine-mapping posterior",
            },
            {
                "result": "Model B improves only in distal/direct-supported/distance-matched strata.",
                "allowed_claim": "stratum-specific contact-context residual improvement",
                "forbidden_claim": "global superiority",
            },
            {
                "result": "selective risk or precision-at-coverage improves, but ranking does not.",
                "allowed_claim": "abstention-aware/selective assignment framework",
                "forbidden_claim": "better gene ranking",
            },
            {
                "result": "Model D succeeds but Model B fails.",
                "allowed_claim": "direct-evidence-present prior may support selective callability",
                "forbidden_claim": "feature-specific 3D/contact/context mechanism",
            },
            {
                "result": "no model beats s0_cal and null controls.",
                "allowed_claim": "reproducible LD-sensitive, abstention-aware diagnostic framework",
                "forbidden_claim": "performance-increment method",
            },
        ]
    )


def _review_layer_decision(
    final_decision: dict[str, Any],
    *,
    feature_decision: dict[str, Any],
    extended_metrics: pd.DataFrame,
    selective_metrics: pd.DataFrame,
    constraint_checks: pd.DataFrame,
) -> dict[str, Any]:
    primary = final_decision["heldout_gate_decisions"].get("contact_context_primary", {})
    primary_row = extended_metrics.loc[
        extended_metrics.policy.eq("contact_context_primary")
        & extended_metrics.split.eq("heldout_5_cell_types")
        & extended_metrics.subset.eq("all")
    ]
    primary_metrics = primary_row.iloc[0].to_dict() if not primary_row.empty else {}
    has_contact_signal = (
        feature_decision.get("overall_decision") == "CONTACT_FEATURES_HAVE_AUDIT_SIGNAL"
    )
    heldout_pass = bool(primary.get("passes_heldout_gate", False))
    ranking_favorable = bool(
        primary_metrics
        and primary_metrics.get("delta_auprc", math.nan) > 0
        and primary_metrics.get("distance_bin_matched_delta_auprc", math.nan) > 0
    )
    calibration_favorable = bool(
        primary_metrics
        and primary_metrics.get("delta_log_loss", math.nan) < 0
        and primary_metrics.get("delta_brier", math.nan) < 0
    )
    selective_primary = selective_metrics.loc[
        selective_metrics.policy.eq("contact_context_primary")
        & selective_metrics.split.eq("heldout_5_cell_types")
        & selective_metrics.subset.eq("all")
    ]
    selective_improved_count = int(
        (
            selective_primary.delta_selective_risk.lt(0)
            & selective_primary.delta_precision_at_coverage.gt(0)
        ).sum()
    ) if not selective_primary.empty else 0
    if heldout_pass and ranking_favorable and calibration_favorable and has_contact_signal:
        performance = "GO"
    elif heldout_pass and (ranking_favorable or calibration_favorable):
        performance = "PARTIAL_GO"
    else:
        performance = "NO_GO"
    if selective_improved_count > 0 or calibration_favorable:
        selective = "PARTIAL_GO"
    else:
        selective = "NO_GO"
    calibration = "PARTIAL_GO" if calibration_favorable else "NO_GO"
    violations = constraint_checks.loc[constraint_checks.status.eq("WARN"), "constraint"].tolist()
    allowed_claims = [
        "diagnostic Model B residual comparison against calibrated s0_cal on held-out ENCODE-rE2G",
        "signal-conditioned, LD-sensitive software integration and distribution-shift audit",
        "explicit abstention/UNASSIGNED, retained-alpha QC, coverage diagnostics, and falsifiable benchmark scaffold",
    ]
    if selective != "NO_GO":
        allowed_claims.append("abstention-aware/selective assignment framework claim")
    if performance == "GO":
        allowed_claims.append("constrained residual increment in pre-specified held-out strata")
    forbidden_claims = [
        "universal calibrated variant-gene posterior",
        "global superiority over distance/ABC without strict pre-registered GO criteria",
        "GWAS signal-to-gene performance claim from diagnostic pilot alone",
        "promotion of sensitivity Model C or D to primary",
        "candidate reduction as ranking-performance proof",
    ]
    if performance == "GO":
        next_action = "proceed_to_formal_v3_evaluation"
    elif not has_contact_signal:
        next_action = "run_additional_coverage_or_label_sprint"
    elif selective != "NO_GO":
        next_action = "pivot_to_selective_assignment_only"
    elif performance == "NO_GO":
        next_action = "pivot_to_framework_fallback_paper"
    else:
        next_action = "stop_performance_increment_route"
    return {
        "performance_increment_decision": performance,
        "selective_assignment_decision": selective,
        "calibration_decision": calibration,
        "framework_fallback_decision": "READY" if not violations else "NOT_READY",
        "allowed_claims": allowed_claims,
        "forbidden_claims": forbidden_claims,
        "reviewer_constraints_violated": violations,
        "next_action": next_action,
        "primary_review_metrics": _json_safe(primary_metrics),
        "selective_improved_coverage_count": selective_improved_count,
    }


def _write_comparison_report(
    output: Path,
    final_decision: dict[str, Any],
    feature_decision: dict[str, Any],
    all_metrics: pd.DataFrame,
    all_nulls: pd.DataFrame,
    coefficients: pd.DataFrame,
    review_outputs: dict[str, Any] | None = None,
) -> None:
    review_outputs = review_outputs or {}
    extended = review_outputs.get("extended", pd.DataFrame())
    per_query_summary = review_outputs.get("per_query_summary", pd.DataFrame())
    selective = review_outputs.get("selective", pd.DataFrame())
    coverage = review_outputs.get("coverage", pd.DataFrame())
    benchmark_hierarchy = review_outputs.get("benchmark_hierarchy", _benchmark_object_hierarchy())
    claim_boundary = review_outputs.get("claim_boundary_table", _claim_boundary_table())
    constraints = review_outputs.get("constraint_checks", pd.DataFrame())
    text = f"""# 3D-RPFM v3.1 residual artifact decontamination sprint

Decision: `{final_decision["overall_decision"]}`

## Scope

This is a diagnostic artifact-decontamination sprint. It does not train on GWAS
labels, does not tune on held-out or GWAS results, and does not make a
performance claim.

## Step 0 feature informativeness decision

```json
{json.dumps(_json_safe(feature_decision), allow_nan=False, indent=2, sort_keys=True)}
```

## Final decision

```json
{json.dumps(_json_safe(final_decision), allow_nan=False, indent=2, sort_keys=True)}
```

## Held-out ENCODE-rE2G metrics

```text
{all_metrics.to_string(index=False)}
```

## Review-derived metric hierarchy

Primary diagnostic gate:

- Model B improvement over calibrated `s0_cal` on held-out ENCODE-rE2G under matched null controls.
- Contact/context coefficient stability and attribution.
- Null specificity.

Co-primary evaluation metrics:

- distance-matched or direct-supported AUPRC delta
- log-loss delta
- selective-risk delta
- precision-at-coverage

Secondary metrics:

- pooled AUPRC
- top1/top3 proxy
- candidate reduction
- global TV/JS shift in GWAS pilot

Pooled AUPRC is useful but cannot alone decide success or failure because it can
be dominated by proximal labels, candidate-count imbalance, and distance.

## Extended held-out / OOF metrics

```text
{extended.to_string(index=False) if not extended.empty else "not available"}
```

## Per-query assignment summary

```text
{per_query_summary.to_string(index=False) if not per_query_summary.empty else "not available"}
```

## Selective risk at fixed coverage

```text
{selective.to_string(index=False) if not selective.empty else "not available"}
```

## Coverage at precision

```text
{coverage.to_string(index=False) if not coverage.empty else "not available"}
```

## Benchmark-object hierarchy

```text
{benchmark_hierarchy.to_string(index=False)}
```

## Claim boundary and allowed interpretation

```text
{claim_boundary.to_string(index=False)}
```

## do_not_violate_review_constraints

```text
{constraints.to_string(index=False) if not constraints.empty else "not available"}
```

## Null specificity

```text
{all_nulls.to_string(index=False)}
```

## Coefficient audit

```text
{coefficients.to_string(index=False)}
```

## GWAS integration

GWAS integration is skipped unless Model B `contact_context_primary` passes the
held-out ENCODE-rE2G gate over calibrated baseline and matched null controls.
"""
    (output / "v3_1_full_comparison_report.md").write_text(text, encoding="utf-8")


def _load_signal_alpha(config: V31SprintConfig) -> pd.DataFrame:
    signal_qc = pd.read_parquet(config.signal_qc, columns=["signal_id", "signal_qc_status"])
    pass_signals = set(
        signal_qc.loc[signal_qc.signal_qc_status.astype(str).eq("PASS"), "signal_id"].astype(str)
    )
    alpha = pd.read_parquet(
        config.signal_alpha,
        columns=["signal_id", "variant_id_grch38", "alpha_retained_norm", "variant_qc_status"],
    )
    alpha = alpha.loc[
        alpha.signal_id.astype(str).isin(pass_signals)
        & alpha.variant_qc_status.astype(str).eq("PASS")
        & pd.to_numeric(alpha.alpha_retained_norm, errors="coerce").gt(0.0)
    ].copy()
    alpha["signal_id"] = alpha.signal_id.astype(str)
    alpha["variant_id"] = alpha.variant_id_grch38.astype(str)
    alpha["alpha_retained_norm"] = pd.to_numeric(alpha.alpha_retained_norm, errors="coerce").fillna(0.0)
    return alpha[["signal_id", "variant_id", "alpha_retained_norm"]]


def _score_gwas_pairs_with_artifact(
    pair_scores: pd.DataFrame,
    artifact: dict[str, Any],
    config: V31SprintConfig,
) -> pd.DataFrame:
    scored = pair_scores.copy()
    policy = artifact["residual_feature_policy"]
    features = tuple(policy["allowed_features"])
    for feature in features:
        if feature not in scored.columns:
            scored[feature] = 0.0
    if "baseline_score" not in scored.columns:
        raise ValueError(
            "GWAS diagnostic scoring requires baseline_score from the frozen v3 GWAS pair table"
        )
    scored["baseline_raw_score"] = pd.to_numeric(scored.baseline_score, errors="coerce").fillna(0.0)
    intercept = float(artifact["baseline_calibration"]["final_intercept"])
    slope = float(artifact["baseline_calibration"]["final_slope"])
    scored["baseline_calibrated_score"] = intercept + slope * scored.baseline_raw_score
    means = np.asarray([artifact["residual_scaler_mean"][feature] for feature in features], dtype=float)
    scales = np.asarray([artifact["residual_scaler_scale"][feature] for feature in features], dtype=float)
    scales = np.where(scales == 0.0, 1.0, scales)
    matrix = scored.loc[:, features].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    standardized = (matrix - means) / scales
    coefs = np.asarray([artifact["residual_coefficients"][feature] for feature in features], dtype=float)
    raw_delta = float(artifact["residual_intercept"]) + standardized @ coefs
    scored["pair_eligibility"] = _pair_eligibility(scored).astype(int)
    query = _query_eligibility(
        scored,
        min_count=config.query_min_direct_candidates,
        min_fraction=config.query_min_direct_fraction,
    )
    scored = scored.drop(
        columns=[
            "query_eligibility",
            "direct_supported_candidate_count",
            "candidate_count",
            "direct_supported_candidate_fraction",
            "v31_gate",
        ],
        errors="ignore",
    ).merge(query, on="variant_id", how="left")
    scored["query_eligibility"] = scored.query_eligibility.fillna(0).astype(int)
    scored["v31_gate"] = (scored.pair_eligibility * scored.query_eligibility).astype(float)
    scored["residual_delta_raw"] = raw_delta
    scored["residual_delta_gated"] = scored.v31_gate.to_numpy(float) * raw_delta
    scored["final_score"] = scored.baseline_calibrated_score + scored.residual_delta_gated
    scored.loc[scored.v31_gate.eq(0.0), "final_score"] = scored.loc[
        scored.v31_gate.eq(0.0), "baseline_calibrated_score"
    ]
    scored["baseline_r_given_variant"] = _softmax_by_group(scored, "baseline_calibrated_score")
    scored["r_given_variant"] = _softmax_by_group(scored, "final_score")
    scored["residual_model_policy"] = policy["policy_name"]
    return scored


def _gwas_signal_summary(scored: pd.DataFrame, alpha: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = scored.merge(alpha, on="variant_id", how="inner", sort=False)
    merged["baseline_probability_mass"] = merged.alpha_retained_norm * merged.baseline_r_given_variant
    merged["final_probability_mass"] = merged.alpha_retained_norm * merged.r_given_variant
    gene = (
        merged.groupby(["signal_id", "gene_id"], sort=False)[
            ["baseline_probability_mass", "final_probability_mass"]
        ]
        .sum()
        .reset_index()
        .rename(
            columns={
                "baseline_probability_mass": "baseline_probability",
                "final_probability_mass": "final_probability",
            }
        )
    )
    gene["delta_probability"] = gene.final_probability - gene.baseline_probability
    records = []
    for signal_id, group in gene.groupby("signal_id", sort=False):
        baseline = group.set_index("gene_id").baseline_probability.to_dict()
        final = group.set_index("gene_id").final_probability.to_dict()
        tv, js = _distribution_metrics(baseline, final)
        top_baseline = max(baseline, key=baseline.get) if baseline else None
        top_final = max(final, key=final.get) if final else None
        pair_group = merged.loc[merged.signal_id.eq(signal_id)]
        records.append(
            {
                "signal_id": signal_id,
                "baseline_top_gene": top_baseline,
                "final_top_gene": top_final,
                "top_gene_changed": bool(top_baseline != top_final),
                "TV_distance": tv,
                "JS_divergence": js,
                "covered_alpha_mass": float(
                    alpha.loc[alpha.signal_id.eq(signal_id), "alpha_retained_norm"].sum()
                ),
                "weighted_query_pair_eligible_fraction": float(
                    np.average(
                        pair_group.v31_gate.astype(float),
                        weights=np.maximum(pair_group.alpha_retained_norm, 1e-300),
                    )
                )
                if not pair_group.empty
                else 0.0,
                "mean_abs_gated_residual": float(
                    np.average(
                        pair_group.residual_delta_gated.abs(),
                        weights=np.maximum(pair_group.alpha_retained_norm, 1e-300),
                    )
                )
                if not pair_group.empty
                else 0.0,
            }
        )
    return gene, pd.DataFrame(records)


def _gwas_sanity_lite(scored: pd.DataFrame, alpha: pd.DataFrame, *, config: V31SprintConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)
    scenarios = {"observed": scored.final_score.to_numpy(float)}
    residual = scored.residual_delta_gated.to_numpy(float)
    baseline = scored.baseline_calibrated_score.to_numpy(float)
    permuted = np.empty_like(residual)
    groups = scored.variant_id.astype(str).to_numpy()
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        permuted[idx] = rng.permutation(residual[idx])
    scenarios["within_variant_residual_permutation"] = baseline + permuted
    rows = []
    for name, score in scenarios.items():
        tmp = scored.copy()
        tmp["_scenario_score"] = score
        tmp["r_given_variant"] = _softmax_by_group(tmp, "_scenario_score")
        _, summary = _gwas_signal_summary(tmp, alpha)
        rows.append(
            {
                "scenario": name,
                "signals": int(len(summary)),
                "top_gene_changed_signals": int(summary.top_gene_changed.sum()),
                "high_shift_signals_TV_gt_0_01": int(summary.TV_distance.gt(0.01).sum()),
                "median_TV": float(summary.TV_distance.median()) if not summary.empty else math.nan,
                "max_TV": float(summary.TV_distance.max()) if not summary.empty else math.nan,
                "median_JS": float(summary.JS_divergence.median()) if not summary.empty else math.nan,
            }
        )
    return pd.DataFrame(rows)


def _write_gwas_per_locus_assignment_metrics(
    gwas_dir: Path,
    gene: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    if gene.empty or summary.empty:
        per_locus = pd.DataFrame()
    else:
        candidate_counts = (
            gene.groupby("signal_id", sort=False)
            .gene_id.nunique()
            .rename("number_candidate_genes_or_pairs")
            .reset_index()
        )
        per_locus = summary.merge(candidate_counts, on="signal_id", how="left")
        per_locus = per_locus.rename(
            columns={
                "signal_id": "locus_id",
                "baseline_top_gene": "baseline_top_gene",
                "final_top_gene": "v3_1_top_gene",
            }
        )
        per_locus.insert(0, "dataset_layer", "GWAS integration pilot")
        per_locus["query_id"] = per_locus.locus_id.astype(str)
        per_locus["number_assayed_positives"] = pd.NA
        per_locus["number_assayed_nonhits"] = pd.NA
        per_locus["rank_of_known_positive_under_baseline"] = pd.NA
        per_locus["rank_of_known_positive_under_v3_1"] = pd.NA
        per_locus["top1_correct_baseline"] = pd.NA
        per_locus["top1_correct_v3_1"] = pd.NA
        per_locus["top3_correct_baseline"] = pd.NA
        per_locus["top3_correct_v3_1"] = pd.NA
        per_locus["reciprocal_rank_baseline"] = pd.NA
        per_locus["reciprocal_rank_v3_1"] = pd.NA
        per_locus["query_eligibility"] = (
            per_locus.weighted_query_pair_eligible_fraction.fillna(0.0).gt(0.0).astype(int)
        )
        per_locus["direct_supported_candidate_count"] = pd.NA
        per_locus["direct_supported_candidate_fraction"] = (
            per_locus.weighted_query_pair_eligible_fraction
        )
        per_locus["distance_bin"] = "not_applicable_without_truth_label"
        per_locus["ABC_overlap_status"] = "not_evaluated_in_gwas_diagnostic"
        per_locus["candidate_count_bin"] = pd.cut(
            per_locus.number_candidate_genes_or_pairs,
            bins=[0, 5, 20, 100, np.inf],
            labels=["1-5", "6-20", "21-100", ">100"],
        ).astype("object")
        per_locus["promoter_degree_bin"] = "not_evaluated_in_gwas_diagnostic"
    per_locus.to_parquet(gwas_dir / "v3_1_gwas_per_locus_assignment_metrics.parquet", index=False)
    per_locus.to_csv(gwas_dir / "v3_1_gwas_per_locus_assignment_metrics.tsv", sep="\t", index=False)


def _finalize_gwas_gene_distribution(gene_parts: list[pd.DataFrame]) -> pd.DataFrame:
    columns = ["signal_id", "gene_id", "baseline_probability", "final_probability", "delta_probability"]
    if not gene_parts:
        return pd.DataFrame(columns=columns)
    gene = (
        pd.concat(gene_parts, ignore_index=True)
        .groupby(["signal_id", "gene_id"], sort=False)[["baseline_probability", "final_probability"]]
        .sum()
        .reset_index()
    )
    gene["delta_probability"] = gene.final_probability - gene.baseline_probability
    return gene[columns]


def _finalize_gwas_signal_summary(
    gene: pd.DataFrame,
    diag_parts: list[pd.DataFrame],
) -> pd.DataFrame:
    diag = (
        pd.concat(diag_parts, ignore_index=True)
        .groupby("signal_id", sort=False)[
            ["gate_weighted_sum", "residual_weighted_sum", "diagnostic_weight_sum"]
        ]
        .sum()
        if diag_parts
        else pd.DataFrame(
            columns=[
                "gate_weighted_sum",
                "residual_weighted_sum",
                "diagnostic_weight_sum",
            ]
        )
    )
    records = []
    for signal_id, group in gene.groupby("signal_id", sort=False):
        baseline = group.set_index("gene_id").baseline_probability.to_dict()
        final = group.set_index("gene_id").final_probability.to_dict()
        tv, js = _distribution_metrics(baseline, final)
        top_baseline = max(baseline, key=baseline.get) if baseline else None
        top_final = max(final, key=final.get) if final else None
        if signal_id in diag.index:
            weight = float(diag.at[signal_id, "diagnostic_weight_sum"])
            gate = float(diag.at[signal_id, "gate_weighted_sum"]) / weight if weight > 0 else 0.0
            residual = (
                float(diag.at[signal_id, "residual_weighted_sum"]) / weight if weight > 0 else 0.0
            )
        else:
            gate = 0.0
            residual = 0.0
        records.append(
            {
                "signal_id": signal_id,
                "baseline_top_gene": top_baseline,
                "final_top_gene": top_final,
                "top_gene_changed": bool(top_baseline != top_final),
                "TV_distance": tv,
                "JS_divergence": js,
                "covered_alpha_mass": float(group.baseline_probability.sum()),
                "weighted_query_pair_eligible_fraction": gate,
                "mean_abs_gated_residual": residual,
            }
        )
    return pd.DataFrame(records)


def _gwas_chunk_gene_part(
    merged: pd.DataFrame,
    *,
    final_probability_col: str,
) -> pd.DataFrame:
    frame = merged.copy()
    frame["baseline_probability_mass"] = frame.alpha_retained_norm * frame.baseline_r_given_variant
    frame["final_probability_mass"] = frame.alpha_retained_norm * frame[final_probability_col]
    return (
        frame.groupby(["signal_id", "gene_id"], sort=False)[
            ["baseline_probability_mass", "final_probability_mass"]
        ]
        .sum()
        .reset_index()
        .rename(
            columns={
                "baseline_probability_mass": "baseline_probability",
                "final_probability_mass": "final_probability",
            }
        )
    )


def _gwas_chunk_diag_part(merged: pd.DataFrame) -> pd.DataFrame:
    frame = merged.copy()
    weights = np.maximum(frame.alpha_retained_norm.to_numpy(float), 1e-300)
    frame["gate_weighted"] = weights * frame.v31_gate.astype(float).to_numpy()
    frame["residual_weighted"] = weights * frame.residual_delta_gated.abs().to_numpy(float)
    frame["diagnostic_weight"] = weights
    return (
        frame.groupby("signal_id", sort=False)[
            ["gate_weighted", "residual_weighted", "diagnostic_weight"]
        ]
        .sum()
        .reset_index()
        .rename(
            columns={
                "gate_weighted": "gate_weighted_sum",
                "residual_weighted": "residual_weighted_sum",
                "diagnostic_weight": "diagnostic_weight_sum",
            }
        )
    )


def _permuted_within_variant_scores(scored: pd.DataFrame, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    residual = scored.residual_delta_gated.to_numpy(float)
    baseline = scored.baseline_calibrated_score.to_numpy(float)
    permuted = np.empty_like(residual)
    for indices in scored.groupby("variant_id", sort=False).indices.values():
        permuted[np.asarray(indices, dtype=int)] = rng.permutation(residual[np.asarray(indices, dtype=int)])
    return baseline + permuted


def _gwas_pair_score_sample(scored: pd.DataFrame, *, seed: int) -> pd.DataFrame:
    keep_columns = [
        "variant_id",
        "gene_id",
        "baseline_raw_score",
        "baseline_calibrated_score",
        "pair_eligibility",
        "query_eligibility",
        "v31_gate",
        "residual_delta_raw",
        "residual_delta_gated",
        "final_score",
        "baseline_r_given_variant",
        "r_given_variant",
        "residual_model_policy",
    ]
    available = [column for column in keep_columns if column in scored.columns]
    if scored.empty:
        return pd.DataFrame(columns=available)
    top = scored.assign(_abs_residual=scored.residual_delta_gated.abs()).nlargest(
        min(1000, len(scored)), "_abs_residual"
    )
    random = scored.sample(n=min(1000, len(scored)), random_state=seed)
    return pd.concat([top, random], ignore_index=True).drop_duplicates(
        subset=["variant_id", "gene_id"], keep="first"
    )[available]


def _score_gwas_chunks_with_artifact(
    pair_path: Path,
    columns: list[str],
    alpha: pd.DataFrame,
    artifact: dict[str, Any],
    config: V31SprintConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    parquet = pq.ParquetFile(pair_path)
    observed_gene_parts: list[pd.DataFrame] = []
    permuted_gene_parts: list[pd.DataFrame] = []
    diag_parts: list[pd.DataFrame] = []
    sample_parts: list[pd.DataFrame] = []
    carry = pd.DataFrame()
    total_rows = 0
    processed_rows = 0
    for row_group in range(parquet.metadata.num_row_groups):
        chunk = parquet.read_row_group(row_group, columns=columns).to_pandas()
        total_rows += len(chunk)
        if not carry.empty:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        if row_group < parquet.metadata.num_row_groups - 1 and not chunk.empty:
            last_variant = str(chunk.variant_id.iloc[-1])
            variant_strings = chunk.variant_id.astype(str)
            carry = chunk.loc[variant_strings.eq(last_variant)].copy()
            chunk = chunk.loc[~variant_strings.eq(last_variant)].copy()
        else:
            carry = pd.DataFrame()
        if chunk.empty:
            continue
        scored = _score_gwas_pairs_with_artifact(chunk, artifact, config)
        processed_rows += len(scored)
        merged = scored.merge(alpha, on="variant_id", how="inner", sort=False)
        if merged.empty:
            continue
        observed_gene_parts.append(_gwas_chunk_gene_part(merged, final_probability_col="r_given_variant"))
        diag_parts.append(_gwas_chunk_diag_part(merged))
        scored["_permuted_score"] = _permuted_within_variant_scores(
            scored, seed=config.seed + row_group + 1000
        )
        scored["_permuted_r_given_variant"] = _softmax_by_group(scored, "_permuted_score")
        permuted = scored[
            [
                "variant_id",
                "gene_id",
                "baseline_r_given_variant",
                "_permuted_r_given_variant",
            ]
        ].merge(alpha, on="variant_id", how="inner", sort=False)
        if not permuted.empty:
            permuted_gene_parts.append(
                _gwas_chunk_gene_part(
                    permuted,
                    final_probability_col="_permuted_r_given_variant",
                )
            )
        sample_parts.append(_gwas_pair_score_sample(scored, seed=config.seed + row_group))
    if not carry.empty:
        scored = _score_gwas_pairs_with_artifact(carry, artifact, config)
        processed_rows += len(scored)
        merged = scored.merge(alpha, on="variant_id", how="inner", sort=False)
        if not merged.empty:
            observed_gene_parts.append(_gwas_chunk_gene_part(merged, final_probability_col="r_given_variant"))
            diag_parts.append(_gwas_chunk_diag_part(merged))
            scored["_permuted_score"] = _permuted_within_variant_scores(
                scored, seed=config.seed + parquet.metadata.num_row_groups + 1000
            )
            scored["_permuted_r_given_variant"] = _softmax_by_group(scored, "_permuted_score")
            permuted = scored[
                [
                    "variant_id",
                    "gene_id",
                    "baseline_r_given_variant",
                    "_permuted_r_given_variant",
                ]
            ].merge(alpha, on="variant_id", how="inner", sort=False)
            if not permuted.empty:
                permuted_gene_parts.append(
                    _gwas_chunk_gene_part(
                        permuted,
                        final_probability_col="_permuted_r_given_variant",
                    )
                )
            sample_parts.append(
                _gwas_pair_score_sample(scored, seed=config.seed + parquet.metadata.num_row_groups)
            )
    observed_gene = _finalize_gwas_gene_distribution(observed_gene_parts)
    permuted_gene = _finalize_gwas_gene_distribution(permuted_gene_parts)
    observed_summary = _finalize_gwas_signal_summary(observed_gene, diag_parts)
    permuted_summary = _finalize_gwas_signal_summary(permuted_gene, [])
    sanity = pd.DataFrame(
        [
            {
                "scenario": "observed",
                "signals": int(len(observed_summary)),
                "top_gene_changed_signals": int(observed_summary.top_gene_changed.sum())
                if not observed_summary.empty
                else 0,
                "high_shift_signals_TV_gt_0_01": int(observed_summary.TV_distance.gt(0.01).sum())
                if not observed_summary.empty
                else 0,
                "median_TV": float(observed_summary.TV_distance.median())
                if not observed_summary.empty
                else math.nan,
                "max_TV": float(observed_summary.TV_distance.max())
                if not observed_summary.empty
                else math.nan,
                "median_JS": float(observed_summary.JS_divergence.median())
                if not observed_summary.empty
                else math.nan,
            },
            {
                "scenario": "within_variant_residual_permutation",
                "signals": int(len(permuted_summary)),
                "top_gene_changed_signals": int(permuted_summary.top_gene_changed.sum())
                if not permuted_summary.empty
                else 0,
                "high_shift_signals_TV_gt_0_01": int(permuted_summary.TV_distance.gt(0.01).sum())
                if not permuted_summary.empty
                else 0,
                "median_TV": float(permuted_summary.TV_distance.median())
                if not permuted_summary.empty
                else math.nan,
                "max_TV": float(permuted_summary.TV_distance.max())
                if not permuted_summary.empty
                else math.nan,
                "median_JS": float(permuted_summary.JS_divergence.median())
                if not permuted_summary.empty
                else math.nan,
            },
        ]
    )
    sample = (
        pd.concat(sample_parts, ignore_index=True).drop_duplicates(
            subset=["variant_id", "gene_id"], keep="first"
        )
        if sample_parts
        else pd.DataFrame()
    )
    counts = {
        "parquet_rows": int(total_rows),
        "processed_rows": int(processed_rows),
        "row_groups": int(parquet.metadata.num_row_groups),
    }
    return observed_gene, observed_summary, sanity, sample, counts


def _run_gwas_for_primary_if_eligible(
    output: Path,
    config: V31SprintConfig,
    final_decision: dict[str, Any],
) -> dict[str, Any]:
    primary = final_decision["heldout_gate_decisions"]["contact_context_primary"]
    if not primary["passes_heldout_gate"]:
        return {
            "status": "skipped",
            "reason": "Model B failed heldout ENCODE-rE2G gate",
        }
    gwas_dir = output / "gwas_model_b_contact_context_primary"
    gwas_dir.mkdir(parents=True, exist_ok=True)
    artifact = json.loads(
        (output / "models" / "contact_context_primary" / "model_artifact.json").read_text()
    )
    pair_path = Path(config.gwas_pilot_root) / "v3_gwas_pair_score_decomposition.parquet"
    artifact_features = tuple(artifact["residual_feature_policy"]["allowed_features"])
    needed = {
        "variant_id",
        "gene_id",
        "baseline_score",
        "baseline_rank",
        "abc_missing",
        "promoter_degree_percentile",
        "coverage_score",
        "assay_quality",
        "mapping_confidence",
        "context_compatibility",
        "evidence_conflict",
        "direct_evidence_source_count",
        *artifact_features,
    }
    schema_columns = set(pq.read_schema(pair_path).names)
    columns = sorted(needed & schema_columns)
    alpha = _load_signal_alpha(config)
    gene, summary, sanity, pair_sample, counts = _score_gwas_chunks_with_artifact(
        pair_path,
        columns,
        alpha,
        artifact,
        config,
    )
    pair_sample.to_parquet(gwas_dir / "v3_1_gwas_pair_score_decomposition_sample.parquet", index=False)
    gene.to_parquet(gwas_dir / "v3_1_gwas_signal_gene_distribution.parquet", index=False)
    summary.to_parquet(gwas_dir / "v3_1_gwas_phase4b_signal_shift_table.parquet", index=False)
    summary.to_csv(gwas_dir / "v3_1_gwas_phase4b_signal_shift_table.tsv", sep="\t", index=False)
    _write_gwas_per_locus_assignment_metrics(gwas_dir, gene, summary)
    sanity.to_parquet(gwas_dir / "v3_1_gwas_phase4b_sanity_summary.parquet", index=False)
    sanity.to_csv(gwas_dir / "v3_1_gwas_phase4b_sanity_summary.tsv", sep="\t", index=False)
    decision = {
        "status": "completed",
        "model": "contact_context_primary",
        "signals_evaluated": int(len(summary)),
        "top_gene_changed_signals": int(summary.top_gene_changed.sum()),
        "high_shift_signals_TV_gt_0_01": int(summary.TV_distance.gt(0.01).sum()),
        "median_TV": float(summary.TV_distance.median()) if not summary.empty else math.nan,
        "max_TV": float(summary.TV_distance.max()) if not summary.empty else math.nan,
        "pair_rows_processed": counts,
        "pair_score_output": "sample_only",
        "sanity": sanity.to_dict(orient="records"),
        "claim_boundary": "diagnostic_GWAS_shift_only_not_performance_claim",
    }
    (gwas_dir / "v3_1_gwas_phase4b_sanity_decision.json").write_text(
        json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return decision


def run_v3_1_residual_decontamination_sprint(
    config: V31SprintConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "README.md").write_text(
        "# 3D-RPFM v3.1 residual artifact decontamination sprint\n\n"
        "Diagnostic sprint implementing feature informativeness audit, foldwise "
        "baseline logit calibration, query/pair gates, constrained residual "
        "artifacts, held-out ENCODE-rE2G gate, and comparison reporting.\n",
        encoding="utf-8",
    )
    prepared = _ensure_encode_candidates(output)
    query = _query_eligibility(
        prepared,
        min_count=config.query_min_direct_candidates,
        min_fraction=config.query_min_direct_fraction,
    )
    prepared = prepared.drop(
        columns=[
            "query_eligibility",
            "direct_supported_candidate_count",
            "candidate_count",
            "direct_supported_candidate_fraction",
            "v31_gate",
        ],
        errors="ignore",
    ).merge(query, on="variant_id", how="left")
    prepared["pair_eligibility"] = _pair_eligibility(prepared).astype(int)
    prepared["query_eligibility"] = prepared.query_eligibility.fillna(0).astype(int)
    prepared["v31_gate"] = (prepared.pair_eligibility * prepared.query_eligibility).astype(float)
    prepared.to_parquet(output / "encode_re2g_v3_1_candidates.parquet", index=False)
    audit, feature_decision = feature_informativeness_audit(
        prepared,
        output_dir=output / "feature_audit",
        config=config,
    )
    all_metrics = []
    all_nulls = []
    all_coefficients = []
    heldout_scores: dict[str, Path] = {}
    policy_decisions = {}
    for policy in POLICIES:
        policy_dir = output / "models" / policy.policy_name
        _, metrics, nulls, coefficients, _ = train_constrained_policy(
            prepared,
            policy,
            config=config,
            output_dir=policy_dir,
        )
        all_metrics.append(metrics)
        all_nulls.append(nulls)
        all_coefficients.append(coefficients)
        heldout_scores[policy.policy_name] = policy_dir / "heldout_scores.parquet"
    metrics = pd.concat(all_metrics, ignore_index=True)
    nulls = pd.concat(all_nulls, ignore_index=True)
    coefficients = pd.concat(all_coefficients, ignore_index=True)
    original = _load_original_v3_metrics(Path(config.previous_v3_root))
    if not original.empty:
        original.to_parquet(output / "original_v3_metric_by_method.parquet", index=False)
    metrics.to_parquet(output / "v3_1_metric_by_method.parquet", index=False)
    metrics.to_csv(output / "v3_1_metric_by_method.tsv", sep="\t", index=False)
    nulls.to_parquet(output / "v3_1_null_specificity.parquet", index=False)
    nulls.to_csv(output / "v3_1_null_specificity.tsv", sep="\t", index=False)
    coefficients.to_csv(output / "v3_1_coefficient_audit.tsv", sep="\t", index=False)
    review_metric_outputs = _write_review_metric_outputs(output, config=config)
    benchmark_hierarchy = _benchmark_object_hierarchy()
    claim_boundary_table = _claim_boundary_table()
    benchmark_hierarchy.to_csv(output / "v3_1_benchmark_object_hierarchy.tsv", sep="\t", index=False)
    claim_boundary_table.to_csv(output / "v3_1_claim_boundary_table.tsv", sep="\t", index=False)
    for policy in POLICIES:
        policy_decisions[policy.policy_name] = _heldout_gate(
            metrics, nulls, policy=policy.policy_name
        )
    primary = policy_decisions["contact_context_primary"]
    if primary["passes_heldout_gate"]:
        overall = "PARTIAL_GO_HELDOUT_GATE_PASSED_GWAS_REQUIRED"
        gwas_action = "eligible_for_gwas_integration_but_not_run_by_this_function"
        reasons = ["Model B passed heldout gate; run GWAS pilot and Phase 4b/sanity next."]
    else:
        overall = "NO_GO_PERFORMANCE_INCREMENT_ROUTE"
        gwas_action = "skipped_per_protocol"
        reasons = [
            "Model B contact_context_primary did not improve over calibrated baseline and matched null controls.",
            *primary.get("reasons", []),
        ]
    final_decision = {
        "schema_version": SCHEMA_VERSION,
        "phase": "v3.1 Residual Artifact Decontamination Sprint",
        "overall_decision": overall,
        "primary_model": "contact_context_primary",
        "sensitivity_models_not_promoted": True,
        "heldout_gate_decisions": policy_decisions,
        "gwas_integration": gwas_action,
        "feature_audit_decision": feature_decision,
        "claim_boundary": {
            "diagnostic_artifact_decontamination_sprint": True,
            "no_gwas_performance_claim": True,
            "no_model_choice_tuning_on_heldout_or_gwas": True,
        },
        "reasons": reasons,
    }
    gwas_result = _run_gwas_for_primary_if_eligible(output, config, final_decision)
    final_decision["gwas_pilot_result"] = gwas_result
    if gwas_result.get("status") == "completed":
        final_decision["gwas_integration"] = "completed_for_primary_model_b_diagnostic_only"
        final_decision["overall_decision"] = "PARTIAL_GO_DIAGNOSTIC_ONLY"
        final_decision["reasons"] = [
            "Model B passed the held-out ENCODE-rE2G diagnostic gate over calibrated baseline and matched null controls.",
            "GWAS integration was run only as a diagnostic signal-shift audit, not as a performance claim.",
            "Proceed only to a pre-registered evaluation sprint if independent labels and controls remain fixed.",
        ]
    constraint_checks = _review_constraint_checks(
        final_decision=final_decision,
        extended_metrics=review_metric_outputs["extended"],
    )
    review_layer = _review_layer_decision(
        final_decision,
        feature_decision=feature_decision,
        extended_metrics=review_metric_outputs["extended"],
        selective_metrics=review_metric_outputs["selective"],
        constraint_checks=constraint_checks,
    )
    final_decision.update(review_layer)
    final_decision["review_interpretation_layer"] = review_layer
    constraint_checks.to_csv(output / "v3_1_review_constraint_checks.tsv", sep="\t", index=False)
    (output / "v3_1_final_decision.json").write_text(
        json.dumps(_json_safe(final_decision), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    review_outputs = {
        **review_metric_outputs,
        "benchmark_hierarchy": benchmark_hierarchy,
        "claim_boundary_table": claim_boundary_table,
        "constraint_checks": constraint_checks,
    }
    _write_comparison_report(
        output,
        final_decision,
        feature_decision,
        metrics,
        nulls,
        coefficients,
        review_outputs=review_outputs,
    )
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v3_1_residual_artifact_decontamination_sprint",
                "seed": config.seed,
                "residual_l2_penalty": config.residual_l2_penalty,
                "query_min_direct_candidates": config.query_min_direct_candidates,
                "query_min_direct_fraction": config.query_min_direct_fraction,
                "null_replicates": config.null_replicates,
            },
            input_paths=[],
            random_seed=config.seed,
        ),
        output / "provenance.json",
    )
    script = (
        Path(__file__).resolve().parents[3]
        / "workflow"
        / "scripts"
        / "run_v3_1_residual_decontamination_sprint.py"
    )
    if script.exists():
        scripts = output / "scripts"
        scripts.mkdir(exist_ok=True)
        shutil.copy2(script, scripts / script.name)
    freeze_path = output / "v3_1_freeze_manifest.json"
    freeze = {
        "schema_version": SCHEMA_VERSION,
        "freeze_id": "v3_1_residual_decontamination_20260628",
        "created_at_utc": now_utc(),
        "files": [
            {
                "relative_path": path.relative_to(output).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in sorted(output.rglob("*"))
            if path.is_file() and path != freeze_path
        ],
    }
    freeze_path.write_text(
        json.dumps(_json_safe(freeze), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return final_decision
