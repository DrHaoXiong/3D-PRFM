from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from rpfm.domain.v3_1 import (
    _add_review_bins,
    _json_safe,
    _pearson,
    _safe_auprc,
    _safe_brier,
    _safe_log_loss,
    _sigmoid,
    now_utc,
)
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_2_identifiability_rescue_20260628"
)
DEFAULT_V3_1_ROOT = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628"
)
SCHEMA_VERSION = "3.2.0"

CONTACT_FEATURES = ("contact_log1p", "pchic_score", "hic_score", "hichip_score")
BROAD_DIRECT_FEATURES = (
    *CONTACT_FEATURES,
    "ccre_gene_link",
    "enhancer_gene_link",
    "enhancer_activity_log1p",
)
PRIMARY_CANDIDATE_FEATURES = (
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
)
ARTIFACT_ONLY_FEATURES = (
    "coverage_score",
    "assay_quality",
    "mapping_confidence",
    "context_compatibility",
    "promoter_degree_percentile",
    "evidence_conflict",
    "direct_evidence_source_count",
    "evidence_agreement",
)
DECISION_STATES = (
    "GO",
    "PARTIAL_GO",
    "NO_GO",
    "UNDERPOWERED",
    "COVERAGE_FAILED",
    "OBJECT_MISMATCH",
    "NOT_IDENTIFIABLE",
)
AUDIT_MODE_DEFAULTS = {
    "quick": {"null_replicates": 3, "bootstrap_replicates": 5},
    "standard": {"null_replicates": 20, "bootstrap_replicates": 50},
    "final": {"null_replicates": 100, "bootstrap_replicates": 500},
    "custom": {},
}


@dataclass(frozen=True)
class V32IdentifiabilityConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v3_1_root: Path = DEFAULT_V3_1_ROOT
    rescued_contact_pairs: Path | None = None
    seed: int = 20260628
    null_replicates: int = 20
    bootstrap_replicates: int = 100
    min_contact_supported_positives: int = 50
    min_contact_supported_nonhits: int = 200
    min_direct_supported_query_fraction: float = 0.05
    min_distal_contact_supported_positives: int = 20
    min_primary_positive_count: int = 100
    max_delta_auprc_ci_width: float = 0.05
    collinearity_threshold: float = 0.90
    min_feature_nonzero_rate: float = 0.01
    run_formal_evaluation: bool = False
    audit_mode: str = "custom"


def _resolve_audit_mode_config(config: V32IdentifiabilityConfig) -> V32IdentifiabilityConfig:
    mode = str(config.audit_mode)
    if mode not in AUDIT_MODE_DEFAULTS:
        raise ValueError(f"unsupported V3.2 audit_mode: {mode}")
    defaults = AUDIT_MODE_DEFAULTS[mode]
    if not defaults:
        return config
    return replace(
        config,
        null_replicates=int(defaults["null_replicates"]),
        bootstrap_replicates=int(defaults["bootstrap_replicates"]),
    )


def _read_required_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"required V3.2 input is missing: {path}")
    return pd.read_parquet(path)


def _load_candidates(config: V32IdentifiabilityConfig) -> pd.DataFrame:
    candidates = _read_required_parquet(config.v3_1_root / "encode_re2g_v3_1_candidates.parquet")
    candidates = _normalize_candidate_frame(candidates)
    candidates = _apply_rescued_contact_pairs(candidates, config.rescued_contact_pairs)
    return candidates


def _load_model_b_scores(config: V32IdentifiabilityConfig) -> pd.DataFrame:
    model_dir = config.v3_1_root / "models" / "contact_context_primary"
    frames = []
    for split, filename in (
        ("training_K562_oof", "oof_scores.parquet"),
        ("heldout_5_cell_types", "heldout_scores.parquet"),
    ):
        path = model_dir / filename
        if path.exists():
            frame = pd.read_parquet(path)
            frame["v3_2_score_source_split"] = split
            frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"no Model B score files found under {model_dir}")
    scores = _normalize_candidate_frame(pd.concat(frames, ignore_index=True))
    return _apply_rescued_contact_pairs(scores, config.rescued_contact_pairs)


def _normalize_candidate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["query_id"] = out.get("query_id", out.get("variant_id", "")).astype(str)
    out["variant_id"] = out.get("variant_id", out.query_id).astype(str)
    out["element_id"] = out.get("element_id", out.variant_id).astype(str)
    out["gene_id"] = out.get("gene_id", "").astype(str)
    out["gene_symbol"] = out.get("gene_symbol", out.get("hgnc_symbol", "")).astype(str)
    out["context_id"] = out.get("context_id", out.get("cell_type", "unknown_context")).astype(str)
    out["dataset"] = out.get("dataset", "unknown_dataset").astype(str)
    out["split"] = out.get("split", "unknown_split").astype(str)
    out["label"] = pd.to_numeric(out.get("label", 0), errors="coerce").fillna(0).astype(int)
    if "label_status" not in out.columns:
        out["label_status"] = np.where(out.label.eq(1), "positive", "assayed_nonhit")
    out["label_status"] = out.label_status.astype(str).replace({"negative": "assayed_nonhit"})
    for feature in set(CONTACT_FEATURES) | set(BROAD_DIRECT_FEATURES) | set(PRIMARY_CANDIDATE_FEATURES):
        if feature not in out.columns:
            out[feature] = 0.0
        out[feature] = pd.to_numeric(out[feature], errors="coerce").fillna(0.0)
    if "abc_missing" not in out.columns:
        out["abc_missing"] = pd.to_numeric(out.get("ABC", np.nan), errors="coerce").isna().astype(float)
    out["abc_missing"] = pd.to_numeric(out.abc_missing, errors="coerce").fillna(1.0)
    if "abc_score" not in out.columns:
        out["abc_score"] = pd.to_numeric(out.get("ABC", 0.0), errors="coerce").fillna(0.0)
    out["abc_score"] = pd.to_numeric(out.abc_score, errors="coerce").fillna(0.0)
    if "baseline_calibrated_score" not in out.columns:
        out["baseline_calibrated_score"] = pd.to_numeric(
            out.get("baseline_raw_score", out.get("baseline_score", 0.0)),
            errors="coerce",
        ).fillna(0.0)
    if "final_score" not in out.columns:
        out["final_score"] = out.baseline_calibrated_score
    out["baseline_calibrated_score"] = pd.to_numeric(
        out.baseline_calibrated_score, errors="coerce"
    ).fillna(0.0)
    out["final_score"] = pd.to_numeric(out.final_score, errors="coerce").fillna(
        out.baseline_calibrated_score
    )
    out["contact_evidence_nonzero"] = out.loc[:, CONTACT_FEATURES].gt(0.0).any(axis=1)
    out["broad_direct_evidence_nonzero"] = out.loc[:, BROAD_DIRECT_FEATURES].gt(0.0).any(axis=1)
    out["distance_bin"] = _add_review_bins(out).distance_bin.astype(str)
    out["is_distal"] = ~out.distance_bin.isin(["0-2kb", "2-10kb"])
    return out


def _apply_rescued_contact_pairs(frame: pd.DataFrame, path: Path | None) -> pd.DataFrame:
    if path is None or not Path(path).exists():
        return frame
    rescued = pd.read_parquet(path)
    if rescued.empty:
        return frame
    summary = (
        rescued.groupby(["variant_id", "gene_id"], sort=False)
        .agg(
            rescued_contact_loop_count=("loop_count", "sum"),
            rescued_contact_score_sum=("loop_score_sum", "sum"),
            rescued_contact_score_max=("loop_score_max", "max"),
            rescued_contact_sources=("resource_id", lambda x: ";".join(sorted(set(map(str, x))))),
        )
        .reset_index()
    )
    out = frame.drop(
        columns=[
            "rescued_contact_loop_count",
            "rescued_contact_score_sum",
            "rescued_contact_score_max",
            "rescued_contact_sources",
        ],
        errors="ignore",
    ).merge(summary, on=["variant_id", "gene_id"], how="left")
    out["rescued_contact_loop_count"] = pd.to_numeric(
        out.rescued_contact_loop_count, errors="coerce"
    ).fillna(0.0)
    out["rescued_contact_score_sum"] = pd.to_numeric(
        out.rescued_contact_score_sum, errors="coerce"
    ).fillna(0.0)
    out["rescued_contact_score_max"] = pd.to_numeric(
        out.rescued_contact_score_max, errors="coerce"
    ).fillna(0.0)
    out["rescued_contact_sources"] = out.rescued_contact_sources.fillna("")
    rescued_log1p = np.log1p(out.rescued_contact_score_sum.clip(lower=0.0))
    out["contact_log1p"] = np.maximum(
        pd.to_numeric(out.get("contact_log1p", 0.0), errors="coerce").fillna(0.0),
        rescued_log1p,
    )
    out["contact_evidence_nonzero"] = out.loc[:, CONTACT_FEATURES].gt(0.0).any(axis=1)
    out["broad_direct_evidence_nonzero"] = out.loc[:, BROAD_DIRECT_FEATURES].gt(0.0).any(axis=1)
    return out


def _resource_manifest(config: V32IdentifiabilityConfig) -> pd.DataFrame:
    paths = [
        config.v3_1_root / "v3_1_final_decision.json",
        config.v3_1_root / "encode_re2g_v3_1_candidates.parquet",
        config.v3_1_root / "models" / "contact_context_primary" / "oof_scores.parquet",
        config.v3_1_root / "models" / "contact_context_primary" / "heldout_scores.parquet",
        config.v3_1_root / "v3_1_extended_metric_by_method.parquet",
        config.v3_1_root / "gwas_model_b_contact_context_primary" / "v3_1_gwas_phase4b_signal_shift_table.parquet",
    ]
    rows = []
    for path in paths:
        rows.append(
            {
                "resource": path.name,
                "path": str(path),
                "exists": bool(path.exists()),
                "bytes": int(path.stat().st_size) if path.exists() else 0,
                "sha256": sha256_file(path) if path.exists() else "",
                "role": "v3_1_frozen_input",
            }
        )
    return pd.DataFrame(rows)


def _label_registry(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    registry = pd.DataFrame(
        {
            "query_id": candidates.query_id,
            "element_id": candidates.element_id,
            "region_id": candidates.element_id,
            "variant_id": candidates.variant_id,
            "gene_id": candidates.gene_id,
            "gene_symbol": candidates.gene_symbol,
            "context_id": candidates.context_id,
            "label_status": candidates.label_status,
            "evidence_level": "element_gene",
            "assay_batch": candidates.get("split", "unknown_batch").astype(str),
            "heldout_status": np.where(
                candidates.split.astype(str).str.contains("heldout", case=False, na=False),
                "heldout",
                "training_or_oof",
            ),
            "coordinate_build": "GRCh38_or_source_reported",
            "mapping_status": "source_harmonized",
            "reason_codes": "",
        }
    )
    allowed_labels = {"positive", "assayed_nonhit", "masked_unassayed", "ambiguous", "unusable"}
    registry.loc[~registry.label_status.isin(allowed_labels), "label_status"] = "ambiguous"
    nonhit = (
        registry.loc[registry.label_status.eq("assayed_nonhit")]
        .groupby(["context_id", "heldout_status"], sort=False)
        .size()
        .rename("assayed_nonhit_count")
        .reset_index()
    )
    ambiguous = registry.loc[registry.label_status.isin(["ambiguous", "unusable"])].copy()
    heldout = (
        registry.groupby(["context_id", "heldout_status"], sort=False)
        .size()
        .rename("pair_count")
        .reset_index()
    )
    heldout = pd.concat(
        [
            heldout,
            pd.DataFrame(
                [
                    {
                        "context_id": "STING/beeSTING",
                        "heldout_status": "external_heldout_not_used_for_training_or_tuning",
                        "pair_count": 0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    return registry, nonhit, ambiguous, heldout


def _coverage_audit(candidates: pd.DataFrame, config: V32IdentifiabilityConfig) -> pd.DataFrame:
    rows = []
    for keys, group in candidates.groupby(["dataset", "context_id", "label_status", "distance_bin"], sort=False):
        dataset, context, label_status, distance_bin = keys
        positive = group.label.eq(1)
        nonhit = group.label_status.eq("assayed_nonhit")
        contact = group.contact_evidence_nonzero
        query_summary = group.groupby("query_id", sort=False).agg(
            any_contact=("contact_evidence_nonzero", "any"),
            any_broad_direct=("broad_direct_evidence_nonzero", "any"),
        )
        contact_pos = int((positive & contact).sum())
        contact_nonhit = int((nonhit & contact).sum())
        distal_contact_pos = int((positive & contact & group.is_distal).sum())
        row_failures = []
        if contact_pos < config.min_contact_supported_positives:
            row_failures.append("contact_supported_positives_below_threshold")
        if contact_nonhit < config.min_contact_supported_nonhits:
            row_failures.append("contact_supported_nonhits_below_threshold")
        direct_query_fraction = float(query_summary.any_contact.mean()) if not query_summary.empty else 0.0
        if direct_query_fraction < config.min_direct_supported_query_fraction:
            row_failures.append("contact_supported_query_fraction_below_threshold")
        if distal_contact_pos < config.min_distal_contact_supported_positives:
            row_failures.append("distal_contact_supported_positives_below_threshold")
        if contact_pos == 0 or contact_nonhit == 0:
            row_failures.append("contact_absent_from_positive_or_nonhit_class")
        rows.append(
            {
                "dataset": dataset,
                "context_id": context,
                "label_status": label_status,
                "distance_bin": distance_bin,
                "query_count": int(group.query_id.nunique()),
                "pair_count": int(len(group)),
                "positive_pair_count": int(positive.sum()),
                "assayed_nonhit_pair_count": int(nonhit.sum()),
                "contact_nonzero_pair_fraction": float(contact.mean()) if len(group) else 0.0,
                "contact_nonzero_positive_fraction": float(contact.loc[positive].mean()) if positive.any() else 0.0,
                "contact_nonzero_nonhit_fraction": float(contact.loc[nonhit].mean()) if nonhit.any() else 0.0,
                "direct_supported_query_fraction": direct_query_fraction,
                "broad_direct_supported_query_fraction": float(query_summary.any_broad_direct.mean())
                if not query_summary.empty
                else 0.0,
                "distal_direct_supported_positive_count": distal_contact_pos,
                "abc_missing_contact_covered_positive_count": int(
                    (positive & contact & group.abc_missing.gt(0.0)).sum()
                ),
                "multi_gene_direct_supported_query_count": int(
                    group.loc[contact].groupby("query_id").gene_id.nunique().gt(1).sum()
                ),
                "coverage_pass": not row_failures,
                "failure_reason": ";".join(row_failures),
            }
        )
    return pd.DataFrame(rows)


def _abc_coverage_audit(candidates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in candidates.groupby(["dataset", "context_id", "label_status"], sort=False):
        dataset, context, label_status = keys
        positive = group.label.eq(1)
        nonhit = group.label_status.eq("assayed_nonhit")
        abc_available = group.abc_missing.le(0.0)
        abc_positive = abc_available & group.abc_score.gt(0.0)
        rows.append(
            {
                "dataset": dataset,
                "context_id": context,
                "label_status": label_status,
                "pair_count": int(len(group)),
                "query_count": int(group.query_id.nunique()),
                "abc_available_pair_fraction": float(abc_available.mean()) if len(group) else 0.0,
                "abc_positive_pair_fraction": float(abc_positive.mean()) if len(group) else 0.0,
                "abc_available_positive_fraction": float(abc_available.loc[positive].mean()) if positive.any() else 0.0,
                "abc_available_nonhit_fraction": float(abc_available.loc[nonhit].mean()) if nonhit.any() else 0.0,
                "abc_overlap_status": "EVALUABLE" if int(abc_available.sum()) >= 100 else "LOW_OVERLAP_NOT_EVALUABLE",
            }
        )
    return pd.DataFrame(rows)


def _label_denominator_audit(registry: pd.DataFrame) -> pd.DataFrame:
    return (
        registry.groupby(["context_id", "heldout_status", "label_status"], sort=False)
        .agg(pair_count=("gene_id", "size"), query_count=("query_id", "nunique"))
        .reset_index()
    )


def _as_numeric_series(values: pd.Series | np.ndarray | list[float]) -> pd.Series:
    return pd.to_numeric(pd.Series(values), errors="coerce")


def _fit_logistic_delta(
    labels: pd.Series | np.ndarray,
    baseline: pd.Series | np.ndarray,
    feature: pd.Series | np.ndarray,
) -> tuple[float, float, float]:
    label_series = pd.Series(labels).astype(int).reset_index(drop=True)
    y = label_series.to_numpy()
    baseline_series = _as_numeric_series(baseline).fillna(0.0).reset_index(drop=True)
    feature_series = _as_numeric_series(feature).fillna(0.0).reset_index(drop=True)
    base = baseline_series.to_numpy(float)
    feat = feature_series.to_numpy(float)
    if len(np.unique(y)) < 2:
        return math.nan, math.nan, math.nan
    scale = np.std(feat)
    if scale > 0:
        feat = (feat - np.mean(feat)) / scale
    x = np.column_stack([base, feat])
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000, random_state=20260628)
    model.fit(x, y)
    final_logit = model.decision_function(x)
    return (
        _safe_auprc(label_series, pd.Series(final_logit)) - _safe_auprc(label_series, baseline_series),
        _safe_log_loss(label_series, pd.Series(final_logit)) - _safe_log_loss(label_series, baseline_series),
        _safe_brier(label_series, pd.Series(final_logit)) - _safe_brier(label_series, baseline_series),
    )


def _distance_bin_matched_delta(frame: pd.DataFrame, feature: str) -> float:
    deltas = []
    for _, group in frame.groupby("distance_bin", sort=False):
        if group.label.nunique() < 2:
            continue
        delta, _, _ = _fit_logistic_delta(group.label, group.baseline_calibrated_score, group[feature])
        if np.isfinite(delta):
            deltas.append(delta)
    return float(np.mean(deltas)) if deltas else math.nan


def _max_abs_finite(values: list[float]) -> float:
    array = np.asarray(values, dtype=float)
    finite = np.abs(array[np.isfinite(array)])
    return float(finite.max()) if finite.size else math.nan


def _matched_null_max_delta(
    frame: pd.DataFrame,
    feature: str,
    *,
    seed: int,
    replicates: int,
) -> float:
    rng = np.random.default_rng(seed)
    bin_indices = [
        np.asarray(index, dtype=int)
        for _, index in frame.groupby("distance_bin", sort=False).indices.items()
    ]
    feature_values = pd.to_numeric(frame[feature], errors="coerce").fillna(0.0).to_numpy(float)
    deltas = []
    for _ in range(replicates):
        shuffled = feature_values.copy()
        for idx in bin_indices:
            shuffled[idx] = rng.permutation(shuffled[idx])
        delta, _, _ = _fit_logistic_delta(frame.label, frame.baseline_calibrated_score, shuffled)
        if np.isfinite(delta):
            deltas.append(delta)
    return float(np.max(deltas)) if deltas else math.nan


def _feature_orthogonality_audit(scores: pd.DataFrame, config: V32IdentifiabilityConfig) -> pd.DataFrame:
    frame = scores.copy()
    if "promoter_proximal" not in frame.columns:
        frame["promoter_proximal"] = 0.0
    rows = []
    residual = frame.label.astype(float) - _sigmoid(frame.baseline_calibrated_score.to_numpy(float))
    for feature in (*PRIMARY_CANDIDATE_FEATURES, *ARTIFACT_ONLY_FEATURES):
        values = pd.to_numeric(frame.get(feature, 0.0), errors="coerce").fillna(0.0)
        nonzero = float(values.ne(0.0).mean()) if len(values) else 0.0
        corr_distance = _pearson(values, frame.get("distance_log1p_abs", pd.Series(np.nan, index=frame.index)))
        corr_abc = _pearson(values, frame.get("abc_score", pd.Series(np.nan, index=frame.index)))
        corr_promoter = _pearson(values, frame.get("promoter_proximal", pd.Series(np.nan, index=frame.index)))
        residual_corr = _pearson(values, pd.Series(residual, index=frame.index))
        delta_auprc, delta_ll, delta_brier = _fit_logistic_delta(
            frame.label, frame.baseline_calibrated_score, values
        )
        matched_delta = _distance_bin_matched_delta(frame, feature)
        null_max = _matched_null_max_delta(
            frame,
            feature,
            seed=config.seed,
            replicates=config.null_replicates,
        )
        max_collinearity = _max_abs_finite([corr_distance, corr_abc, corr_promoter])
        is_artifact = feature in ARTIFACT_ONLY_FEATURES
        exclusion = []
        if nonzero < config.min_feature_nonzero_rate:
            exclusion.append("insufficient_nonzero_coverage")
        if np.isfinite(max_collinearity) and max_collinearity >= config.collinearity_threshold:
            exclusion.append("collinear_with_distance_abc_or_promoter")
        if not np.isfinite(residual_corr) or residual_corr <= 0:
            exclusion.append("no_positive_residual_association_after_s0_cal")
        if not np.isfinite(delta_auprc) or not np.isfinite(null_max) or delta_auprc <= null_max:
            exclusion.append("does_not_exceed_distance_matched_null")
        if is_artifact:
            exclusion.append("artifact_only_feature_forbidden_from_primary")
        allowed = not exclusion
        rows.append(
            {
                "feature": feature,
                "nonmissing_rate": float(pd.to_numeric(frame.get(feature, np.nan), errors="coerce").notna().mean()),
                "nonzero_rate": nonzero,
                "correlation_with_distance": corr_distance,
                "correlation_with_abc": corr_abc,
                "correlation_with_promoter_tss": corr_promoter,
                "residual_label_correlation_after_s0_cal": residual_corr,
                "distance_bin_matched_delta_auprc": matched_delta,
                "conditional_delta_auprc": delta_auprc,
                "conditional_delta_log_loss": delta_ll,
                "conditional_delta_brier": delta_brier,
                "matched_null_max_delta_auprc": null_max,
                "orthogonality_status": "PASS" if allowed else "FAIL",
                "allowed_in_primary_model_b": allowed,
                "exclusion_reason": ";".join(exclusion),
            }
        )
    return pd.DataFrame(rows)


def _query_registry(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = scores.copy()
    frame["low_baseline_confidence"] = frame.groupby("query_id", sort=False).baseline_calibrated_score.transform(
        lambda values: float(np.max(_sigmoid(values.to_numpy(float)))) < 0.5
    )
    pair_registry = frame[
        [
            "query_id",
            "variant_id",
            "element_id",
            "gene_id",
            "context_id",
            "label_status",
            "label",
            "distance_bin",
            "contact_evidence_nonzero",
            "broad_direct_evidence_nonzero",
            "abc_missing",
            "abc_score",
            "low_baseline_confidence",
        ]
    ].copy()
    pair_registry["stratum_direct_supported"] = pair_registry.contact_evidence_nonzero
    pair_registry["stratum_distal"] = ~pair_registry.distance_bin.isin(["0-2kb", "2-10kb"])
    pair_registry["stratum_promoter_proximal_excluded"] = pair_registry.stratum_distal
    pair_registry["stratum_ABC_missing_contact_covered"] = (
        pair_registry.abc_missing.gt(0.0) & pair_registry.contact_evidence_nonzero
    )
    pair_registry["stratum_low_baseline_confidence"] = pair_registry.low_baseline_confidence
    pair_registry["stratum_high_context_match"] = frame.get("context_compatibility", 0.0).astype(float).ge(0.8)
    query_registry = (
        pair_registry.groupby("query_id", sort=False)
        .agg(
            pair_count=("gene_id", "size"),
            gene_count=("gene_id", "nunique"),
            positive_pair_count=("label", "sum"),
            contact_supported_pair_count=("contact_evidence_nonzero", "sum"),
            broad_direct_supported_pair_count=("broad_direct_evidence_nonzero", "sum"),
            any_contact_supported=("contact_evidence_nonzero", "any"),
            any_distal=("stratum_distal", "any"),
            any_abc_missing_contact_covered=("stratum_ABC_missing_contact_covered", "any"),
            low_baseline_confidence=("low_baseline_confidence", "max"),
        )
        .reset_index()
    )
    query_registry["multi_gene_query"] = query_registry.gene_count.gt(1)
    query_registry["primary_evaluable"] = (
        query_registry.any_contact_supported
        & query_registry.multi_gene_query
        & query_registry.positive_pair_count.gt(0)
    )
    direct_strata = (
        pair_registry.groupby(
            [
                "distance_bin",
                "stratum_direct_supported",
                "stratum_distal",
                "stratum_ABC_missing_contact_covered",
                "stratum_low_baseline_confidence",
            ],
            sort=False,
        )
        .agg(pair_count=("gene_id", "size"), query_count=("query_id", "nunique"), positive_pair_count=("label", "sum"))
        .reset_index()
    )
    distance_sets = (
        pair_registry.groupby("distance_bin", sort=False)
        .agg(pair_count=("gene_id", "size"), query_count=("query_id", "nunique"), positive_pair_count=("label", "sum"))
        .reset_index()
    )
    distance_sets["distance_matched_set_id"] = "distance_bin:" + distance_sets.distance_bin.astype(str)
    return query_registry, pair_registry, direct_strata, distance_sets


def _safe_auprc_arrays(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores)
    y = labels[valid]
    x = scores[valid]
    if y.size == 0 or np.unique(y).size < 2:
        return math.nan
    return float(average_precision_score(y, x))


def _query_group_indices(query_ids: pd.Series) -> list[np.ndarray]:
    codes, _ = pd.factorize(query_ids.astype(str), sort=False)
    return [np.flatnonzero(codes == code) for code in range(int(codes.max()) + 1)]


def _bootstrap_delta_auprc(
    frame: pd.DataFrame,
    *,
    seed: int,
    replicates: int,
) -> tuple[float, float, float, float]:
    if frame.empty or frame.label.nunique() < 2:
        return math.nan, math.nan, math.nan, math.nan
    labels = frame.label.astype(int).to_numpy()
    final_score = pd.to_numeric(frame.final_score, errors="coerce").fillna(0.0).to_numpy(float)
    baseline_score = pd.to_numeric(
        frame.baseline_calibrated_score,
        errors="coerce",
    ).fillna(0.0).to_numpy(float)
    observed = _safe_auprc_arrays(labels, final_score) - _safe_auprc_arrays(labels, baseline_score)
    rng = np.random.default_rng(seed)
    groups = _query_group_indices(frame.query_id)
    group_count = len(groups)
    deltas = []
    for _ in range(replicates):
        sampled_groups = rng.integers(0, group_count, size=group_count)
        sample_idx = np.concatenate([groups[index] for index in sampled_groups])
        sample_labels = labels[sample_idx]
        if np.unique(sample_labels).size < 2:
            continue
        delta = _safe_auprc_arrays(sample_labels, final_score[sample_idx]) - _safe_auprc_arrays(
            sample_labels,
            baseline_score[sample_idx],
        )
        if np.isfinite(delta):
            deltas.append(delta)
    if not deltas:
        return observed, math.nan, math.nan, math.nan
    low, high = np.quantile(np.asarray(deltas), [0.025, 0.975])
    return float(observed), float(low), float(high), float(high - low)


def _power_mde_audit(scores: pd.DataFrame, config: V32IdentifiabilityConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    strata = {
        "all_heldout": scores.loc[scores.split.astype(str).str.contains("heldout", case=False, na=False)],
        "contact_supported": scores.loc[scores.contact_evidence_nonzero],
        "distal_contact_supported": scores.loc[scores.contact_evidence_nonzero & scores.is_distal],
        "primary_evaluable_contact_supported": scores.loc[
            scores.contact_evidence_nonzero & scores.label_status.isin(["positive", "assayed_nonhit"])
        ],
    }
    rows = []
    ci_rows = []
    for stratum, frame in strata.items():
        positives = int(frame.label.sum()) if not frame.empty else 0
        nonhits = int(frame.label_status.eq("assayed_nonhit").sum()) if not frame.empty else 0
        observed, low, high, width = _bootstrap_delta_auprc(
            frame,
            seed=config.seed,
            replicates=config.bootstrap_replicates,
        )
        decision = "PASS"
        reasons = []
        if positives < config.min_primary_positive_count:
            decision = "UNDERPOWERED_FOR_PERFORMANCE_CLAIM"
            reasons.append("positive_count_below_threshold")
        if np.isfinite(width) and width > config.max_delta_auprc_ci_width:
            decision = "UNDERPOWERED_FOR_PERFORMANCE_CLAIM"
            reasons.append("delta_auprc_ci_width_above_threshold")
        if stratum != "all_heldout" and positives == 0:
            decision = "COVERAGE_FAILED_NOT_IDENTIFIABLE"
            reasons.append("no_positive_pairs_in_stratum")
        rows.append(
            {
                "stratum": stratum,
                "query_count": int(frame.query_id.nunique()) if not frame.empty else 0,
                "pair_count": int(len(frame)),
                "positive_pair_count": positives,
                "assayed_nonhit_pair_count": nonhits,
                "minimum_detectable_effect_proxy": config.max_delta_auprc_ci_width,
                "power_decision": decision,
                "failure_reason": ";".join(reasons),
            }
        )
        ci_rows.append(
            {
                "stratum": stratum,
                "observed_delta_auprc": observed,
                "bootstrap_ci_low": low,
                "bootstrap_ci_high": high,
                "bootstrap_ci_width": width,
                "bootstrap_replicates": config.bootstrap_replicates,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(ci_rows)


def _negative_control_placeholder() -> pd.DataFrame:
    controls = [
        "residual_gate_permutation",
        "contact_permuted_graph",
        "cell_type_permuted_regulatory_map",
        "degree_preserving_permutation",
        "distance_bin_matched_enhancer_gene_swap",
        "source_meta_only_artifact_control",
        "assay_depth_matched_control",
    ]
    return pd.DataFrame(
        {
            "control": controls,
            "status": "planned_not_run_identifiability_phase",
            "blocks_performance_claim": True,
        }
    )


def _decision(
    coverage: pd.DataFrame,
    orthogonality: pd.DataFrame,
    label_audit: pd.DataFrame,
    power: pd.DataFrame,
    config: V32IdentifiabilityConfig,
) -> dict[str, Any]:
    aggregate_contact_pos = int(coverage.distal_direct_supported_positive_count.sum())
    aggregate_contact_nonhit = int(
        (
            coverage.contact_nonzero_nonhit_fraction
            * coverage.assayed_nonhit_pair_count
        ).round().sum()
    )
    aggregate_query_fraction = (
        float(
            np.average(
                coverage.direct_supported_query_fraction,
                weights=np.maximum(coverage.query_count, 1),
            )
        )
        if not coverage.empty
        else 0.0
    )
    coverage_failures = []
    if aggregate_contact_pos < config.min_contact_supported_positives:
        coverage_failures.append("aggregate_contact_supported_positives_below_threshold")
    if aggregate_contact_nonhit < config.min_contact_supported_nonhits:
        coverage_failures.append("aggregate_contact_supported_nonhits_below_threshold")
    if aggregate_query_fraction < config.min_direct_supported_query_fraction:
        coverage_failures.append("aggregate_contact_supported_query_fraction_below_threshold")
    allowed_features = orthogonality.loc[orthogonality.allowed_in_primary_model_b, "feature"].tolist()
    has_contact_primary_feature = any(feature in CONTACT_FEATURES for feature in allowed_features)
    supervised = label_audit.loc[label_audit.label_status.isin(["positive", "assayed_nonhit"])]
    label_pass = not supervised.empty and int(supervised.pair_count.sum()) > 0
    power_problem = power.power_decision.astype(str).str.contains("UNDERPOWERED", na=False).any()
    if coverage_failures:
        identifiability = "COVERAGE_FAILED_NOT_IDENTIFIABLE"
        performance = "COVERAGE_FAILED"
        next_action = "run_additional_coverage_or_label_sprint"
    elif not label_pass:
        identifiability = "OBJECT_MISMATCH_NOT_IDENTIFIABLE"
        performance = "OBJECT_MISMATCH"
        next_action = "run_additional_coverage_or_label_sprint"
    elif not has_contact_primary_feature:
        identifiability = "FEATURE_ORTHOGONALITY_FAILED_NOT_IDENTIFIABLE"
        performance = "NOT_IDENTIFIABLE"
        next_action = "run_additional_coverage_or_label_sprint"
    elif power_problem:
        identifiability = "UNDERPOWERED_FOR_PERFORMANCE_CLAIM"
        performance = "UNDERPOWERED"
        next_action = "run_additional_coverage_or_label_sprint"
    else:
        identifiability = "IDENTIFIABLE_FORMAL_MODEL_B_EVALUATION_REQUIRED"
        performance = "PARTIAL_GO"
        next_action = "proceed_to_formal_v3_evaluation" if config.run_formal_evaluation else "run_formal_model_b_evaluation"
    return {
        "schema_version": SCHEMA_VERSION,
        "phase": "V3.2 Identifiability Rescue Sprint",
        "audit_mode": config.audit_mode,
        "null_replicates": int(config.null_replicates),
        "bootstrap_replicates": int(config.bootstrap_replicates),
        "allowed_decision_states": list(DECISION_STATES),
        "identifiability_decision": identifiability,
        "performance_increment_decision": performance,
        "selective_assignment_decision": "PARTIAL_GO_DIAGNOSTIC_ONLY",
        "calibration_decision": "PARTIAL_GO_DIAGNOSTIC_ONLY",
        "framework_fallback_decision": "READY",
        "formal_model_b_evaluation": (
            "skipped_identifiability_gate_failed"
            if performance in {"COVERAGE_FAILED", "OBJECT_MISMATCH", "NOT_IDENTIFIABLE", "UNDERPOWERED"}
            else "eligible_but_not_run_in_audit_phase"
        ),
        "next_action": next_action,
        "coverage_failures": coverage_failures,
        "allowed_primary_model_b_features": allowed_features,
        "has_contact_primary_feature": has_contact_primary_feature,
        "label_denominator_pass": label_pass,
        "power_problem": bool(power_problem),
        "claim_boundary": {
            "no_universal_calibrated_variant_gene_posterior": True,
            "no_global_superiority_over_distance_abc": True,
            "no_gwas_performance_claim_without_truth_set": True,
            "model_b_only_primary": True,
            "models_a_c_d_sensitivity_only": True,
        },
        "allowed_claims": [
            "identifiability audit for contact/context residual evidence",
            "coverage, orthogonality, power, and label-denominator diagnostics",
            "LD-sensitive abstention-aware framework fallback if gates fail",
        ],
        "forbidden_claims": [
            "universal calibrated variant-gene posterior",
            "global superiority over distance/ABC",
            "GWAS fine-mapping performance claim without GWAS truth set",
            "promotion of sensitivity Model C or D to primary",
        ],
    }


def _write_report(output: Path, decision: dict[str, Any], tables: dict[str, pd.DataFrame]) -> None:
    text = f"""# 3D-RPFM V3.2 Identifiability Rescue Sprint

Decision: `{decision["identifiability_decision"]}`

## Interpretation

V3.2 is an identifiability audit, not a performance-claim evaluation. It asks
whether contact/context residual information is sufficiently covered, sufficiently
orthogonal to distance/ABC/promoter baseline, and sufficiently powered to justify
formal Model B evaluation.

## Final decision

```json
{json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True)}
```

## Contact / direct evidence coverage

```text
{tables["coverage"].to_string(index=False)}
```

## Feature orthogonality

```text
{tables["orthogonality"].to_string(index=False)}
```

## Power / MDE audit

```text
{tables["power"].to_string(index=False)}
```

## Negative controls

```text
{tables["negative_controls"].to_string(index=False)}
```

## Runtime profile

```text
{tables["runtime_profile"].to_string(index=False)}
```
"""
    (output / "v3_2_identifiability_report.md").write_text(text, encoding="utf-8")


def run_v3_2_identifiability_rescue(
    config: V32IdentifiabilityConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    config = _resolve_audit_mode_config(config)
    runtime_rows: list[dict[str, Any]] = []

    def mark(stage: str, func: Any) -> Any:
        start = time.perf_counter()
        result = func()
        runtime_rows.append({"stage": stage, "seconds": time.perf_counter() - start})
        return result

    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    resource_manifest = mark("resource_manifest", lambda: _resource_manifest(config))
    candidates = mark("load_candidates", lambda: _load_candidates(config))
    scores = mark("load_model_b_scores", lambda: _load_model_b_scores(config))
    registry, nonhit, ambiguous, heldout = mark("label_registry", lambda: _label_registry(candidates))
    label_audit = mark("label_denominator_audit", lambda: _label_denominator_audit(registry))
    coverage = mark("coverage_audit", lambda: _coverage_audit(candidates, config))
    abc_coverage = mark("abc_coverage_audit", lambda: _abc_coverage_audit(candidates))
    orthogonality = mark("feature_orthogonality_audit", lambda: _feature_orthogonality_audit(scores, config))
    query_registry, pair_registry, direct_strata, distance_sets = mark(
        "query_registry",
        lambda: _query_registry(scores),
    )
    power, bootstrap_ci = mark("power_mde_audit", lambda: _power_mde_audit(scores, config))
    negative_controls = mark("negative_control_placeholder", _negative_control_placeholder)
    decision = mark("decision", lambda: _decision(coverage, orthogonality, label_audit, power, config))
    runtime_profile = pd.DataFrame(runtime_rows)
    resource_manifest.to_csv(output / "v3_2_resource_manifest.tsv", sep="\t", index=False)
    coverage.to_csv(output / "v3_2_contact_coverage_audit.tsv", sep="\t", index=False)
    abc_coverage.to_csv(output / "v3_2_abc_coverage_audit.tsv", sep="\t", index=False)
    label_audit.to_csv(output / "v3_2_label_denominator_audit.tsv", sep="\t", index=False)
    orthogonality.to_csv(output / "v3_2_feature_orthogonality_audit.tsv", sep="\t", index=False)
    power.to_csv(output / "v3_2_power_mde_audit.tsv", sep="\t", index=False)
    bootstrap_ci.to_csv(output / "v3_2_bootstrap_ci_width_audit.tsv", sep="\t", index=False)
    registry.to_parquet(output / "v3_2_label_registry.parquet", index=False)
    registry.to_csv(output / "v3_2_label_registry.tsv", sep="\t", index=False)
    nonhit.to_csv(output / "v3_2_assayed_nonhit_audit.tsv", sep="\t", index=False)
    ambiguous.to_csv(output / "v3_2_ambiguous_label_audit.tsv", sep="\t", index=False)
    heldout.to_csv(output / "v3_2_heldout_status_registry.tsv", sep="\t", index=False)
    query_registry.to_csv(output / "v3_2_evaluable_query_registry.tsv", sep="\t", index=False)
    pair_registry.to_csv(output / "v3_2_evaluable_pair_registry.tsv", sep="\t", index=False)
    direct_strata.to_csv(output / "v3_2_direct_supported_strata.tsv", sep="\t", index=False)
    distance_sets.to_csv(output / "v3_2_distance_matched_sets.tsv", sep="\t", index=False)
    negative_controls.to_csv(output / "v3_2_negative_control_metrics.tsv", sep="\t", index=False)
    runtime_profile.to_csv(output / "v3_2_runtime_profile.tsv", sep="\t", index=False)
    (output / "v3_2_identifiability_decision.json").write_text(
        json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "v3_2_claim_boundary_decision.json").write_text(
        json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_report(
        output,
        decision,
        {
            "coverage": coverage,
            "orthogonality": orthogonality,
            "power": power,
            "negative_controls": negative_controls,
            "runtime_profile": runtime_profile,
        },
    )
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v3_2_identifiability_rescue",
                "v3_1_root": str(config.v3_1_root),
                "rescued_contact_pairs": str(config.rescued_contact_pairs)
                if config.rescued_contact_pairs
                else None,
                "seed": config.seed,
                "null_replicates": config.null_replicates,
                "bootstrap_replicates": config.bootstrap_replicates,
                "audit_mode": config.audit_mode,
                "run_formal_evaluation": config.run_formal_evaluation,
            },
            input_paths=[
                config.v3_1_root / "encode_re2g_v3_1_candidates.parquet",
                config.v3_1_root / "models" / "contact_context_primary" / "heldout_scores.parquet",
                config.v3_1_root / "models" / "contact_context_primary" / "oof_scores.parquet",
                *([config.rescued_contact_pairs] if config.rescued_contact_pairs else []),
            ],
            random_seed=config.seed,
        ),
        output / "provenance.json",
    )
    script = (
        Path(__file__).resolve().parents[3]
        / "workflow"
        / "scripts"
        / "run_v3_2_identifiability_rescue.py"
    )
    if script.exists():
        scripts = output / "scripts"
        scripts.mkdir(exist_ok=True)
        shutil.copy2(script, scripts / script.name)
    freeze_path = output / "v3_2_freeze_manifest.json"
    freeze = {
        "schema_version": SCHEMA_VERSION,
        "freeze_id": "v3_2_identifiability_rescue_20260628",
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
    return decision
