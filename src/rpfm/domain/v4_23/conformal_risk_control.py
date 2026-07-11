"""V4.23 conformal coverage and Learn-then-Test selective risk control.

This module implements Track A of the pre-registration in
`docs/v4_23_conformal_risk_control_preregistration_20260711.md`: a finite-sample,
distribution-free evaluation instrument for set-valued gene assignment (Mondrian
split-conformal coverage) and selective abstention (Learn-then-Test / RCPS
selective risk control), plus a matched-guarantee efficiency comparison against
the frozen distance/ABC/promoter baseline.

Two estimands are deliberately kept separate:

- *Validity* (`coverage_guarantee_validated`, `selective_risk_guarantee_validated`):
  a finite-sample guarantee that holds regardless of whether the underlying score
  is informative. This is an implementation-correctness check, not a scientific
  finding.
- *Matched-guarantee efficiency* (`matched_guarantee_efficiency_pass`): whether,
  at the same guaranteed coverage/risk level, the primary method (`V419_query_score`,
  the query-softmax residual object from V4.19) produces smaller sets or less
  abstention than the frozen baseline (`M2_s0_score`). This is the estimand that
  needs real signal and is the one Track B (task-matched denominator rescue) is
  trying to earn.

The primary method score column is deliberately `V419_query_score`, not the
pair-level `M3_residual_score` used by V4.20-V4.22: the object certified here must
match the object actually optimized for a within-query set/selective objective.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from rpfm.domain.v4_18.query_artifact_validation import build_strata
from rpfm.domain.v4_20.decomposition_gate import V420DecompositionGateConfig, read_scores
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.23.0"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_23_conformal_risk_control_20260711"
)
DEFAULT_V417_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630"
)
DEFAULT_V419_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260701"
)

BASELINE_METHOD = "M2_baseline"
PRIMARY_METHOD = "V419_query_softmax"

METHODS = {
    BASELINE_METHOD: {"score_col": "M2_s0_score", "role": "baseline"},
    PRIMARY_METHOD: {"score_col": "V419_query_score", "role": "primary"},
}

# Frozen per docs/v4_23_conformal_risk_control_preregistration_20260711.md Sec. 3.
# Do not edit without a new dated pre-registration document.
PRIMARY_STRATA = (
    "clean_external_eval",
    "strict_heldout_eval",
    "direct_supported_distal_ge_50kb",
    "abc_missing_contact_covered",
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


@dataclass(frozen=True)
class V423ConformalRiskControlConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v417_output_dir: Path = DEFAULT_V417_DIR
    v419_output_dir: Path = DEFAULT_V419_DIR
    random_seed: int = 20260711
    bootstrap_replicates: int = 500

    # Coverage guarantee (Sec. 2.1). matched_coverage_tolerance is deliberately
    # wider than the coverage grid step used by V4.20-V4.22: with per-calibration-
    # set continuous quantile thresholds (not a shared discrete grid), the
    # realized eval-split coverage of two independently calibrated methods has
    # genuine finite-sample scatter around the shared nominal target, so a very
    # tight tolerance mostly measures that scatter rather than a true coverage
    # mismatch between methods.
    target_coverage: float = 0.90
    matched_coverage_tolerance: float = 0.08

    # Selective risk control (Sec. 2.2).
    target_selective_risk: float = 0.20
    risk_control_delta: float = 0.10
    lambda_grid_size: int = 21

    # Multiplicity control (Sec. 4). alpha_fw = family_wise_alpha / n_primary_strata.
    family_wise_alpha: float = 0.05

    # Significance level for the one-sided binomial violation tests used as
    # empirical sanity checks on the Sec. 2.1/2.2 guarantees (Sec. 7). A guarantee
    # is only flagged invalid if the observed eval-split outcome is significantly
    # worse than the guaranteed level at this alpha; a single small-n realization
    # scattering below the nominal target by chance must not fail the check.
    guarantee_check_alpha: float = 0.01

    min_calibration_query_count: int = 20
    min_evaluation_query_count: int = 20

    # Frozen pre-registered primary strata; see module docstring and Sec. 3/4.
    primary_strata: tuple[str, ...] = PRIMARY_STRATA

    # Track B termination-rule bookkeeping (Sec. 5). track_b_source_id identifies
    # which pre-registered Track B dataset (if any) this run's score table came
    # from; "" means this run only exercises the frozen V4.17/V4.19 K562 tables.
    track_b_source_id: str = ""
    track_b_sources_exhausted: bool = False


def _valid_query_groups(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    groups: list[tuple[str, pd.DataFrame]] = []
    for query_id, group in frame.groupby("query_id", sort=False):
        if group["label_value"].max() < 1 or group["label_value"].min() > 0:
            continue
        groups.append((str(query_id), group))
    return groups


def _query_score_records(frame: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """Per-query score records used by both the coverage and risk-control paths.

    ``positive_max_score`` is the conformity measure for the least-ambiguous-set
    (LAC) construction (Sadinle et al. 2019): nonconformity is defined as the
    negative of the true label's score, so the calibration quantile of
    ``-positive_max_score`` gives a threshold such that thresholding candidate
    scores at that value covers the true label with the target probability.
    """

    rows: list[dict[str, Any]] = []
    for query_id, group in _valid_query_groups(frame):
        scores = pd.to_numeric(group[score_col], errors="coerce").fillna(-np.inf).to_numpy(float)
        labels = group["label_value"].to_numpy(int)
        ordered = np.sort(scores)
        top_score = float(ordered[-1])
        top_score_gap = float(ordered[-1] - ordered[-2]) if ordered.size > 1 else float(ordered[-1])
        top_is_positive = bool(labels[int(np.argmax(scores))] == 1)
        rows.append(
            {
                "query_id": query_id,
                "candidate_count": int(len(group)),
                "scores": scores,
                "labels": labels,
                "positive_max_score": float(scores[labels == 1].max()),
                "top_score": top_score,
                "top_score_gap": top_score_gap,
                "top_is_positive": top_is_positive,
            }
        )
    return pd.DataFrame(rows)


def _conformal_threshold_from_records(records: pd.DataFrame, target_coverage: float) -> float:
    if records.empty:
        return math.nan
    positive_max = records["positive_max_score"].to_numpy(float)
    nonconformity = -positive_max
    n = nonconformity.size
    q_level = min(1.0, math.ceil((n + 1) * target_coverage) / n)
    threshold_nonconformity = float(np.quantile(nonconformity, q_level, method="higher"))
    return -threshold_nonconformity


def _set_table_from_score_records(records: pd.DataFrame, threshold: float) -> pd.DataFrame:
    if records.empty:
        return pd.DataFrame(columns=["query_id", "candidate_count", "set_size", "covered", "empty_set"])
    rows: list[dict[str, Any]] = []
    for row in records.itertuples(index=False):
        set_size = int(np.sum(row.scores >= threshold))
        rows.append(
            {
                "query_id": row.query_id,
                "candidate_count": int(row.candidate_count),
                "set_size": set_size,
                "covered": bool(row.positive_max_score >= threshold),
                "empty_set": bool(set_size == 0),
            }
        )
    return pd.DataFrame(rows)


def _clopper_pearson(successes: int, n: int, alpha: float) -> tuple[float, float]:
    if n <= 0:
        return math.nan, math.nan
    lower = 0.0 if successes == 0 else float(stats.beta.ppf(alpha / 2, successes, n - successes + 1))
    upper = 1.0 if successes == n else float(stats.beta.ppf(1 - alpha / 2, successes + 1, n - successes))
    return lower, upper


def _coverage_violation_pvalue(successes: int, n: int, target_coverage: float) -> float:
    """One-sided test against H0: true coverage >= target_coverage.

    A small p-value is evidence that the observed eval-split coverage is
    significantly below the guaranteed level; a large p-value means the
    observation is consistent with the guarantee (including the expected
    small-n scatter around the target, which must not be mistaken for a
    guarantee failure).
    """

    if n <= 0:
        return 1.0
    return float(stats.binom.cdf(successes, n, target_coverage))


def _risk_violation_pvalue(wrong_count: int, n: int, target_risk: float) -> float:
    """One-sided test against H0: true selective risk <= target_risk.

    Mirrors ``_coverage_violation_pvalue`` for the risk-control guarantee: a
    small p-value is evidence the observed eval-split error count is
    significantly higher than the target risk allows.
    """

    if n <= 0 or wrong_count <= 0:
        return 1.0
    return float(stats.binom.sf(wrong_count - 1, n, target_risk))


def _bootstrap_ci(values: list[float], alpha: float) -> tuple[float, float]:
    clean = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if clean.size == 0:
        return math.nan, math.nan
    return (
        float(np.quantile(clean, alpha / 2)),
        float(np.quantile(clean, 1.0 - alpha / 2)),
    )


def _all_strata(scores: pd.DataFrame) -> dict[str, pd.Series]:
    strata = dict(build_strata(scores))
    strata["overall"] = pd.Series(True, index=scores.index)
    return strata


def _mondrian_calibration_subset(scores: pd.DataFrame, mask: pd.Series) -> tuple[pd.DataFrame, str]:
    """Calibration rows for a Mondrian group, with an explicit, audited fallback.

    Some pre-registered strata (``clean_external_eval``, ``strict_heldout_eval``)
    are properties of the evaluation split itself and therefore have no
    representation among development/calibration rows by construction. For
    those groups, per-group (Mondrian) calibration is impossible, so this falls
    back to the pooled development calibration set -- the same marginal
    calibration already used by V4.20-V4.22 -- and records which mode was used
    so the report never silently claims a stratified guarantee it did not
    compute.
    """

    development = scores["is_development_train"]
    stratified = scores.loc[development & mask]
    if len(stratified) > 0:
        return stratified, "mondrian_stratified"
    return scores.loc[development], "pooled_fallback_no_calibration_representation"


def build_mondrian_conformal_sets(
    scores: pd.DataFrame,
    config: V423ConformalRiskControlConfig,
) -> pd.DataFrame:
    """Sec. 2.1: Mondrian split-conformal set construction and validity check.

    For every method x stratum, calibrate a LAC threshold on the development
    (calibration) split within that stratum, apply it to the disjoint evaluation
    split of the same stratum, and report both efficiency metrics (set size,
    abstention) and an empirical validity check against the formal guarantee.
    """

    rows: list[dict[str, Any]] = []
    strata = _all_strata(scores)
    for method, columns in METHODS.items():
        score_col = columns["score_col"]
        if score_col not in scores.columns:
            continue
        for stratum, mask in strata.items():
            calibration, calibration_mode = _mondrian_calibration_subset(scores, mask)
            evaluation = scores.loc[~scores["is_development_train"] & mask]
            calibration_records = _query_score_records(calibration, score_col)
            evaluation_records = _query_score_records(evaluation, score_col)
            if (
                len(calibration_records) < config.min_calibration_query_count
                or len(evaluation_records) < config.min_evaluation_query_count
            ):
                continue
            threshold = _conformal_threshold_from_records(calibration_records, config.target_coverage)
            if not np.isfinite(threshold):
                continue
            eval_table = _set_table_from_score_records(evaluation_records, threshold)
            query_count = int(len(eval_table))
            successes = int(eval_table["covered"].sum())
            empirical_coverage = float(successes / query_count) if query_count else math.nan
            cp_low, cp_high = _clopper_pearson(successes, query_count, config.guarantee_check_alpha)
            violation_pvalue = _coverage_violation_pvalue(successes, query_count, config.target_coverage)
            coverage_guarantee_validated = bool(violation_pvalue >= config.guarantee_check_alpha)
            rows.append(
                {
                    "method": method,
                    "method_role": columns["role"],
                    "stratum": stratum,
                    "is_primary_stratum": stratum in config.primary_strata,
                    "score_column": score_col,
                    "target_coverage": config.target_coverage,
                    "threshold": threshold,
                    "calibration_mode": calibration_mode,
                    "calibration_query_count": int(len(calibration_records)),
                    "evaluation_query_count": query_count,
                    "empirical_coverage": empirical_coverage,
                    "empirical_coverage_ci95_low": cp_low,
                    "empirical_coverage_ci95_high": cp_high,
                    "coverage_violation_pvalue": violation_pvalue,
                    "mean_set_size": float(eval_table["set_size"].mean()),
                    "median_set_size": float(eval_table["set_size"].median()),
                    "mean_set_fraction": float(
                        (eval_table["set_size"] / eval_table["candidate_count"]).mean()
                    ),
                    "empty_set_fraction": float(eval_table["empty_set"].mean()),
                    "coverage_guarantee_validated": coverage_guarantee_validated,
                }
            )
    return pd.DataFrame(rows)


def _binary_kl(a: float, b: float) -> float:
    a = min(max(a, 1e-12), 1 - 1e-12)
    b = min(max(b, 1e-12), 1 - 1e-12)
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


def _hoeffding_bentkus_pvalue(risk_hat: float, target_risk: float, n: int) -> float:
    """Hoeffding-Bentkus combined p-value for H0: true risk >= target_risk.

    Follows Bates et al. 2021 ("Distribution-Free, Risk-Controlling Prediction
    Sets") and Angelopoulos et al. 2021 ("Learn Then Test"). Rejecting H0 at
    level ``delta`` for a single candidate lambda, after Bonferroni correction
    across the lambda grid, gives ``P(risk(lambda_hat) > target_risk) <= delta``.
    """

    if n <= 0:
        return 1.0
    if risk_hat >= target_risk:
        return 1.0
    p_hoeffding = math.exp(-n * _binary_kl(risk_hat, target_risk))
    k = math.floor(n * risk_hat)
    p_bentkus = math.e * float(stats.binom.cdf(k, n, target_risk))
    return float(min(1.0, p_hoeffding, p_bentkus))


def _confidence_grid(records: pd.DataFrame, grid_size: int) -> np.ndarray:
    if records.empty or "top_score_gap" not in records.columns:
        return np.asarray([0.0])
    values = records["top_score_gap"].to_numpy(float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.asarray([0.0])
    quantiles = np.linspace(0.0, 1.0, max(2, grid_size))
    grid = np.unique(np.quantile(values, quantiles))
    return grid if grid.size else np.asarray([float(values.min())])


def select_risk_controlling_lambda(
    calibration_records: pd.DataFrame,
    config: V423ConformalRiskControlConfig,
) -> dict[str, Any]:
    """Sec. 2.2: Learn-then-Test lambda selection with a fixed, pre-registered grid.

    Returns the most permissive (most retentive) lambda among those whose
    Hoeffding-Bentkus p-value clears the Bonferroni-corrected budget
    ``risk_control_delta / |grid|``, together with the full per-lambda audit
    table for provenance.
    """

    if calibration_records.empty:
        return {"lambda_hat": math.nan, "status": "NO_VALID_LAMBDA", "grid_size": 0, "table": pd.DataFrame()}
    grid = _confidence_grid(calibration_records, config.lambda_grid_size)
    grid_size = max(1, int(grid.size))
    rows: list[dict[str, Any]] = []
    for lam in grid:
        retained = calibration_records.loc[calibration_records["top_score_gap"] >= lam]
        n_retained = int(len(retained))
        if n_retained == 0:
            rows.append(
                {
                    "lambda": float(lam),
                    "n_retained_calibration": 0,
                    "risk_hat": math.nan,
                    "p_value": 1.0,
                    "passes": False,
                }
            )
            continue
        risk_hat = float(1.0 - retained["top_is_positive"].astype(bool).mean())
        p_value = _hoeffding_bentkus_pvalue(risk_hat, config.target_selective_risk, n_retained)
        rows.append(
            {
                "lambda": float(lam),
                "n_retained_calibration": n_retained,
                "risk_hat": risk_hat,
                "p_value": p_value,
                "passes": bool(p_value <= config.risk_control_delta / grid_size),
            }
        )
    table = pd.DataFrame(rows)
    valid = table.loc[table["passes"]]
    if valid.empty:
        return {"lambda_hat": math.nan, "status": "NO_VALID_LAMBDA", "grid_size": grid_size, "table": table}
    best = valid.sort_values("lambda", ascending=True, kind="mergesort").iloc[0]
    return {
        "lambda_hat": float(best["lambda"]),
        "status": "OK",
        "grid_size": grid_size,
        "table": table,
    }


def build_selective_risk_control(
    scores: pd.DataFrame,
    config: V423ConformalRiskControlConfig,
) -> pd.DataFrame:
    """Sec. 2.2: apply Learn-then-Test lambda selection per method x stratum and
    check the realized selective risk on the disjoint evaluation split."""

    rows: list[dict[str, Any]] = []
    strata = _all_strata(scores)
    for method, columns in METHODS.items():
        score_col = columns["score_col"]
        if score_col not in scores.columns:
            continue
        for stratum, mask in strata.items():
            calibration, calibration_mode = _mondrian_calibration_subset(scores, mask)
            evaluation = scores.loc[~scores["is_development_train"] & mask]
            calibration_records = _query_score_records(calibration, score_col)
            evaluation_records = _query_score_records(evaluation, score_col)
            if (
                len(calibration_records) < config.min_calibration_query_count
                or len(evaluation_records) < config.min_evaluation_query_count
            ):
                continue
            selection = select_risk_controlling_lambda(calibration_records, config)
            lam = selection["lambda_hat"]
            base_row = {
                "method": method,
                "method_role": columns["role"],
                "stratum": stratum,
                "is_primary_stratum": stratum in config.primary_strata,
                "score_column": score_col,
                "target_selective_risk": config.target_selective_risk,
                "risk_control_delta": config.risk_control_delta,
                "lambda_grid_size": selection["grid_size"],
                "calibration_mode": calibration_mode,
                "calibration_query_count": int(len(calibration_records)),
                "evaluation_query_count": int(len(evaluation_records)),
            }
            if not np.isfinite(lam):
                rows.append(
                    {
                        **base_row,
                        "lambda_hat": math.nan,
                        "status": "NO_VALID_LAMBDA",
                        "n_retained_eval": 0,
                        "abstention_fraction": math.nan,
                        "realized_selective_risk": math.nan,
                        "risk_guarantee_respected_on_eval": False,
                    }
                )
                continue
            retained_eval = evaluation_records.loc[evaluation_records["top_score_gap"] >= lam]
            n_retained = int(len(retained_eval))
            wrong_count = int((~retained_eval["top_is_positive"].astype(bool)).sum()) if n_retained else 0
            realized_risk = (
                float(1.0 - retained_eval["top_is_positive"].astype(bool).mean())
                if n_retained
                else math.nan
            )
            abstention_fraction = float(1.0 - n_retained / len(evaluation_records))
            risk_violation_pvalue = (
                _risk_violation_pvalue(wrong_count, n_retained, config.target_selective_risk)
                if n_retained
                else 1.0
            )
            rows.append(
                {
                    **base_row,
                    "lambda_hat": lam,
                    "status": "OK",
                    "n_retained_eval": n_retained,
                    "abstention_fraction": abstention_fraction,
                    "realized_selective_risk": realized_risk,
                    "risk_violation_pvalue": risk_violation_pvalue,
                    "risk_guarantee_respected_on_eval": bool(
                        n_retained > 0 and risk_violation_pvalue >= config.guarantee_check_alpha
                    ),
                }
            )
    return pd.DataFrame(rows)


def summarize_guarantee_validity(
    coverage_frontier: pd.DataFrame,
    risk_frontier: pd.DataFrame,
    config: V423ConformalRiskControlConfig,
) -> dict[str, Any]:
    """Aggregate the Sec. 2.1/2.2 empirical validity checks across all methods and
    all pre-registered primary strata into the single ``guarantee_validated``
    boolean gating the Sec. 5 decision tree."""

    coverage_primary = coverage_frontier.loc[coverage_frontier["is_primary_stratum"]] if not coverage_frontier.empty else coverage_frontier
    coverage_ok = bool(
        not coverage_primary.empty
        and coverage_primary["coverage_guarantee_validated"].fillna(False).all()
    )
    risk_primary = (
        risk_frontier.loc[risk_frontier["is_primary_stratum"] & risk_frontier["status"].eq("OK")]
        if not risk_frontier.empty
        else risk_frontier
    )
    risk_ok = bool(
        not risk_primary.empty and risk_primary["risk_guarantee_respected_on_eval"].fillna(False).all()
    )
    return {
        "coverage_guarantee_validated": coverage_ok,
        "selective_risk_guarantee_validated": risk_ok,
        "guarantee_validated": bool(coverage_ok and risk_ok),
        "coverage_checks_evaluated": int(len(coverage_primary)),
        "risk_checks_evaluated": int(len(risk_primary)),
    }


def matched_guarantee_set_efficiency(
    scores: pd.DataFrame,
    config: V423ConformalRiskControlConfig,
) -> pd.DataFrame:
    """Sec. 2.3/4: matched-guarantee-coverage efficiency comparison, primary vs
    baseline, with Bonferroni-corrected bootstrap CIs across the pre-registered
    primary strata."""

    strata = build_strata(scores)
    strata["overall"] = pd.Series(True, index=scores.index)
    alpha_fw = config.family_wise_alpha / max(1, len(config.primary_strata))
    rng = np.random.default_rng(config.random_seed)
    rows: list[dict[str, Any]] = []
    for stratum in config.primary_strata:
        if stratum not in strata:
            continue
        mask = strata[stratum]
        calibration, calibration_mode = _mondrian_calibration_subset(scores, mask)
        evaluation = scores.loc[~scores["is_development_train"] & mask]
        baseline_col = METHODS[BASELINE_METHOD]["score_col"]
        primary_col = METHODS[PRIMARY_METHOD]["score_col"]
        baseline_threshold = _conformal_threshold_from_records(
            _query_score_records(calibration, baseline_col), config.target_coverage
        )
        primary_threshold = _conformal_threshold_from_records(
            _query_score_records(calibration, primary_col), config.target_coverage
        )
        if not (np.isfinite(baseline_threshold) and np.isfinite(primary_threshold)):
            continue
        baseline_table = _set_table_from_score_records(
            _query_score_records(evaluation, baseline_col), baseline_threshold
        ).set_index("query_id")
        primary_table = _set_table_from_score_records(
            _query_score_records(evaluation, primary_col), primary_threshold
        ).set_index("query_id")
        common = primary_table.join(baseline_table, lsuffix="_primary", rsuffix="_baseline", how="inner")
        if len(common) < config.min_evaluation_query_count:
            continue
        baseline_coverage = float(common["covered_baseline"].mean())
        primary_coverage = float(common["covered_primary"].mean())
        coverage_diff_abs = float(abs(primary_coverage - baseline_coverage))
        index = np.arange(len(common))
        reductions: list[float] = []
        deltas: list[float] = []
        for _ in range(config.bootstrap_replicates):
            sample = common.iloc[rng.choice(index, size=index.size, replace=True)]
            baseline_size = float(sample["set_size_baseline"].mean())
            primary_size = float(sample["set_size_primary"].mean())
            deltas.append(primary_size - baseline_size)
            reductions.append(
                (baseline_size - primary_size) / baseline_size if baseline_size > 0 else math.nan
            )
        reduction_low, reduction_high = _bootstrap_ci(reductions, alpha_fw)
        delta_low, delta_high = _bootstrap_ci(deltas, alpha_fw)
        observed_baseline_size = float(common["set_size_baseline"].mean())
        observed_primary_size = float(common["set_size_primary"].mean())
        observed_reduction = (
            (observed_baseline_size - observed_primary_size) / observed_baseline_size
            if observed_baseline_size > 0
            else math.nan
        )
        coverage_pass = bool(coverage_diff_abs <= config.matched_coverage_tolerance)
        rows.append(
            {
                "stratum": stratum,
                "is_primary_stratum": True,
                "calibration_mode": calibration_mode,
                "query_count": int(len(common)),
                "target_coverage": config.target_coverage,
                "baseline_threshold": baseline_threshold,
                "primary_threshold": primary_threshold,
                "baseline_empirical_coverage": baseline_coverage,
                "primary_empirical_coverage": primary_coverage,
                "coverage_diff_abs": coverage_diff_abs,
                "matched_guarantee_coverage_pass": coverage_pass,
                "baseline_mean_set_size": observed_baseline_size,
                "primary_mean_set_size": observed_primary_size,
                "relative_set_size_reduction": observed_reduction,
                "family_wise_alpha_used": alpha_fw,
                "bootstrap_replicates": config.bootstrap_replicates,
                "relative_set_size_reduction_ci_low": reduction_low,
                "relative_set_size_reduction_ci_high": reduction_high,
                "delta_mean_set_size_ci_low": delta_low,
                "delta_mean_set_size_ci_high": delta_high,
                "matched_guarantee_efficiency_pass": bool(
                    coverage_pass
                    and np.isfinite(reduction_low)
                    and reduction_low > 0
                    and np.isfinite(delta_high)
                    and delta_high < 0
                ),
            }
        )
    return pd.DataFrame(rows)


def matched_guarantee_selective_efficiency(
    scores: pd.DataFrame,
    config: V423ConformalRiskControlConfig,
) -> pd.DataFrame:
    """Sec. 2.3/4: matched-guarantee-risk efficiency comparison (abstention
    fraction), primary vs baseline, with Bonferroni-corrected bootstrap CIs."""

    strata = build_strata(scores)
    strata["overall"] = pd.Series(True, index=scores.index)
    alpha_fw = config.family_wise_alpha / max(1, len(config.primary_strata))
    rng = np.random.default_rng(config.random_seed + 101)
    rows: list[dict[str, Any]] = []
    for stratum in config.primary_strata:
        if stratum not in strata:
            continue
        mask = strata[stratum]
        calibration, calibration_mode = _mondrian_calibration_subset(scores, mask)
        evaluation = scores.loc[~scores["is_development_train"] & mask]
        baseline_col = METHODS[BASELINE_METHOD]["score_col"]
        primary_col = METHODS[PRIMARY_METHOD]["score_col"]
        baseline_selection = select_risk_controlling_lambda(
            _query_score_records(calibration, baseline_col), config
        )
        primary_selection = select_risk_controlling_lambda(
            _query_score_records(calibration, primary_col), config
        )
        baseline_lambda = baseline_selection["lambda_hat"]
        primary_lambda = primary_selection["lambda_hat"]
        if not (np.isfinite(baseline_lambda) and np.isfinite(primary_lambda)):
            continue
        baseline_eval = _query_score_records(evaluation, baseline_col).set_index("query_id")
        primary_eval = _query_score_records(evaluation, primary_col).set_index("query_id")
        common = primary_eval.join(baseline_eval, lsuffix="_primary", rsuffix="_baseline", how="inner")
        if len(common) < config.min_evaluation_query_count:
            continue
        baseline_retained = common["top_score_gap_baseline"] >= baseline_lambda
        primary_retained = common["top_score_gap_primary"] >= primary_lambda
        index = np.arange(len(common))
        abstention_deltas: list[float] = []
        for _ in range(config.bootstrap_replicates):
            sample = common.iloc[rng.choice(index, size=index.size, replace=True)]
            b_abst = float(1.0 - (sample["top_score_gap_baseline"] >= baseline_lambda).mean())
            p_abst = float(1.0 - (sample["top_score_gap_primary"] >= primary_lambda).mean())
            abstention_deltas.append(p_abst - b_abst)
        abst_low, abst_high = _bootstrap_ci(abstention_deltas, alpha_fw)
        observed_baseline_abstention = float(1.0 - baseline_retained.mean())
        observed_primary_abstention = float(1.0 - primary_retained.mean())
        observed_baseline_risk = (
            float(1.0 - common.loc[baseline_retained, "top_is_positive_baseline"].astype(bool).mean())
            if baseline_retained.any()
            else math.nan
        )
        observed_primary_risk = (
            float(1.0 - common.loc[primary_retained, "top_is_positive_primary"].astype(bool).mean())
            if primary_retained.any()
            else math.nan
        )
        n_primary_retained = int(primary_retained.sum())
        primary_wrong_count = (
            int((~common.loc[primary_retained, "top_is_positive_primary"].astype(bool)).sum())
            if n_primary_retained
            else 0
        )
        risk_respected = bool(
            n_primary_retained > 0
            and _risk_violation_pvalue(primary_wrong_count, n_primary_retained, config.target_selective_risk)
            >= config.guarantee_check_alpha
        )
        rows.append(
            {
                "stratum": stratum,
                "is_primary_stratum": True,
                "calibration_mode": calibration_mode,
                "query_count": int(len(common)),
                "target_selective_risk": config.target_selective_risk,
                "baseline_lambda": baseline_lambda,
                "primary_lambda": primary_lambda,
                "baseline_abstention_fraction": observed_baseline_abstention,
                "primary_abstention_fraction": observed_primary_abstention,
                "baseline_realized_risk": observed_baseline_risk,
                "primary_realized_risk": observed_primary_risk,
                "primary_risk_guarantee_respected": risk_respected,
                "family_wise_alpha_used": alpha_fw,
                "bootstrap_replicates": config.bootstrap_replicates,
                "delta_abstention_fraction_ci_low": abst_low,
                "delta_abstention_fraction_ci_high": abst_high,
                "matched_guarantee_selective_efficiency_pass": bool(
                    risk_respected and np.isfinite(abst_high) and abst_high < 0
                ),
            }
        )
    return pd.DataFrame(rows)


def build_decision(
    guarantee_validity: dict[str, Any],
    set_efficiency: pd.DataFrame,
    selective_efficiency: pd.DataFrame,
    config: V423ConformalRiskControlConfig,
) -> dict[str, Any]:
    """Sec. 5 decision tree: Track B efficiency-claim candidate, continued Track
    B search, Track B termination/conversion to the Track A framework paper, or
    an implementation-validity failure."""

    set_pass_strata = (
        sorted(set_efficiency.loc[set_efficiency["matched_guarantee_efficiency_pass"], "stratum"].astype(str))
        if not set_efficiency.empty
        else []
    )
    selective_pass_strata = (
        sorted(
            selective_efficiency.loc[
                selective_efficiency["matched_guarantee_selective_efficiency_pass"], "stratum"
            ].astype(str)
        )
        if not selective_efficiency.empty
        else []
    )
    efficiency_pass_strata = sorted(set(set_pass_strata) | set(selective_pass_strata))
    guarantee_validated = bool(guarantee_validity.get("guarantee_validated", False))
    if not guarantee_validated:
        decision = "V4_23_GUARANTEE_VALIDITY_NOT_CONFIRMED_INVESTIGATE_IMPLEMENTATION"
    elif efficiency_pass_strata:
        decision = "V4_23_TRACK_B_EFFICIENCY_CLAIM_CANDIDATE"
    elif config.track_b_sources_exhausted:
        decision = "V4_23_TRACK_B_TERMINATED_CONVERT_TO_TRACK_A_FRAMEWORK_PAPER"
    else:
        decision = "V4_23_VALIDITY_CONFIRMED_NO_EFFICIENCY_INCREMENT_TRACK_B_CONTINUES"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": decision,
        "track_b_source_id": config.track_b_source_id,
        "track_b_sources_exhausted": config.track_b_sources_exhausted,
        "coverage_guarantee_validated": guarantee_validity.get("coverage_guarantee_validated"),
        "selective_risk_guarantee_validated": guarantee_validity.get("selective_risk_guarantee_validated"),
        "guarantee_validated": guarantee_validated,
        "set_efficiency_pass_strata": set_pass_strata,
        "selective_efficiency_pass_strata": selective_pass_strata,
        "matched_guarantee_efficiency_pass_any_primary_stratum": bool(efficiency_pass_strata),
        "performance_claim_allowed": False,
        "family_wise_alpha": config.family_wise_alpha,
        "family_wise_alpha_per_stratum": config.family_wise_alpha / max(1, len(config.primary_strata)),
        "n_primary_strata": len(config.primary_strata),
        "gate_parameters": {
            "target_coverage": config.target_coverage,
            "matched_coverage_tolerance": config.matched_coverage_tolerance,
            "target_selective_risk": config.target_selective_risk,
            "risk_control_delta": config.risk_control_delta,
            "lambda_grid_size": config.lambda_grid_size,
            "guarantee_check_alpha": config.guarantee_check_alpha,
            "primary_strata": list(config.primary_strata),
        },
        "claim_boundary": [
            "V4.23 does not retrain the V4.19 model; it evaluates a frozen score table only.",
            "Coverage/selective-risk validity checks are implementation-correctness checks, not "
            "biological findings, and are expected to pass even when the underlying score is weak.",
            "A matched-guarantee-efficiency pass supports only a stratum-and-dataset-specific "
            "'smaller sets / less abstention than distance+ABC at matched guarantee level' claim.",
            "No V4.23 result supports a calibrated causal variant-gene-cell posterior claim.",
            "See docs/v4_23_conformal_risk_control_preregistration_20260711.md for the frozen "
            "termination rule this decision feeds into.",
        ],
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    coverage_frontier: pd.DataFrame,
    risk_frontier: pd.DataFrame,
    set_efficiency: pd.DataFrame,
    selective_efficiency: pd.DataFrame,
) -> None:
    report = f"""# V4.23 conformal coverage and selective risk control

Schema version: `{SCHEMA_VERSION}`

Pre-registration: `docs/v4_23_conformal_risk_control_preregistration_20260711.md`

## Decision

`{decision["overall_decision"]}`

- Track B source id: `{decision["track_b_source_id"] or "(none / frozen V4.17-V4.19 K562 table only)"}`
- Track B sources exhausted: `{decision["track_b_sources_exhausted"]}`
- Coverage guarantee validated: `{decision["coverage_guarantee_validated"]}`
- Selective risk guarantee validated: `{decision["selective_risk_guarantee_validated"]}`
- Matched-guarantee efficiency pass (any primary stratum): `{decision["matched_guarantee_efficiency_pass_any_primary_stratum"]}`
- Set-efficiency pass strata: `{decision["set_efficiency_pass_strata"]}`
- Selective-efficiency pass strata: `{decision["selective_efficiency_pass_strata"]}`
- Family-wise alpha / per-stratum alpha: `{decision["family_wise_alpha"]}` / `{decision["family_wise_alpha_per_stratum"]}`
- Performance claim allowed: `false`

## Mondrian conformal coverage frontier

```text
{coverage_frontier.to_string(index=False) if len(coverage_frontier) else "No coverage frontier rows."}
```

## Learn-then-Test selective risk frontier

```text
{risk_frontier.to_string(index=False) if len(risk_frontier) else "No risk frontier rows."}
```

## Matched-guarantee set efficiency (primary strata only)

```text
{set_efficiency.to_string(index=False) if len(set_efficiency) else "No set-efficiency rows."}
```

## Matched-guarantee selective efficiency (primary strata only)

```text
{selective_efficiency.to_string(index=False) if len(selective_efficiency) else "No selective-efficiency rows."}
```
"""
    (output / "v4_23_conformal_risk_control_report.md").write_text(report, encoding="utf-8")


def _write_track_b_ledger_entry(output: Path, decision: dict[str, Any], config: V423ConformalRiskControlConfig) -> None:
    ledger = {
        "schema_version": SCHEMA_VERSION,
        "preregistration": "docs/v4_23_conformal_risk_control_preregistration_20260711.md",
        "track_b_source_id": config.track_b_source_id,
        "track_b_sources_exhausted": config.track_b_sources_exhausted,
        "overall_decision": decision["overall_decision"],
        "guarantee_validated": decision["guarantee_validated"],
        "matched_guarantee_efficiency_pass_any_primary_stratum": decision[
            "matched_guarantee_efficiency_pass_any_primary_stratum"
        ],
        "set_efficiency_pass_strata": decision["set_efficiency_pass_strata"],
        "selective_efficiency_pass_strata": decision["selective_efficiency_pass_strata"],
        "note": (
            "This entry is one row of the cross-run Track B ledger described in Sec. 5 of the "
            "pre-registration document. It must be appended to, not overwritten, when accumulating "
            "the checklist across multiple Track B source runs."
        ),
    }
    _write_json(output / "v4_23_track_b_ledger_entry.json", ledger)


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_23_freeze_manifest.json"
    files = [
        {
            "relative_path": path.relative_to(output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != freeze_path
    ]
    _write_json(freeze_path, {"schema_version": SCHEMA_VERSION, "files": files})


def run_v4_23_conformal_risk_control(
    config: V423ConformalRiskControlConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    scores = read_scores(
        V420DecompositionGateConfig(
            v417_output_dir=config.v417_output_dir,
            v419_output_dir=config.v419_output_dir,
        )
    )
    coverage_frontier = build_mondrian_conformal_sets(scores, config)
    risk_frontier = build_selective_risk_control(scores, config)
    guarantee_validity = summarize_guarantee_validity(coverage_frontier, risk_frontier, config)
    set_efficiency = matched_guarantee_set_efficiency(scores, config)
    selective_efficiency = matched_guarantee_selective_efficiency(scores, config)
    decision = build_decision(guarantee_validity, set_efficiency, selective_efficiency, config)

    coverage_frontier.to_csv(output / "v4_23_mondrian_conformal_coverage_frontier.tsv", sep="\t", index=False)
    risk_frontier.to_csv(output / "v4_23_selective_risk_control_frontier.tsv", sep="\t", index=False)
    set_efficiency.to_csv(output / "v4_23_matched_guarantee_set_efficiency.tsv", sep="\t", index=False)
    selective_efficiency.to_csv(
        output / "v4_23_matched_guarantee_selective_efficiency.tsv", sep="\t", index=False
    )
    _write_json(output / "v4_23_guarantee_validity_summary.json", guarantee_validity)
    _write_json(output / "v4_23_gate_decision.json", decision)
    _write_report(output, decision, coverage_frontier, risk_frontier, set_efficiency, selective_efficiency)
    _write_track_b_ledger_entry(output, decision, config)
    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_23_conformal_risk_control",
                "trained_new_model": False,
                "track_b_source_id": config.track_b_source_id,
                "target_coverage": config.target_coverage,
                "target_selective_risk": config.target_selective_risk,
                "family_wise_alpha": config.family_wise_alpha,
            },
            input_paths=[
                config.v417_output_dir / "v4_17_calibrated_score_table.parquet",
                config.v419_output_dir / "v4_19_score_table.parquet",
            ],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script_dir = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script_dir.exists():
        for script in sorted(source_script_dir.glob("run_v4_23_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return _json_safe(decision)
