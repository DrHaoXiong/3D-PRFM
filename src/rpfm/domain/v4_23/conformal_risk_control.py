"""V4.23 conformal coverage and Learn-then-Test selective risk control.

This module implements Track A of the pre-registration in
`docs/v4_23_conformal_risk_control_preregistration_20260711.md`: a finite-sample,
distribution-free evaluation instrument for set-valued gene assignment (Mondrian
split-conformal coverage) and selective abstention (Learn-then-Test / RCPS
selective risk control), plus a matched-guarantee efficiency comparison against
the frozen distance/ABC/promoter baseline.

Two estimands are deliberately kept separate:

- *Formal eligibility* (`formal_coverage_guarantee_eligible`,
  `formal_selective_risk_control_eligible`):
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
import hashlib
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
    "/mnt/d/3D_RPFM/storage/processed/v4_23_conformal_risk_control_20260711_r1_r5_complete"
)
DEFAULT_V417_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630"
)
DEFAULT_V419_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260711_lineage"
)
DEFAULT_LEDGER_DIR = DEFAULT_OUTPUT_DIR.parent / "v4_23_track_b_ledger_20260711"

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

REGISTERED_TRACK_B_SOURCES = (
    "sting_beesting_gse171452",
    "independent_multicontext_element_screen",
    "eqtl_catalogue_blood_immune_bridge",
)
EFFICIENCY_ENDPOINTS = ("set_size", "selective_abstention")
LABEL_OBJECT = "any_assayed_positive"
FIXED_LAMBDA_GRID = tuple(float(value) for value in np.linspace(0.0, 1.0, 21))
FROZEN_COMPLETE_DENOMINATOR_DATASETS = (
    "engreitz_crispr_comparison_training_k562_grch38",
    "engreitz_crispr_comparison_heldout_5_cell_types_grch38",
    "fulco_2019_crispri_flowfish",
    "gasperini_2019_at_scale",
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
    ledger_dir: Path = DEFAULT_LEDGER_DIR
    random_seed: int = 20260711
    bootstrap_replicates: int = 5000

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
    lambda_grid: tuple[float, ...] = FIXED_LAMBDA_GRID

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

    # The already-frozen V4.19 model was fit only on development rows.  V4.23
    # therefore splits never-trained external queries into calibration and
    # evaluation roles.  The split is query-level, deterministic, and does not
    # inspect labels.
    calibration_fraction: float = 0.50
    label_object: str = LABEL_OBJECT

    # Frozen pre-registered primary strata; see module docstring and Sec. 3/4.
    primary_strata: tuple[str, ...] = PRIMARY_STRATA

    # Track B termination-rule bookkeeping (Sec. 5). track_b_source_id identifies
    # which pre-registered Track B dataset (if any) this run's score table came
    # from; "" means this run only exercises the frozen V4.17/V4.19 K562 tables.
    track_b_source_id: str = ""
    # Deprecated compatibility input.  It is deliberately ignored: exhaustion
    # is derived from the append-only registered-source ledger.
    track_b_sources_exhausted: bool = False
    testing_mode: bool = False

    def __post_init__(self) -> None:
        if tuple(self.primary_strata) != PRIMARY_STRATA:
            raise ValueError("primary_strata are frozen for the V4.23 pre-registration")
        if self.label_object != LABEL_OBJECT:
            raise ValueError(f"label_object is frozen to {LABEL_OBJECT!r}")
        if not 0.0 < self.calibration_fraction < 1.0:
            raise ValueError("calibration_fraction must be strictly between 0 and 1")
        grid = np.asarray(self.lambda_grid, dtype=float)
        if (
            grid.size < 2
            or not np.isfinite(grid).all()
            or (grid < 0).any()
            or (grid > 1).any()
            or not np.all(np.diff(grid) > 0)
        ):
            raise ValueError("lambda_grid must be a strictly increasing, unique grid in [0, 1]")
        if tuple(float(value) for value in grid) != FIXED_LAMBDA_GRID:
            raise ValueError("lambda_grid is frozen by the V4.23 pre-registration")
        if not self.testing_mode:
            frozen = {
                "target_coverage": (self.target_coverage, 0.90),
                "matched_coverage_tolerance": (self.matched_coverage_tolerance, 0.08),
                "target_selective_risk": (self.target_selective_risk, 0.20),
                "risk_control_delta": (self.risk_control_delta, 0.10),
                "family_wise_alpha": (self.family_wise_alpha, 0.05),
                "guarantee_check_alpha": (self.guarantee_check_alpha, 0.01),
                "calibration_fraction": (self.calibration_fraction, 0.50),
                "random_seed": (self.random_seed, 20260711),
                "min_calibration_query_count": (self.min_calibration_query_count, 20),
                "min_evaluation_query_count": (self.min_evaluation_query_count, 20),
            }
            changed = [name for name, (observed, expected) in frozen.items() if observed != expected]
            if changed:
                raise ValueError(
                    "frozen V4.23 protocol parameters cannot be changed in the same sprint: "
                    + ", ".join(changed)
                )
            if self.bootstrap_replicates < 5000:
                raise ValueError("formal V4.23 runs require at least 5000 bootstrap replicates")


def _query_key_series(frame: pd.DataFrame) -> pd.Series:
    columns = [
        column
        for column in ("dataset_id", "assay_context", "query_id")
        if column in frame.columns
    ]
    if "query_id" not in columns:
        raise ValueError("score table is missing query_id")
    values = frame[columns].astype("string").fillna("<NA>")
    return values.agg("|".join, axis=1)


def _stable_fraction(value: str, seed: int) -> float:
    digest = hashlib.sha256(f"v4.23|{seed}|{value}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def assign_v423_split_roles(
    scores: pd.DataFrame,
    config: V423ConformalRiskControlConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create the strict query-exclusive model-train/calibration/evaluation split.

    V4.19 was fitted only on ``is_development_train`` rows.  Those rows remain
    ``model_train`` and are never read by conformal/LTT calibration.  Queries
    that were external to V4.19 are split without labels into calibration and
    evaluation roles.  This is the only score-generation mode supported by
    V4.23: a frozen model evaluated on two disjoint held-out subsets.
    """

    required = {"dataset_id", "query_id", "is_development_train", "label_status", "label_value"}
    missing = sorted(required - set(scores.columns))
    if missing:
        raise ValueError(f"score table is missing split-contract columns: {missing}")
    out = scores.copy()
    out["_v423_query_key"] = _query_key_series(out)
    if "candidate_denominator_complete" in out.columns:
        out["v423_denominator_complete"] = (
            out["candidate_denominator_complete"].fillna(False).astype(bool)
        )
        denominator_mode = "explicit_input_field"
    else:
        out["v423_denominator_complete"] = out["dataset_id"].isin(
            FROZEN_COMPLETE_DENOMINATOR_DATASETS
        )
        denominator_mode = "frozen_source_registry"
    role_consistency = out.groupby("_v423_query_key", sort=False)["is_development_train"].nunique()
    if (role_consistency > 1).any():
        raise ValueError("a query spans both V4.19 development and held-out roles")
    query_is_train = (
        out[["_v423_query_key", "is_development_train"]]
        .drop_duplicates("_v423_query_key")
        .set_index("_v423_query_key")["is_development_train"]
        .astype(bool)
    )
    query_roles: dict[str, str] = {}
    for query_key, is_train in query_is_train.items():
        if bool(is_train):
            query_roles[str(query_key)] = "model_train"
        else:
            fraction = _stable_fraction(str(query_key), config.random_seed)
            query_roles[str(query_key)] = (
                "calibration" if fraction < config.calibration_fraction else "evaluation"
            )
    out["v423_split_role"] = out["_v423_query_key"].map(query_roles)
    out["v423_score_generation_mode"] = "frozen_v419_model_holdout"
    out["v423_score_model_saw_query_label"] = out["v423_split_role"].eq("model_train")
    role_by_query = out.groupby("_v423_query_key", sort=False)["v423_split_role"].nunique()
    if (role_by_query != 1).any():
        raise ValueError("query-level split-role exclusivity failed")
    role_queries = {
        role: sorted(out.loc[out["v423_split_role"].eq(role), "_v423_query_key"].unique())
        for role in ("model_train", "calibration", "evaluation")
    }
    if set(role_queries["model_train"]) & set(role_queries["calibration"]):
        raise ValueError("model-train/calibration query overlap")
    if set(role_queries["model_train"]) & set(role_queries["evaluation"]):
        raise ValueError("model-train/evaluation query overlap")
    if set(role_queries["calibration"]) & set(role_queries["evaluation"]):
        raise ValueError("calibration/evaluation query overlap")
    def fingerprint(values: list[str]) -> str:
        return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()
    audit = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "score_generation_mode": "frozen_v419_model_holdout",
        "split_seed": config.random_seed,
        "calibration_fraction": config.calibration_fraction,
        "label_object": config.label_object,
        "denominator_contract_mode": denominator_mode,
        "frozen_complete_denominator_datasets": list(FROZEN_COMPLETE_DENOMINATOR_DATASETS),
        "calibration_evaluation_incomplete_denominator_query_count": int(
            out.loc[
                out["v423_split_role"].isin(["calibration", "evaluation"])
                & ~out["v423_denominator_complete"],
                "_v423_query_key",
            ].nunique()
        ),
        "query_counts": {role: len(values) for role, values in role_queries.items()},
        "query_fingerprints": {role: fingerprint(values) for role, values in role_queries.items()},
        "query_roles_disjoint": True,
        "calibration_labels_used_for_model_fit": False,
        "evaluation_labels_used_for_model_fit": False,
    }
    return out, audit


def _valid_query_groups(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    groups: list[tuple[str, pd.DataFrame]] = []
    group_column = "_v423_query_key" if "_v423_query_key" in frame.columns else "query_id"
    eligible = frame["label_status"].isin(["positive", "assayed_nonhit"])
    if "v423_denominator_complete" in frame.columns:
        eligible &= frame["v423_denominator_complete"].fillna(False).astype(bool)
    supervised = frame.loc[eligible].copy()
    for query_id, group in supervised.groupby(group_column, sort=False):
        if group["label_value"].max() < 1 or group["label_value"].min() > 0:
            continue
        groups.append((str(query_id), group))
    return groups


def _query_score_records(frame: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """Per-query score records used by both the coverage and risk-control paths.

    The primary label object is explicitly ``any_assayed_positive``.  Candidate
    logits are converted to query-softmax probabilities; conformity is the
    maximum probability among assayed-positive genes.  Therefore the coverage
    event is ``prediction_set intersects assayed_positive_set``.  It is not an
    all-causal-gene coverage statement.
    """

    rows: list[dict[str, Any]] = []
    for query_id, group in _valid_query_groups(frame):
        scores = pd.to_numeric(group[score_col], errors="coerce").to_numpy(float)
        if not np.isfinite(scores).all():
            continue
        labels = group["label_value"].to_numpy(int)
        shifted = scores - float(np.max(scores))
        exp_scores = np.exp(np.clip(shifted, -745.0, 0.0))
        probabilities = exp_scores / float(exp_scores.sum())
        ordered = np.sort(probabilities)
        top_probability = float(ordered[-1])
        top_probability_gap = (
            float(ordered[-1] - ordered[-2]) if ordered.size > 1 else float(ordered[-1])
        )
        top_is_positive = bool(labels[int(np.argmax(probabilities))] == 1)
        positive_probabilities = probabilities[labels == 1]
        rows.append(
            {
                "query_id": query_id,
                "candidate_count": int(len(group)),
                "probabilities": probabilities,
                "labels": labels,
                "positive_gene_count": int((labels == 1).sum()),
                "assayed_nonhit_count": int((labels == 0).sum()),
                "positive_conformity_score": float(positive_probabilities.max()),
                "top_probability": top_probability,
                "confidence": top_probability_gap,
                "top_is_positive": top_is_positive,
                "label_object": LABEL_OBJECT,
                "coverage_event": "prediction_set_intersects_assayed_positive_set",
            }
        )
    return pd.DataFrame(rows)


def _conformal_threshold_from_records(records: pd.DataFrame, target_coverage: float) -> float:
    if records.empty:
        return math.nan
    positive_max = records["positive_conformity_score"].to_numpy(float)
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
        set_size = int(np.sum(row.probabilities >= threshold))
        rows.append(
            {
                "query_id": row.query_id,
                "candidate_count": int(row.candidate_count),
                "set_size": set_size,
                "covered": bool(row.positive_conformity_score >= threshold),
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


def _ensure_v423_roles(
    scores: pd.DataFrame,
    config: V423ConformalRiskControlConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if "v423_split_role" not in scores.columns:
        return assign_v423_split_roles(scores, config)
    out = scores.copy()
    if "_v423_query_key" not in out.columns:
        out["_v423_query_key"] = _query_key_series(out)
    if "v423_denominator_complete" not in out.columns:
        if "candidate_denominator_complete" in out.columns:
            out["v423_denominator_complete"] = (
                out["candidate_denominator_complete"].fillna(False).astype(bool)
            )
        else:
            out["v423_denominator_complete"] = out["dataset_id"].isin(
                FROZEN_COMPLETE_DENOMINATOR_DATASETS
            )
    allowed = {"model_train", "calibration", "evaluation"}
    observed = set(out["v423_split_role"].dropna().astype(str))
    if not observed <= allowed:
        raise ValueError(f"invalid v423_split_role values: {sorted(observed - allowed)}")
    per_query = out.groupby("_v423_query_key", sort=False)["v423_split_role"].nunique()
    if (per_query != 1).any():
        raise ValueError("a query has mixed v423_split_role values")
    train = set(out.loc[out["v423_split_role"].eq("model_train"), "_v423_query_key"])
    calibration = set(out.loc[out["v423_split_role"].eq("calibration"), "_v423_query_key"])
    evaluation = set(out.loc[out["v423_split_role"].eq("evaluation"), "_v423_query_key"])
    if train & calibration or train & evaluation or calibration & evaluation:
        raise ValueError("V4.23 query roles are not disjoint")
    if "v423_score_model_saw_query_label" in out.columns:
        leaked = out.loc[
            out["v423_split_role"].isin(["calibration", "evaluation"])
            & out["v423_score_model_saw_query_label"].astype(bool)
        ]
        if not leaked.empty:
            raise ValueError("calibration/evaluation query labels were seen by the score model")
    audit = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "score_generation_mode": "preassigned_frozen_model_holdout",
        "query_counts": {
            "model_train": len(train),
            "calibration": len(calibration),
            "evaluation": len(evaluation),
        },
        "query_roles_disjoint": True,
        "calibration_labels_used_for_model_fit": False,
        "evaluation_labels_used_for_model_fit": False,
        "label_object": config.label_object,
    }
    return out, audit


def _mondrian_calibration_subset(scores: pd.DataFrame, mask: pd.Series) -> tuple[pd.DataFrame, str]:
    """Return same-stratum calibration rows; never fabricate a Mondrian fallback."""

    calibration_role = scores["v423_split_role"].eq("calibration")
    stratified = scores.loc[calibration_role & mask]
    if len(stratified) > 0:
        return stratified, "mondrian_stratified"
    return scores.iloc[0:0].copy(), "not_identifiable_missing_mondrian_calibration"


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

    scores, split_audit = _ensure_v423_roles(scores, config)
    rows: list[dict[str, Any]] = []
    strata = _all_strata(scores)
    for method, columns in METHODS.items():
        score_col = columns["score_col"]
        if score_col not in scores.columns:
            continue
        for stratum, mask in strata.items():
            calibration, calibration_mode = _mondrian_calibration_subset(scores, mask)
            evaluation = scores.loc[scores["v423_split_role"].eq("evaluation") & mask]
            calibration_records = _query_score_records(calibration, score_col)
            evaluation_records = _query_score_records(evaluation, score_col)
            base_row = {
                "method": method,
                "method_role": columns["role"],
                "stratum": stratum,
                "is_primary_stratum": stratum in config.primary_strata,
                "score_column": score_col,
                "target_coverage": config.target_coverage,
                "label_object": config.label_object,
                "coverage_event": "prediction_set_intersects_assayed_positive_set",
                "calibration_mode": calibration_mode,
                "calibration_query_count": int(len(calibration_records)),
                "evaluation_query_count": int(len(evaluation_records)),
                "split_contract_status": split_audit["status"],
            }
            if (
                len(calibration_records) < config.min_calibration_query_count
                or len(evaluation_records) < config.min_evaluation_query_count
            ):
                reason = (
                    "NOT_IDENTIFIABLE_MISSING_MONDRIAN_CALIBRATION"
                    if len(calibration_records) < config.min_calibration_query_count
                    else "NOT_IDENTIFIABLE_INSUFFICIENT_EVALUATION_QUERIES"
                )
                rows.append(
                    {
                        **base_row,
                        "status": reason,
                        "threshold": math.nan,
                        "formal_coverage_guarantee_eligible": False,
                        "no_empirical_coverage_violation_detected": False,
                    }
                )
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
            no_empirical_violation = bool(violation_pvalue >= config.guarantee_check_alpha)
            rows.append(
                {
                    **base_row,
                    "status": "VALID_CONDITIONAL_ON_EXCHANGEABILITY",
                    "threshold": threshold,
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
                    "formal_coverage_guarantee_eligible": True,
                    "no_empirical_coverage_violation_detected": no_empirical_violation,
                }
            )
    return pd.DataFrame(rows)


def _binary_kl(a: float, b: float) -> float:
    a = min(max(a, 1e-12), 1 - 1e-12)
    b = min(max(b, 1e-12), 1 - 1e-12)
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


def _hoeffding_bentkus_pvalue(
    risk_hat: float | None = None,
    target_risk: float = 0.20,
    n: int = 0,
    *,
    wrong_count: int | None = None,
) -> float:
    """Hoeffding-Bentkus combined p-value for H0: true risk >= target_risk.

    Follows Bates et al. 2021 ("Distribution-Free, Risk-Controlling Prediction
    Sets") and Angelopoulos et al. 2021 ("Learn Then Test"). Rejecting H0 at
    level ``delta`` for a single candidate lambda, after Bonferroni correction
    across the lambda grid, gives ``P(risk(lambda_hat) > target_risk) <= delta``.
    """

    if n <= 0:
        return 1.0
    if wrong_count is None:
        if risk_hat is None or not np.isfinite(risk_hat):
            return 1.0
        wrong_count = int(round(float(risk_hat) * n))
    if wrong_count < 0 or wrong_count > n:
        raise ValueError("wrong_count must be between 0 and n")
    risk_hat = float(wrong_count / n)
    if risk_hat >= target_risk:
        return 1.0
    p_hoeffding = math.exp(-n * _binary_kl(risk_hat, target_risk))
    p_bentkus = math.e * float(stats.binom.cdf(wrong_count, n, target_risk))
    return float(min(1.0, p_hoeffding, p_bentkus))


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
    grid = np.asarray(config.lambda_grid, dtype=float)
    grid_size = int(grid.size)
    family_cells = (
        len(REGISTERED_TRACK_B_SOURCES)
        * len(config.primary_strata)
        * len(METHODS)
        * grid_size
    )
    adjusted_budget = config.risk_control_delta / family_cells
    rows: list[dict[str, Any]] = []
    for lam in grid:
        retained = calibration_records.loc[calibration_records["confidence"] >= lam]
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
        wrong_count = int((~retained["top_is_positive"].astype(bool)).sum())
        p_value = _hoeffding_bentkus_pvalue(
            target_risk=config.target_selective_risk,
            n=n_retained,
            wrong_count=wrong_count,
        )
        rows.append(
            {
                "lambda": float(lam),
                "n_retained_calibration": n_retained,
                "wrong_count_calibration": wrong_count,
                "risk_hat": risk_hat,
                "p_value": p_value,
                "adjusted_pvalue_budget": adjusted_budget,
                "passes": bool(p_value <= adjusted_budget),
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
        "adjusted_pvalue_budget": adjusted_budget,
        "table": table,
    }


def build_selective_risk_control(
    scores: pd.DataFrame,
    config: V423ConformalRiskControlConfig,
) -> pd.DataFrame:
    """Sec. 2.2: apply Learn-then-Test lambda selection per method x stratum and
    check the realized selective risk on the disjoint evaluation split."""

    scores, split_audit = _ensure_v423_roles(scores, config)
    rows: list[dict[str, Any]] = []
    strata = _all_strata(scores)
    for method, columns in METHODS.items():
        score_col = columns["score_col"]
        if score_col not in scores.columns:
            continue
        for stratum, mask in strata.items():
            calibration, calibration_mode = _mondrian_calibration_subset(scores, mask)
            evaluation = scores.loc[scores["v423_split_role"].eq("evaluation") & mask]
            calibration_records = _query_score_records(calibration, score_col)
            evaluation_records = _query_score_records(evaluation, score_col)
            base_row = {
                "method": method,
                "method_role": columns["role"],
                "stratum": stratum,
                "is_primary_stratum": stratum in config.primary_strata,
                "score_column": score_col,
                "target_selective_risk": config.target_selective_risk,
                "risk_control_delta": config.risk_control_delta,
                "lambda_grid_size": len(config.lambda_grid),
                "lambda_grid": json.dumps(list(config.lambda_grid)),
                "calibration_mode": calibration_mode,
                "calibration_query_count": int(len(calibration_records)),
                "evaluation_query_count": int(len(evaluation_records)),
                "split_contract_status": split_audit["status"],
            }
            if (
                len(calibration_records) < config.min_calibration_query_count
                or len(evaluation_records) < config.min_evaluation_query_count
            ):
                reason = (
                    "NOT_IDENTIFIABLE_MISSING_MONDRIAN_CALIBRATION"
                    if len(calibration_records) < config.min_calibration_query_count
                    else "NOT_IDENTIFIABLE_INSUFFICIENT_EVALUATION_QUERIES"
                )
                rows.append(
                    {
                        **base_row,
                        "lambda_hat": math.nan,
                        "status": reason,
                        "n_retained_eval": 0,
                        "abstention_fraction": math.nan,
                        "realized_selective_risk": math.nan,
                        "formal_selective_risk_control_eligible": False,
                        "no_empirical_risk_violation_detected": False,
                    }
                )
                continue
            selection = select_risk_controlling_lambda(calibration_records, config)
            lam = selection["lambda_hat"]
            if not np.isfinite(lam):
                rows.append(
                    {
                        **base_row,
                        "lambda_hat": math.nan,
                        "status": "NO_VALID_LAMBDA",
                        "n_retained_eval": 0,
                        "abstention_fraction": math.nan,
                        "realized_selective_risk": math.nan,
                        "formal_selective_risk_control_eligible": False,
                        "no_empirical_risk_violation_detected": False,
                    }
                )
                continue
            retained_eval = evaluation_records.loc[evaluation_records["confidence"] >= lam]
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
                    "formal_selective_risk_control_eligible": True,
                    "no_empirical_risk_violation_detected": bool(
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
    """Require the complete frozen method×stratum registry.

    Formal eligibility comes from the split contract and the calibrated
    algorithm.  Evaluation-set binomial tests remain descriptive diagnostics
    and never create a guarantee.
    """

    expected = {(method, stratum) for method in METHODS for stratum in config.primary_strata}
    coverage_primary = (
        coverage_frontier.loc[coverage_frontier["is_primary_stratum"]].copy()
        if not coverage_frontier.empty
        else coverage_frontier
    )
    risk_primary = (
        risk_frontier.loc[risk_frontier["is_primary_stratum"]].copy()
        if not risk_frontier.empty
        else risk_frontier
    )
    coverage_cells = (
        set(zip(coverage_primary["method"], coverage_primary["stratum"], strict=False))
        if not coverage_primary.empty
        else set()
    )
    risk_cells = (
        set(zip(risk_primary["method"], risk_primary["stratum"], strict=False))
        if not risk_primary.empty
        else set()
    )
    coverage_complete = coverage_cells == expected
    risk_complete = risk_cells == expected
    coverage_ok = bool(
        coverage_complete
        and coverage_primary["formal_coverage_guarantee_eligible"].fillna(False).all()
    )
    risk_ok = bool(
        risk_complete
        and risk_primary["formal_selective_risk_control_eligible"].fillna(False).all()
    )
    coverage_no_violation = bool(
        coverage_complete
        and coverage_primary["no_empirical_coverage_violation_detected"].fillna(False).all()
    )
    risk_no_violation = bool(
        risk_complete
        and risk_primary["no_empirical_risk_violation_detected"].fillna(False).all()
    )
    return {
        "formal_coverage_guarantee_eligible": coverage_ok,
        "formal_selective_risk_control_eligible": risk_ok,
        "formal_guarantee_eligible": bool(coverage_ok and risk_ok),
        "coverage_registry_complete": coverage_complete,
        "risk_registry_complete": risk_complete,
        "no_empirical_coverage_violation_detected": coverage_no_violation,
        "no_empirical_risk_violation_detected": risk_no_violation,
        "coverage_checks_evaluated": int(len(coverage_primary)),
        "risk_checks_evaluated": int(len(risk_primary)),
        "expected_check_count_each_endpoint": len(expected),
        "missing_coverage_cells": sorted(f"{m}|{s}" for m, s in expected - coverage_cells),
        "missing_risk_cells": sorted(f"{m}|{s}" for m, s in expected - risk_cells),
        "guarantee_scope": "finite_sample_conditional_on_exchangeability_and_frozen_split_contract",
    }


def matched_guarantee_set_efficiency(
    scores: pd.DataFrame,
    config: V423ConformalRiskControlConfig,
) -> pd.DataFrame:
    """Sec. 2.3/4: matched-guarantee-coverage efficiency comparison, primary vs
    baseline, with Bonferroni-corrected bootstrap CIs across the pre-registered
    primary strata."""

    scores, _ = _ensure_v423_roles(scores, config)
    strata = build_strata(scores)
    strata["overall"] = pd.Series(True, index=scores.index)
    alpha_fw = config.family_wise_alpha / (
        len(REGISTERED_TRACK_B_SOURCES) * len(EFFICIENCY_ENDPOINTS) * len(config.primary_strata)
    )
    rng = np.random.default_rng(config.random_seed)
    rows: list[dict[str, Any]] = []
    for stratum in config.primary_strata:
        if stratum not in strata:
            continue
        mask = strata[stratum]
        calibration, calibration_mode = _mondrian_calibration_subset(scores, mask)
        evaluation = scores.loc[scores["v423_split_role"].eq("evaluation") & mask]
        baseline_col = METHODS[BASELINE_METHOD]["score_col"]
        primary_col = METHODS[PRIMARY_METHOD]["score_col"]
        baseline_threshold = _conformal_threshold_from_records(
            _query_score_records(calibration, baseline_col), config.target_coverage
        )
        primary_threshold = _conformal_threshold_from_records(
            _query_score_records(calibration, primary_col), config.target_coverage
        )
        calibration_query_count = len(_query_score_records(calibration, baseline_col))
        evaluation_query_count = len(_query_score_records(evaluation, baseline_col))
        if (
            calibration_query_count < config.min_calibration_query_count
            or evaluation_query_count < config.min_evaluation_query_count
            or not (np.isfinite(baseline_threshold) and np.isfinite(primary_threshold))
        ):
            rows.append(
                {
                    "stratum": stratum,
                    "is_primary_stratum": True,
                    "status": "NOT_IDENTIFIABLE_INCOMPLETE_CALIBRATION_OR_EVALUATION",
                    "calibration_mode": calibration_mode,
                    "query_count": evaluation_query_count,
                    "matched_guarantee_efficiency_pass": False,
                }
            )
            continue
        baseline_table = _set_table_from_score_records(
            _query_score_records(evaluation, baseline_col), baseline_threshold
        ).set_index("query_id")
        primary_table = _set_table_from_score_records(
            _query_score_records(evaluation, primary_col), primary_threshold
        ).set_index("query_id")
        common = primary_table.join(baseline_table, lsuffix="_primary", rsuffix="_baseline", how="inner")
        if len(common) < config.min_evaluation_query_count:
            rows.append(
                {
                    "stratum": stratum,
                    "is_primary_stratum": True,
                    "status": "NOT_IDENTIFIABLE_INSUFFICIENT_COMMON_QUERIES",
                    "calibration_mode": calibration_mode,
                    "query_count": int(len(common)),
                    "matched_guarantee_efficiency_pass": False,
                }
            )
            continue
        baseline_coverage = float(common["covered_baseline"].mean())
        primary_coverage = float(common["covered_primary"].mean())
        coverage_diff_abs = float(abs(primary_coverage - baseline_coverage))
        baseline_sizes = common["set_size_baseline"].to_numpy(float)
        primary_sizes = common["set_size_primary"].to_numpy(float)
        bootstrap_index = rng.integers(
            0,
            len(common),
            size=(config.bootstrap_replicates, len(common)),
        )
        baseline_means = baseline_sizes[bootstrap_index].mean(axis=1)
        primary_means = primary_sizes[bootstrap_index].mean(axis=1)
        deltas = (primary_means - baseline_means).tolist()
        reductions = np.divide(
            baseline_means - primary_means,
            baseline_means,
            out=np.full_like(baseline_means, np.nan),
            where=baseline_means > 0,
        ).tolist()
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
                "status": "OK",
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
                "multiplicity_family_size": (
                    len(REGISTERED_TRACK_B_SOURCES)
                    * len(EFFICIENCY_ENDPOINTS)
                    * len(config.primary_strata)
                ),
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

    scores, _ = _ensure_v423_roles(scores, config)
    strata = build_strata(scores)
    strata["overall"] = pd.Series(True, index=scores.index)
    alpha_fw = config.family_wise_alpha / (
        len(REGISTERED_TRACK_B_SOURCES) * len(EFFICIENCY_ENDPOINTS) * len(config.primary_strata)
    )
    rng = np.random.default_rng(config.random_seed + 101)
    rows: list[dict[str, Any]] = []
    for stratum in config.primary_strata:
        if stratum not in strata:
            continue
        mask = strata[stratum]
        calibration, calibration_mode = _mondrian_calibration_subset(scores, mask)
        evaluation = scores.loc[scores["v423_split_role"].eq("evaluation") & mask]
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
            rows.append(
                {
                    "stratum": stratum,
                    "is_primary_stratum": True,
                    "status": "NO_VALID_LAMBDA_FOR_BOTH_METHODS",
                    "calibration_mode": calibration_mode,
                    "query_count": int(len(_query_score_records(evaluation, baseline_col))),
                    "baseline_ltt_status": baseline_selection["status"],
                    "primary_ltt_status": primary_selection["status"],
                    "matched_guarantee_selective_efficiency_pass": False,
                }
            )
            continue
        baseline_eval = _query_score_records(evaluation, baseline_col).set_index("query_id")
        primary_eval = _query_score_records(evaluation, primary_col).set_index("query_id")
        common = primary_eval.join(baseline_eval, lsuffix="_primary", rsuffix="_baseline", how="inner")
        if len(common) < config.min_evaluation_query_count:
            rows.append(
                {
                    "stratum": stratum,
                    "is_primary_stratum": True,
                    "status": "NOT_IDENTIFIABLE_INSUFFICIENT_COMMON_QUERIES",
                    "calibration_mode": calibration_mode,
                    "query_count": int(len(common)),
                    "baseline_ltt_status": baseline_selection["status"],
                    "primary_ltt_status": primary_selection["status"],
                    "matched_guarantee_selective_efficiency_pass": False,
                }
            )
            continue
        baseline_retained = common["confidence_baseline"] >= baseline_lambda
        primary_retained = common["confidence_primary"] >= primary_lambda
        baseline_answered = baseline_retained.to_numpy(float)
        primary_answered = primary_retained.to_numpy(float)
        bootstrap_index = rng.integers(
            0,
            len(common),
            size=(config.bootstrap_replicates, len(common)),
        )
        baseline_abstention = 1.0 - baseline_answered[bootstrap_index].mean(axis=1)
        primary_abstention = 1.0 - primary_answered[bootstrap_index].mean(axis=1)
        abstention_deltas = (primary_abstention - baseline_abstention).tolist()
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
                "status": "OK",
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
                "baseline_ltt_status": baseline_selection["status"],
                "primary_ltt_status": primary_selection["status"],
                "family_wise_alpha_used": alpha_fw,
                "multiplicity_family_size": (
                    len(REGISTERED_TRACK_B_SOURCES)
                    * len(EFFICIENCY_ENDPOINTS)
                    * len(config.primary_strata)
                ),
                "bootstrap_replicates": config.bootstrap_replicates,
                "delta_abstention_fraction_ci_low": abst_low,
                "delta_abstention_fraction_ci_high": abst_high,
                "matched_guarantee_selective_efficiency_pass": bool(
                    baseline_selection["status"] == "OK"
                    and primary_selection["status"] == "OK"
                    and np.isfinite(abst_high)
                    and abst_high < 0
                ),
            }
        )
    return pd.DataFrame(rows)


def build_decision(
    guarantee_validity: dict[str, Any],
    set_efficiency: pd.DataFrame,
    selective_efficiency: pd.DataFrame,
    config: V423ConformalRiskControlConfig,
    registered_source_checklist: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Sec. 5 decision tree: Track B efficiency-claim candidate, continued Track
    B search, Track B termination/conversion to the Track A framework paper, or
    an implementation-validity failure."""

    set_pass_strata = (
        sorted(
            set_efficiency.loc[
                set_efficiency["matched_guarantee_efficiency_pass"].fillna(False)
                & set_efficiency["stratum"].isin(PRIMARY_STRATA),
                "stratum",
            ].astype(str)
        )
        if not set_efficiency.empty
        else []
    )
    selective_pass_strata = (
        sorted(
            selective_efficiency.loc[
                selective_efficiency["matched_guarantee_selective_efficiency_pass"], "stratum"
            ].loc[selective_efficiency["stratum"].isin(PRIMARY_STRATA)].astype(str)
        )
        if not selective_efficiency.empty
        else []
    )
    formal_coverage_eligible = bool(
        guarantee_validity.get(
            "formal_coverage_guarantee_eligible",
            guarantee_validity.get("coverage_guarantee_validated", False),
        )
    )
    formal_risk_eligible = bool(
        guarantee_validity.get(
            "formal_selective_risk_control_eligible",
            guarantee_validity.get("selective_risk_guarantee_validated", False),
        )
    )
    formal_guarantee_eligible = bool(
        guarantee_validity.get(
            "formal_guarantee_eligible",
            guarantee_validity.get("guarantee_validated", False),
        )
    )
    checklist = registered_source_checklist or {
        source: ("COMPLETED" if source == config.track_b_source_id else "PENDING")
        for source in REGISTERED_TRACK_B_SOURCES
    }
    sources_exhausted = bool(
        set(checklist) == set(REGISTERED_TRACK_B_SOURCES)
        and all(checklist[source] == "COMPLETED" for source in REGISTERED_TRACK_B_SOURCES)
    )
    source_registered = config.track_b_source_id in REGISTERED_TRACK_B_SOURCES
    eligible_set_pass_strata = set_pass_strata if formal_coverage_eligible else []
    eligible_selective_pass_strata = selective_pass_strata if formal_risk_eligible else []
    eligible_efficiency_pass_strata = sorted(
        set(eligible_set_pass_strata) | set(eligible_selective_pass_strata)
    )
    claim_set_pass_strata = eligible_set_pass_strata if source_registered else []
    claim_selective_pass_strata = eligible_selective_pass_strata if source_registered else []
    claim_efficiency_pass_strata = sorted(
        set(claim_set_pass_strata) | set(claim_selective_pass_strata)
    )
    if claim_efficiency_pass_strata:
        decision = "V4_23_TRACK_B_EFFICIENCY_CLAIM_CANDIDATE"
    elif sources_exhausted:
        decision = "V4_23_TRACK_B_TERMINATED_CONVERT_TO_TRACK_A_FRAMEWORK_PAPER"
    elif not formal_coverage_eligible:
        decision = "V4_23_FORMAL_SET_COVERAGE_NOT_IDENTIFIABLE_TRACK_B_CONTINUES"
    elif not formal_risk_eligible:
        decision = "V4_23_SET_COVERAGE_ELIGIBLE_SELECTIVE_RISK_NOT_IDENTIFIABLE_TRACK_B_CONTINUES"
    else:
        decision = "V4_23_VALIDITY_CONFIRMED_NO_EFFICIENCY_INCREMENT_TRACK_B_CONTINUES"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": decision,
        "track_b_source_id": config.track_b_source_id,
        "track_b_source_registered": source_registered,
        "registered_source_checklist": checklist,
        "track_b_sources_exhausted": sources_exhausted,
        "formal_coverage_guarantee_eligible": formal_coverage_eligible,
        "formal_selective_risk_control_eligible": formal_risk_eligible,
        "formal_guarantee_eligible": formal_guarantee_eligible,
        "set_efficiency_pass_strata_raw": set_pass_strata,
        "selective_efficiency_pass_strata_raw": selective_pass_strata,
        "formal_endpoint_eligible_set_efficiency_strata": eligible_set_pass_strata,
        "formal_endpoint_eligible_selective_efficiency_strata": eligible_selective_pass_strata,
        "set_efficiency_pass_strata": claim_set_pass_strata,
        "selective_efficiency_pass_strata": claim_selective_pass_strata,
        "diagnostic_matched_guarantee_efficiency_pass_any_primary_stratum": bool(
            eligible_efficiency_pass_strata
        ),
        "matched_guarantee_efficiency_pass_any_primary_stratum": bool(
            claim_efficiency_pass_strata
        ),
        "performance_claim_allowed": False,
        "family_wise_alpha": config.family_wise_alpha,
        "guarantee_check_alpha": config.guarantee_check_alpha,
        "bootstrap_replicates": config.bootstrap_replicates,
        "min_calibration_query_count": config.min_calibration_query_count,
        "min_evaluation_query_count": config.min_evaluation_query_count,
        "family_wise_alpha_per_hypothesis": config.family_wise_alpha
        / (len(REGISTERED_TRACK_B_SOURCES) * len(EFFICIENCY_ENDPOINTS) * len(PRIMARY_STRATA)),
        "multiplicity_family_size": (
            len(REGISTERED_TRACK_B_SOURCES) * len(EFFICIENCY_ENDPOINTS) * len(PRIMARY_STRATA)
        ),
        "n_primary_strata": len(PRIMARY_STRATA),
        "gate_parameters": {
            "target_coverage": config.target_coverage,
            "matched_coverage_tolerance": config.matched_coverage_tolerance,
            "target_selective_risk": config.target_selective_risk,
            "risk_control_delta": config.risk_control_delta,
            "lambda_grid": list(config.lambda_grid),
            "guarantee_check_alpha": config.guarantee_check_alpha,
            "primary_strata": list(config.primary_strata),
        },
        "claim_boundary": [
            "V4.23 does not retrain the V4.19 model; it evaluates a frozen score table only.",
            "Formal set-coverage eligibility is conditional on the frozen split/lineage contract "
            "and exchangeability; empirical non-rejection does not validate the guarantee.",
            "Selective-risk eligibility additionally requires a non-trivial LTT lambda for every "
            "required method-by-primary-stratum cell; NO_VALID_LAMBDA is not an implementation bug.",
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
- Formal coverage guarantee eligible (conditional on exchangeability): `{decision["formal_coverage_guarantee_eligible"]}`
- Formal selective-risk control eligible: `{decision["formal_selective_risk_control_eligible"]}`
- Matched-guarantee efficiency pass (any primary stratum): `{decision["matched_guarantee_efficiency_pass_any_primary_stratum"]}`
- Set-efficiency pass strata: `{decision["set_efficiency_pass_strata"]}`
- Selective-efficiency pass strata: `{decision["selective_efficiency_pass_strata"]}`
- Family-wise alpha / per-hypothesis alpha: `{decision["family_wise_alpha"]}` / `{decision["family_wise_alpha_per_hypothesis"]}`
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


def _registered_source_checklist(source_ids: set[str]) -> dict[str, str]:
    return {
        source: ("COMPLETED" if source in source_ids else "PENDING")
        for source in REGISTERED_TRACK_B_SOURCES
    }


def read_track_b_ledger(ledger_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if ledger_dir.exists():
        for path in sorted(ledger_dir.glob("*.json")):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(value, dict) and value.get("track_b_source_id") in REGISTERED_TRACK_B_SOURCES:
                entries.append(value)
    by_source: dict[str, list[dict[str, Any]]] = {source: [] for source in REGISTERED_TRACK_B_SOURCES}
    for entry in entries:
        by_source[str(entry["track_b_source_id"])].append(entry)
    duplicate_sources = sorted(source for source, values in by_source.items() if len(values) > 1)
    completed = {source for source, values in by_source.items() if len(values) == 1}
    checklist = _registered_source_checklist(completed)
    summary = {
        "registered_source_checklist": checklist,
        "exhaustion_derived_from_checklist": bool(
            not duplicate_sources and all(value == "COMPLETED" for value in checklist.values())
        ),
        "duplicate_source_runs": duplicate_sources,
        "entry_count": len(entries),
        "ledger_complete_and_unique": bool(
            not duplicate_sources and all(value == "COMPLETED" for value in checklist.values())
        ),
    }
    return entries, summary


def _write_track_b_ledger_entry(
    output: Path,
    decision: dict[str, Any],
    config: V423ConformalRiskControlConfig,
    *,
    input_fingerprint: str = "",
) -> None:
    source_ids = {config.track_b_source_id} if config.track_b_source_id in REGISTERED_TRACK_B_SOURCES else set()
    checklist = _registered_source_checklist(source_ids)
    ledger = {
        "schema_version": SCHEMA_VERSION,
        "preregistration": "docs/v4_23_conformal_risk_control_preregistration_20260711.md",
        "track_b_source_id": config.track_b_source_id,
        "track_b_source_registered": config.track_b_source_id in REGISTERED_TRACK_B_SOURCES,
        "input_fingerprint": input_fingerprint,
        "registered_source_checklist": checklist,
        "exhaustion_derived_from_checklist": bool(
            all(value == "COMPLETED" for value in checklist.values())
        ),
        "overall_decision": decision["overall_decision"],
        "formal_guarantee_eligible": decision.get("formal_guarantee_eligible", False),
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
    if config.track_b_source_id in REGISTERED_TRACK_B_SOURCES:
        config.ledger_dir.mkdir(parents=True, exist_ok=True)
        existing = list(config.ledger_dir.glob(f"{config.track_b_source_id}__*.json"))
        if existing:
            raise FileExistsError(
                f"registered Track B source already has a ledger entry: {config.track_b_source_id}"
            )
        fingerprint = input_fingerprint or "no_input_fingerprint"
        entry_path = config.ledger_dir / f"{config.track_b_source_id}__{fingerprint[:16]}.json"
        _write_json(entry_path, ledger)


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


def _write_method_contract_manifest(
    output: Path,
    config: V423ConformalRiskControlConfig,
) -> None:
    project_root = Path(__file__).resolve().parents[4]
    paths = [
        Path(__file__).resolve(),
        project_root / "workflow" / "scripts" / "run_v4_23_conformal_risk_control.py",
        project_root / "docs" / "v4_23_conformal_risk_control_preregistration_20260711.md",
        config.v419_output_dir / "v4_19_model_artifact.json",
    ]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"method-contract files are missing: {missing}")
    frozen_parameters = {
        "target_coverage": config.target_coverage,
        "matched_coverage_tolerance": config.matched_coverage_tolerance,
        "target_selective_risk": config.target_selective_risk,
        "risk_control_delta": config.risk_control_delta,
        "lambda_grid": list(config.lambda_grid),
        "family_wise_alpha": config.family_wise_alpha,
        "registered_track_b_sources": list(REGISTERED_TRACK_B_SOURCES),
        "efficiency_endpoints": list(EFFICIENCY_ENDPOINTS),
        "primary_strata": list(PRIMARY_STRATA),
        "label_object": config.label_object,
        "frozen_complete_denominator_datasets": list(FROZEN_COMPLETE_DENOMINATOR_DATASETS),
        "random_seed": config.random_seed,
        "calibration_fraction": config.calibration_fraction,
    }
    protocol_sha256 = hashlib.sha256(
        json.dumps(frozen_parameters, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    _write_json(
        output / "v4_23_method_contract_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": protocol_sha256,
            "frozen_parameters": frozen_parameters,
            "files": [
                {
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
                for path in paths
            ],
        },
    )


def run_v4_23_conformal_risk_control(
    config: V423ConformalRiskControlConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V4.23 output directory already exists and is non-empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    scores = read_scores(
        V420DecompositionGateConfig(
            v417_output_dir=config.v417_output_dir,
            v419_output_dir=config.v419_output_dir,
        )
    )
    if "_v419_alignment_mode" not in scores.columns or scores["_v419_alignment_mode"].eq(
        "unavailable_no_valid_key"
    ).any():
        raise ValueError("V4.19 query scores are unavailable or not safely aligned")
    model_artifact_path = config.v419_output_dir / "v4_19_model_artifact.json"
    if not model_artifact_path.exists():
        raise FileNotFoundError(model_artifact_path)
    model_artifact = json.loads(model_artifact_path.read_text(encoding="utf-8"))
    if model_artifact.get("heldout_used_for_training_or_tuning") is not False:
        raise ValueError("V4.19 artifact does not prove held-out labels were excluded from fitting")
    training_query_keys = sorted(
        _query_key_series(scores.loc[scores["is_development_train"].astype(bool)]).unique()
    )
    observed_training_fingerprint = hashlib.sha256(
        "\n".join(training_query_keys).encode("utf-8")
    ).hexdigest()
    artifact_training_fingerprint = model_artifact.get("model_training_query_fingerprint")
    if not artifact_training_fingerprint:
        raise ValueError(
            "V4.19 artifact lacks model_training_query_fingerprint; rerun V4.19 with the "
            "auditable score-lineage contract before formal V4.23 evaluation"
        )
    if artifact_training_fingerprint != observed_training_fingerprint:
        raise ValueError("V4.19 model-training query fingerprint does not match the score table")
    scores, split_audit = assign_v423_split_roles(scores, config)
    input_hashes = [
        sha256_file(config.v417_output_dir / "v4_17_calibrated_score_table.parquet"),
        sha256_file(config.v419_output_dir / "v4_19_score_table.parquet"),
        sha256_file(model_artifact_path),
    ]
    input_fingerprint = hashlib.sha256("|".join(input_hashes).encode("utf-8")).hexdigest()
    split_audit["model_artifact_path"] = str(model_artifact_path)
    split_audit["model_artifact_sha256"] = input_hashes[-1]
    split_audit["input_fingerprint"] = input_fingerprint
    _write_json(output / "v4_23_split_contract_audit.json", split_audit)
    (
        scores[["_v423_query_key", "v423_split_role"]]
        .drop_duplicates()
        .sort_values(["v423_split_role", "_v423_query_key"], kind="mergesort")
        .to_csv(output / "v4_23_query_split_registry.tsv", sep="\t", index=False)
    )
    coverage_frontier = build_mondrian_conformal_sets(scores, config)
    risk_frontier = build_selective_risk_control(scores, config)
    guarantee_validity = summarize_guarantee_validity(coverage_frontier, risk_frontier, config)
    set_efficiency = matched_guarantee_set_efficiency(scores, config)
    selective_efficiency = matched_guarantee_selective_efficiency(scores, config)
    ledger_entries, ledger_summary = read_track_b_ledger(config.ledger_dir)
    completed_sources = {str(entry["track_b_source_id"]) for entry in ledger_entries}
    if config.track_b_source_id in REGISTERED_TRACK_B_SOURCES:
        if config.track_b_source_id in completed_sources:
            raise FileExistsError(
                f"registered Track B source already ran under this pre-registration: {config.track_b_source_id}"
            )
        completed_sources.add(config.track_b_source_id)
    checklist = _registered_source_checklist(completed_sources)
    if ledger_summary["duplicate_source_runs"]:
        checklist = {source: "DUPLICATE_INVALID" if source in ledger_summary["duplicate_source_runs"] else value for source, value in checklist.items()}
    decision = build_decision(
        guarantee_validity,
        set_efficiency,
        selective_efficiency,
        config,
        registered_source_checklist=checklist,
    )

    coverage_frontier.to_csv(output / "v4_23_mondrian_conformal_coverage_frontier.tsv", sep="\t", index=False)
    risk_frontier.to_csv(output / "v4_23_selective_risk_control_frontier.tsv", sep="\t", index=False)
    set_efficiency.to_csv(output / "v4_23_matched_guarantee_set_efficiency.tsv", sep="\t", index=False)
    selective_efficiency.to_csv(
        output / "v4_23_matched_guarantee_selective_efficiency.tsv", sep="\t", index=False
    )
    _write_json(output / "v4_23_guarantee_validity_summary.json", guarantee_validity)
    _write_json(output / "v4_23_gate_decision.json", decision)
    _write_report(output, decision, coverage_frontier, risk_frontier, set_efficiency, selective_efficiency)
    _write_track_b_ledger_entry(
        output,
        decision,
        config,
        input_fingerprint=input_fingerprint,
    )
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
    _write_method_contract_manifest(output, config)
    _freeze_manifest(output)
    return _json_safe(decision)
