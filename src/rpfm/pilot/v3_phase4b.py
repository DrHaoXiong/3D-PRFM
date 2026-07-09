from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from rpfm.inference import LinearScoreModel, V3ResidualModelArtifact
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


DEFAULT_GWAS_PILOT_ROOT = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_gwas_integration_pilot_20260628"
)
DEFAULT_SIGNAL_ALPHA = Path(
    "/mnt/d/3D_RPFM/storage/processed/finemap/polyfun_ukbb_schema2/pilot_20260623/signal_alpha.parquet"
)
DEFAULT_SIGNAL_QC = Path(
    "/mnt/d/3D_RPFM/storage/processed/finemap/polyfun_ukbb_schema2/pilot_20260623/signal_qc.parquet"
)
DEFAULT_V3_MODEL = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_encode_re2g_residual_20260628/"
    "v3_encode_re2g_model_artifact.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_phase4b_residual_utility_20260628"
)

DISTAL_BP_THRESHOLD = 10_000
HIGH_RETAINED_ALPHA_THRESHOLD = 0.95
LOW_BASELINE_TOP_PROBABILITY = 0.50
SHIFT_TV_THRESHOLD = 0.01
ENTROPY_REDUCTION_THRESHOLD = 0.05


BASELINE_GROUPS = {
    "baseline_distance": (
        "distance_log1p_abs",
        "distance_rank",
        "nearest_tss",
    ),
    "baseline_abc": (
        "abc_score",
        "abc_missing",
        "abc_rank",
        "abc_relative_to_max",
    ),
    "baseline_promoter_tss": (
        "promoter_overlap",
        "within_2kb_tss",
        "promoter_proximal",
    ),
    "baseline_query_relative": (
        "baseline_minus_max_competitor",
        "baseline_rank_normalized",
        "baseline_top1_top2_gap",
    ),
}

RESIDUAL_GROUPS = {
    "delta_contact": (
        "contact_log1p",
        "pchic_score",
        "hic_score",
        "hichip_score",
        "contact_relative_rank",
    ),
    "delta_direct_e2g": (
        "ccre_gene_link",
        "enhancer_gene_link",
        "direct_evidence_source_count",
        "evidence_agreement",
    ),
    "delta_context": (
        "enhancer_activity_log1p",
        "promoter_activity_log1p",
        "activity_relative_rank",
        "context_compatibility",
    ),
    "delta_competition": (
        "promoter_degree_percentile",
        "evidence_conflict",
    ),
    "delta_coverage": (
        "coverage_score",
        "assay_quality",
        "mapping_confidence",
    ),
}

DIRECT_RESIDUAL_GROUPS = {"delta_contact", "delta_direct_e2g", "delta_context"}
ARTIFACT_RESIDUAL_GROUPS = {"delta_competition", "delta_coverage"}


PAIR_COLUMNS = sorted(
    {
        "variant_id",
        "gene_id",
        "abs_distance_to_tss",
        "ABC",
        "abc_missing",
        "promoter_degree_percentile",
        "direct_gate",
        "residual_delta",
        "baseline_score",
        "final_score",
        "baseline_rank",
        "final_rank",
        "r_given_variant",
        "baseline_r_given_variant",
        "direct_evidence_sources",
        *[feature for features in BASELINE_GROUPS.values() for feature in features],
        *[feature for features in RESIDUAL_GROUPS.values() for feature in features],
    }
)


@dataclass(frozen=True)
class Phase4bInputs:
    gwas_pilot_root: Path = DEFAULT_GWAS_PILOT_ROOT
    signal_alpha: Path = DEFAULT_SIGNAL_ALPHA
    signal_qc: Path = DEFAULT_SIGNAL_QC
    model: Path = DEFAULT_V3_MODEL
    output_dir: Path = DEFAULT_OUTPUT_DIR
    distal_bp_threshold: int = DISTAL_BP_THRESHOLD
    high_retained_alpha_threshold: float = HIGH_RETAINED_ALPHA_THRESHOLD
    low_baseline_top_probability: float = LOW_BASELINE_TOP_PROBABILITY
    shift_tv_threshold: float = SHIFT_TV_THRESHOLD
    entropy_reduction_threshold: float = ENTROPY_REDUCTION_THRESHOLD


def now_utc() -> str:
    return datetime.now(UTC).isoformat()


def _entropy(values: pd.Series) -> float:
    probabilities = pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(float)
    total = probabilities.sum()
    if total <= 0.0:
        return 0.0
    probabilities = probabilities / total
    active = probabilities > 0.0
    return float(-np.sum(probabilities[active] * np.log2(probabilities[active])))


def _top_probability(values: pd.Series) -> float:
    probabilities = pd.to_numeric(values, errors="coerce").fillna(0.0)
    total = float(probabilities.sum())
    if total <= 0.0:
        return 0.0
    return float(probabilities.max() / total)


def _feature_contributions(
    frame: pd.DataFrame,
    model: LinearScoreModel,
    groups: dict[str, tuple[str, ...]],
    *,
    prefix: str,
) -> pd.DataFrame:
    matrix = model.design_matrix(frame)
    coefficients = np.asarray(model.coefficients, dtype=float)
    feature_to_position = {name: index for index, name in enumerate(model.feature_names)}
    contributions = pd.DataFrame(index=frame.index)
    for group_name, features in groups.items():
        positions = [feature_to_position[name] for name in features if name in feature_to_position]
        if not positions:
            contributions[group_name] = 0.0
            continue
        contributions[group_name] = matrix[:, positions] @ coefficients[positions]
    contributions[f"{prefix}_intercept"] = float(model.intercept)
    return contributions


def _read_required_pair_scores(path: Path) -> pd.DataFrame:
    columns = pq.read_schema(path).names
    existing = [column for column in PAIR_COLUMNS if column in columns]
    return pd.read_parquet(path, columns=existing)


def _load_signal_alpha(config: Phase4bInputs) -> pd.DataFrame:
    signal_qc = pd.read_parquet(config.signal_qc)
    pass_signals = set(
        signal_qc.loc[signal_qc.signal_qc_status.astype(str).eq("PASS"), "signal_id"].astype(str)
    )
    signal_alpha = pd.read_parquet(
        config.signal_alpha,
        columns=["signal_id", "variant_id_grch38", "alpha_retained_norm", "variant_qc_status"],
    )
    signal_alpha = signal_alpha.loc[
        signal_alpha.signal_id.astype(str).isin(pass_signals)
        & signal_alpha.variant_qc_status.astype(str).eq("PASS")
        & pd.to_numeric(signal_alpha.alpha_retained_norm, errors="coerce").gt(0.0)
    ].copy()
    signal_alpha["signal_id"] = signal_alpha.signal_id.astype(str)
    signal_alpha["variant_id"] = signal_alpha.variant_id_grch38.astype(str)
    signal_alpha["alpha_retained_norm"] = pd.to_numeric(
        signal_alpha.alpha_retained_norm, errors="coerce"
    ).fillna(0.0)
    return signal_alpha[["signal_id", "variant_id", "alpha_retained_norm"]]


def _distribution_metrics(signal_gene: pd.DataFrame) -> pd.DataFrame:
    records = []
    for signal_id, group in signal_gene.groupby("signal_id", sort=False):
        baseline = group.baseline_probability
        final = group.final_probability
        entropy_baseline = _entropy(baseline)
        entropy_final = _entropy(final)
        records.append(
            {
                "signal_id": signal_id,
                "entropy_baseline": entropy_baseline,
                "entropy_final": entropy_final,
                "entropy_reduction": entropy_baseline - entropy_final,
                "baseline_top_probability": _top_probability(baseline),
                "final_top_probability": _top_probability(final),
                "candidate_gene_count": int(group.gene_id.nunique()),
            }
        )
    return pd.DataFrame(records)


def _source_attribution(series: pd.Series) -> str:
    values = series.dropna().astype(str)
    if values.empty:
        return "none"
    tokens: dict[str, int] = {}
    for value in values:
        for token in value.split(";"):
            token = token.strip()
            if token:
                tokens[token] = tokens.get(token, 0) + 1
    if not tokens:
        return "none"
    ordered = sorted(tokens.items(), key=lambda item: (-item[1], item[0]))
    return ";".join(f"{name}:{count}" for name, count in ordered[:5])


def _safe_weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(float)
    weight_array = pd.to_numeric(weights, errors="coerce").fillna(0.0).to_numpy(float)
    total = weight_array.sum()
    if total <= 0.0:
        return 0.0
    return float(np.average(numeric, weights=weight_array))


def _pair_signal_metrics(
    pair_scores: pd.DataFrame,
    signal_alpha: pd.DataFrame,
    model: V3ResidualModelArtifact,
    config: Phase4bInputs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = pair_scores.merge(signal_alpha, on="variant_id", how="inner", sort=False)
    merged["direct_supported_pair"] = pd.to_numeric(
        merged.direct_gate, errors="coerce"
    ).fillna(0.0).gt(0.0)
    merged["distal_pair"] = pd.to_numeric(
        merged.abs_distance_to_tss, errors="coerce"
    ).fillna(np.inf).gt(config.distal_bp_threshold)
    merged["abc_missing_pair"] = pd.to_numeric(
        merged.abc_missing, errors="coerce"
    ).fillna(1.0).gt(0.0)
    merged["pair_weight"] = merged.alpha_retained_norm * pd.to_numeric(
        merged.r_given_variant, errors="coerce"
    ).fillna(0.0)
    merged["baseline_pair_weight"] = merged.alpha_retained_norm * pd.to_numeric(
        merged.baseline_r_given_variant, errors="coerce"
    ).fillna(0.0)
    merged["abs_gated_residual"] = (
        pd.to_numeric(merged.direct_gate, errors="coerce").fillna(0.0)
        * pd.to_numeric(merged.residual_delta, errors="coerce").fillna(0.0).abs()
    )

    baseline_contrib = _feature_contributions(
        merged, model.baseline_model, BASELINE_GROUPS, prefix="baseline"
    )
    residual_contrib = _feature_contributions(
        merged, model.residual_model, RESIDUAL_GROUPS, prefix="residual"
    )
    direct_gate = pd.to_numeric(merged.direct_gate, errors="coerce").fillna(0.0)
    for column in residual_contrib.columns:
        residual_contrib[column] = residual_contrib[column] * direct_gate
    contribution_frame = pd.concat(
        [
            merged[
                [
                    "signal_id",
                    "variant_id",
                    "gene_id",
                    "alpha_retained_norm",
                    "pair_weight",
                    "baseline_pair_weight",
                    "direct_supported_pair",
                    "distal_pair",
                    "abc_missing_pair",
                    "promoter_degree_percentile",
                    "direct_evidence_sources",
                    "abs_gated_residual",
                ]
            ],
            baseline_contrib,
            residual_contrib,
        ],
        axis=1,
    )

    records = []
    residual_columns = list(residual_contrib.columns)
    non_intercept_residual = [column for column in residual_columns if column != "residual_intercept"]
    for signal_id, group in contribution_frame.groupby("signal_id", sort=False):
        weight = group.pair_weight
        baseline_weight = group.baseline_pair_weight
        residual_abs = {
            column: _safe_weighted_mean(group[column].abs(), weight)
            for column in residual_columns
        }
        residual_signed = {
            f"{column}_signed": _safe_weighted_mean(group[column], weight)
            for column in residual_columns
        }
        baseline_signed = {
            f"{column}_signed": _safe_weighted_mean(group[column], baseline_weight)
            for column in baseline_contrib.columns
        }
        denominator = sum(residual_abs[column] for column in non_intercept_residual)
        direct_numerator = sum(residual_abs[column] for column in DIRECT_RESIDUAL_GROUPS)
        artifact_numerator = sum(residual_abs[column] for column in ARTIFACT_RESIDUAL_GROUPS)
        top_group = (
            max(non_intercept_residual, key=lambda column: residual_abs[column])
            if non_intercept_residual
            else "none"
        )
        records.append(
            {
                "signal_id": signal_id,
                "candidate_pair_count": int(len(group)),
                "direct_supported_pair_fraction": float(group.direct_supported_pair.mean()),
                "distal_fraction": float(group.distal_pair.mean()),
                "ABC_missing_fraction": float(group.abc_missing_pair.mean()),
                "weighted_direct_supported_fraction": _safe_weighted_mean(
                    group.direct_supported_pair.astype(float), weight
                ),
                "weighted_distal_fraction": _safe_weighted_mean(
                    group.distal_pair.astype(float), weight
                ),
                "weighted_ABC_missing_fraction": _safe_weighted_mean(
                    group.abc_missing_pair.astype(float), weight
                ),
                "promoter_degree_weighted_mean": _safe_weighted_mean(
                    group.promoter_degree_percentile, weight
                ),
                "mean_abs_gated_residual": _safe_weighted_mean(group.abs_gated_residual, weight),
                "top_residual_attribution_group": top_group,
                "direct_residual_attribution_fraction": (
                    direct_numerator / denominator if denominator > 0.0 else 0.0
                ),
                "artifact_residual_attribution_fraction": (
                    artifact_numerator / denominator if denominator > 0.0 else 0.0
                ),
                "evidence_source_attribution": _source_attribution(group.direct_evidence_sources),
                **baseline_signed,
                **{f"{column}_abs": value for column, value in residual_abs.items()},
                **residual_signed,
            }
        )
    return pd.DataFrame(records), contribution_frame


def _top_gene_promoter_degree(pair_scores: pd.DataFrame, signal_table: pd.DataFrame) -> pd.DataFrame:
    records = []
    for row in signal_table.itertuples(index=False):
        top_gene = getattr(row, "final_top_gene", None)
        if top_gene is None or pd.isna(top_gene):
            continue
        signal_pairs = pair_scores.loc[
            (pair_scores.signal_id == row.signal_id) & (pair_scores.gene_id == top_gene)
        ]
        if signal_pairs.empty:
            continue
        records.append(
            {
                "signal_id": row.signal_id,
                "promoter_degree_top_gene": _safe_weighted_mean(
                    signal_pairs.promoter_degree_percentile, signal_pairs.pair_weight
                ),
            }
        )
    return pd.DataFrame(records)


def _ld_status(signal_qc: pd.DataFrame) -> pd.DataFrame:
    values = signal_qc.copy()
    values["signal_id"] = values.signal_id.astype(str)
    values["ld_stability"] = np.where(
        values.ld_qc_status.astype(str).str.startswith("PASS")
        & values.susie_converged.astype(bool)
        & values.signal_qc_status.astype(str).eq("PASS"),
        "primary_ld_pass_second_reference_not_available",
        "not_ld_stable_or_excluded",
    )
    return values[
        [
            "signal_id",
            "ld_qc_status",
            "shrinkage_tier",
            "selected_lambda",
            "susie_converged",
            "ld_stability",
            "cs_purity",
            "cs_coverage",
        ]
    ]


def _classify_signal(row: pd.Series) -> tuple[str, str]:
    top_group = str(row.get("top_residual_attribution_group", "none"))
    direct_fraction = float(row.get("direct_residual_attribution_fraction", 0.0) or 0.0)
    artifact_fraction = float(row.get("artifact_residual_attribution_fraction", 0.0) or 0.0)
    tv = float(row.get("TV_distance", 0.0) or 0.0)
    entropy_reduction = float(row.get("entropy_reduction", 0.0) or 0.0)
    top_changed = bool(row.get("top_gene_changed", False))
    direct_support = float(row.get("weighted_direct_supported_fraction", 0.0) or 0.0)
    distal = float(row.get("weighted_distal_fraction", 0.0) or 0.0)
    abc_missing = float(row.get("weighted_ABC_missing_fraction", 0.0) or 0.0)
    ld_stable = str(row.get("ld_stability", "")).startswith("primary_ld_pass")
    high_alpha = float(row.get("retained_alpha_mass", 0.0) or 0.0) >= HIGH_RETAINED_ALPHA_THRESHOLD

    if tv < SHIFT_TV_THRESHOLD and not top_changed and entropy_reduction < ENTROPY_REDUCTION_THRESHOLD:
        return (
            "baseline-equivalent",
            "Residual shift is below the preregistered diagnostic threshold and the top gene is unchanged.",
        )
    if artifact_fraction > direct_fraction and top_group in ARTIFACT_RESIDUAL_GROUPS:
        return (
            "artifact-likely",
            f"Shift is dominated by {top_group}, so promoter degree, coverage, or assay-depth artifacts are the primary concern.",
        )
    if (
        top_changed
        and direct_support >= 0.5
        and direct_fraction >= artifact_fraction
        and top_group in DIRECT_RESIDUAL_GROUPS
        and ld_stable
        and high_alpha
        and (distal >= 0.5 or abc_missing >= 0.5)
    ):
        return (
            "biologically plausible residual gain",
            f"Top gene changed with high direct support, stable primary LD, high retained alpha, and {top_group} as the leading residual source.",
        )
    return (
        "insufficient evidence",
        "The shift is measurable but lacks enough direct-supported, LD-stable, non-artifact evidence for a claim seed.",
    )


def _build_signal_shift_table(
    gwas_summary: pd.DataFrame,
    signal_gene: pd.DataFrame,
    signal_qc: pd.DataFrame,
    pair_metrics: pd.DataFrame,
) -> pd.DataFrame:
    table = gwas_summary.rename(
        columns={
            "top_gene_baseline": "baseline_top_gene",
            "top_gene_final": "final_top_gene",
            "tv_distance_baseline_final": "TV_distance",
            "js_divergence_baseline_final": "JS_divergence",
        }
    ).copy()
    table = table.merge(_distribution_metrics(signal_gene), on="signal_id", how="left")
    table = table.merge(_ld_status(signal_qc), on="signal_id", how="left", suffixes=("", "_qc"))
    table = table.merge(pair_metrics, on="signal_id", how="left")
    table["promoter_degree_top_gene"] = table["promoter_degree_weighted_mean"]
    classifications = table.apply(_classify_signal, axis=1, result_type="expand")
    table["manual_audit_category"] = classifications[0]
    table["manual_audit_sentence"] = classifications[1]
    ordered_columns = [
        "locus_id",
        "signal_id",
        "baseline_top_gene",
        "final_top_gene",
        "top_gene_changed",
        "TV_distance",
        "JS_divergence",
        "entropy_baseline",
        "entropy_final",
        "entropy_reduction",
        "baseline_top_probability",
        "final_top_probability",
        "retained_alpha_mass",
        "covered_alpha_mass",
        "ld_stability",
        "ld_qc_status",
        "shrinkage_tier",
        "selected_lambda",
        "direct_supported_pair_fraction",
        "weighted_direct_supported_fraction",
        "distal_fraction",
        "weighted_distal_fraction",
        "ABC_missing_fraction",
        "weighted_ABC_missing_fraction",
        "candidate_gene_count",
        "candidate_pair_count",
        "promoter_degree_top_gene",
        "promoter_degree_weighted_mean",
        "evidence_source_attribution",
        "mean_abs_gated_residual",
        "top_residual_attribution_group",
        "direct_residual_attribution_fraction",
        "artifact_residual_attribution_fraction",
        "manual_audit_category",
        "manual_audit_sentence",
    ]
    remaining = [column for column in table.columns if column not in ordered_columns]
    return table[[column for column in ordered_columns if column in table.columns] + remaining]


def _summarize_stratum(table: pd.DataFrame, name: str, mask: pd.Series) -> dict[str, Any]:
    stratum = table.loc[mask]
    background = table.loc[~mask]
    if stratum.empty:
        return {
            "stratum": name,
            "n_signals": 0,
            "background_n_signals": int(len(background)),
            "median_TV": math.nan,
            "background_median_TV": float(background.TV_distance.median()) if not background.empty else math.nan,
            "delta_median_TV": math.nan,
            "median_JS": math.nan,
            "background_median_JS": float(background.JS_divergence.median()) if not background.empty else math.nan,
            "delta_median_JS": math.nan,
            "top_gene_changed_rate": math.nan,
            "background_top_gene_changed_rate": (
                float(background.top_gene_changed.mean()) if not background.empty else math.nan
            ),
            "interpretation": "not_evaluable",
        }
    median_tv = float(stratum.TV_distance.median())
    background_tv = float(background.TV_distance.median()) if not background.empty else 0.0
    median_js = float(stratum.JS_divergence.median())
    background_js = float(background.JS_divergence.median()) if not background.empty else 0.0
    delta_tv = median_tv - background_tv
    delta_js = median_js - background_js
    interpretation = "residual_not_enriched"
    if delta_tv > 0.0 and delta_js > 0.0:
        interpretation = "residual_shift_enriched"
    if median_tv < SHIFT_TV_THRESHOLD:
        interpretation = "shift_small_even_if_enriched"
    return {
        "stratum": name,
        "n_signals": int(len(stratum)),
        "background_n_signals": int(len(background)),
        "median_TV": median_tv,
        "background_median_TV": background_tv,
        "delta_median_TV": delta_tv,
        "median_JS": median_js,
        "background_median_JS": background_js,
        "delta_median_JS": delta_js,
        "top_gene_changed_rate": float(stratum.top_gene_changed.mean()),
        "background_top_gene_changed_rate": (
            float(background.top_gene_changed.mean()) if not background.empty else math.nan
        ),
        "median_direct_supported_fraction": float(
            stratum.weighted_direct_supported_fraction.median()
        ),
        "median_distal_fraction": float(stratum.weighted_distal_fraction.median()),
        "median_ABC_missing_fraction": float(stratum.weighted_ABC_missing_fraction.median()),
        "interpretation": interpretation,
    }


def _stratum_table(table: pd.DataFrame, config: Phase4bInputs) -> pd.DataFrame:
    baseline_entropy_threshold = float(table.entropy_baseline.median())
    strata = {
        "direct-supported": table.weighted_direct_supported_fraction.gt(0.5),
        "distal": table.weighted_distal_fraction.gt(0.5),
        "ABC-missing": table.weighted_ABC_missing_fraction.gt(0.5),
        "multi-gene loci": table.candidate_gene_count.gt(5),
        "LD-stable": table.ld_stability.astype(str).str.startswith("primary_ld_pass"),
        "high retained-alpha mass": table.retained_alpha_mass.ge(
            config.high_retained_alpha_threshold
        ),
        "low baseline confidence": table.baseline_top_probability.lt(
            config.low_baseline_top_probability
        )
        | table.entropy_baseline.gt(baseline_entropy_threshold),
    }
    return pd.DataFrame(
        [_summarize_stratum(table, name, mask.fillna(False)) for name, mask in strata.items()]
    )


def _select_manual_audit(table: pd.DataFrame) -> pd.DataFrame:
    selected: dict[str, set[str]] = {}
    selected["top_gene_changed"] = set(table.loc[table.top_gene_changed, "signal_id"].astype(str))
    selected["TV_top10"] = set(table.nlargest(10, "TV_distance").signal_id.astype(str))
    selected["JS_top10"] = set(table.nlargest(10, "JS_divergence").signal_id.astype(str))
    selected["entropy_reduction_top10"] = set(
        table.nlargest(10, "entropy_reduction").signal_id.astype(str)
    )
    selected["residual_contribution_top10"] = set(
        table.nlargest(10, "mean_abs_gated_residual").signal_id.astype(str)
    )
    rows = []
    for signal_id in sorted(set().union(*selected.values())):
        row = table.loc[table.signal_id.astype(str).eq(signal_id)].iloc[0].to_dict()
        row["audit_reasons"] = ";".join(
            reason for reason, signals in selected.items() if signal_id in signals
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["manual_audit_category", "TV_distance"], ascending=[True, False], kind="stable"
    )


def _decide_gate(signal_table: pd.DataFrame, stratum_table: pd.DataFrame) -> dict[str, Any]:
    plausible = signal_table.manual_audit_category.eq("biologically plausible residual gain")
    artifact = signal_table.manual_audit_category.eq("artifact-likely")
    baseline_equivalent = signal_table.manual_audit_category.eq("baseline-equivalent")
    direct_stratum = stratum_table.loc[stratum_table.stratum.eq("direct-supported")]
    direct_enriched = False
    if not direct_stratum.empty:
        direct_enriched = bool(direct_stratum.iloc[0].delta_median_TV > 0.0)
    abc_or_distal_enriched = stratum_table.loc[
        stratum_table.stratum.isin(["distal", "ABC-missing"])
    ].delta_median_TV.gt(0.0).any()
    top_changed = int(signal_table.top_gene_changed.sum())
    high_shift = signal_table.TV_distance.gt(SHIFT_TV_THRESHOLD).sum()
    decision = "NO_GO"
    reasons: list[str] = []
    if plausible.sum() >= 3 and direct_enriched and abc_or_distal_enriched and artifact.sum() <= plausible.sum():
        decision = "GO"
        reasons.append("at_least_three_direct_supported_plausible_shift_signals")
    elif baseline_equivalent.mean() >= 0.5 and artifact.sum() < max(3, top_changed):
        decision = "PARTIAL_GO"
        reasons.append("residual_is_mostly_baseline_equivalent_but_diagnostic_outputs_are_stable")
    else:
        reasons.append("insufficient_direct_supported_nonartifact_shift_for_formal_evaluation")
    if plausible.sum() < 3:
        reasons.append("fewer_than_three_plausible_residual_gain_signals")
    if not direct_enriched:
        reasons.append("direct_supported_stratum_not_clearly_shift_enriched")
    if artifact.sum() > 0:
        reasons.append("artifact_likely_tail_present")
    return {
        "phase": "Phase 4b: Residual Utility Localization and Claim Viability Gate",
        "overall_decision": decision,
        "claim_boundary": {
            "no_performance_claim": True,
            "not_a_formal_v3_evaluation_sprint": True,
            "uses_existing_gwas_integration_pilot_outputs": True,
        },
        "counts": {
            "signals_evaluated": int(len(signal_table)),
            "top_gene_changed_signals": top_changed,
            "high_shift_signals_TV_gt_threshold": int(high_shift),
            "biologically_plausible_residual_gain": int(plausible.sum()),
            "artifact_likely": int(artifact.sum()),
            "baseline_equivalent": int(baseline_equivalent.sum()),
            "insufficient_evidence": int(
                signal_table.manual_audit_category.eq("insufficient evidence").sum()
            ),
        },
        "diagnostics": {
            "median_TV": float(signal_table.TV_distance.median()),
            "max_TV": float(signal_table.TV_distance.max()),
            "median_JS": float(signal_table.JS_divergence.median()),
            "max_JS": float(signal_table.JS_divergence.max()),
            "median_entropy_reduction": float(signal_table.entropy_reduction.median()),
            "direct_supported_stratum_delta_TV": (
                float(direct_stratum.iloc[0].delta_median_TV) if not direct_stratum.empty else math.nan
            ),
        },
        "reasons": reasons,
    }


def _write_manual_audit_report(
    output: Path,
    decision: dict[str, Any],
    manual: pd.DataFrame,
    strata: pd.DataFrame,
) -> None:
    lines = [
        "# Phase 4b residual utility localization manual audit",
        "",
        f"Decision: `{decision['overall_decision']}`",
        "",
        "This report localizes where the v3 gated residual changes GWAS-layer gene distributions. "
        "It is a claim-viability diagnostic, not a performance evaluation.",
        "",
        "## Gate decision",
        "",
        "```json",
        json.dumps(decision, indent=2, sort_keys=True),
        "```",
        "",
        "## Manual-audit signal tail",
        "",
    ]
    if manual.empty:
        lines.append("No manual-audit signals selected.")
    else:
        for row in manual.itertuples(index=False):
            lines.extend(
                [
                    f"### {row.signal_id}",
                    "",
                    f"- audit reasons: `{row.audit_reasons}`",
                    f"- category: `{row.manual_audit_category}`",
                    f"- baseline → final top gene: `{row.baseline_top_gene}` → `{row.final_top_gene}`",
                    f"- TV / JS: {row.TV_distance:.6g} / {row.JS_divergence:.6g}",
                    f"- entropy baseline/final/reduction: {row.entropy_baseline:.4g} / "
                    f"{row.entropy_final:.4g} / {row.entropy_reduction:.4g}",
                    f"- direct/distal/ABC-missing weighted fractions: "
                    f"{row.weighted_direct_supported_fraction:.3f} / "
                    f"{row.weighted_distal_fraction:.3f} / "
                    f"{row.weighted_ABC_missing_fraction:.3f}",
                    f"- residual source: `{row.top_residual_attribution_group}`; "
                    f"direct/artifact attribution fractions: "
                    f"{row.direct_residual_attribution_fraction:.3f} / "
                    f"{row.artifact_residual_attribution_fraction:.3f}",
                    f"- judgment: {row.manual_audit_sentence}",
                    "",
                ]
            )
    lines.extend(
        [
            "## Stratum summary",
            "",
            strata.to_markdown(index=False),
            "",
            "## Interpretation boundary",
            "",
            "- `biologically plausible residual gain` means a computational seed for follow-up, "
            "not verified biology.",
            "- `baseline-equivalent` means the v3 residual did not materially perturb the "
            "baseline gene distribution.",
            "- `artifact-likely` means the leading residual source is promoter degree, coverage, "
            "or assay-quality related.",
            "- `insufficient evidence` means abstain.",
            "",
        ]
    )
    (output / "phase4b_top_shift_manual_audit_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def _write_claim_report(output: Path, decision: dict[str, Any]) -> None:
    status = decision["overall_decision"]
    if status == "GO":
        summary = "Proceed to a formal preregistered v3 evaluation sprint."
    elif status == "PARTIAL_GO":
        summary = (
            "Do not claim performance increment. Continue only as an abstention/diagnostic "
            "or targeted follow-up sprint."
        )
    else:
        summary = (
            "Do not enter a formal performance-increment evaluation sprint from the current "
            "evidence."
        )
    lines = [
        "# Phase 4b claim viability report",
        "",
        f"Decision: `{status}`",
        "",
        summary,
        "",
        "## Reasons",
        "",
        *[f"- {reason}" for reason in decision["reasons"]],
        "",
        "## Boundary",
        "",
        "This phase does not train, tune, recalibrate, or claim GWAS target-assignment "
        "performance. It only localizes whether the frozen residual module creates "
        "non-artifactual, direct-supported distribution shifts worth evaluating formally.",
        "",
    ]
    (output / "phase4b_claim_viability_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def run_phase4b_residual_utility_gate(
    config: Phase4bInputs,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    gwas_root = Path(config.gwas_pilot_root)
    pair_scores = _read_required_pair_scores(gwas_root / "v3_gwas_pair_score_decomposition.parquet")
    signal_gene = pd.read_parquet(gwas_root / "v3_gwas_signal_gene_distribution.parquet")
    gwas_summary = pd.read_parquet(gwas_root / "v3_gwas_signal_summary.parquet")
    signal_qc = pd.read_parquet(config.signal_qc)
    signal_alpha = _load_signal_alpha(config)
    model = V3ResidualModelArtifact.from_json(config.model)

    pair_metrics, pair_contributions = _pair_signal_metrics(
        pair_scores, signal_alpha, model, config
    )
    signal_table = _build_signal_shift_table(gwas_summary, signal_gene, signal_qc, pair_metrics)
    top_degree = _top_gene_promoter_degree(pair_contributions, signal_table)
    if not top_degree.empty:
        signal_table = signal_table.drop(columns=["promoter_degree_top_gene"]).merge(
            top_degree, on="signal_id", how="left"
        )
        signal_table["promoter_degree_top_gene"] = signal_table[
            "promoter_degree_top_gene"
        ].fillna(signal_table["promoter_degree_weighted_mean"])
    strata = _stratum_table(signal_table, config)
    manual = _select_manual_audit(signal_table)
    decision = _decide_gate(signal_table, strata)

    signal_table.to_parquet(output / "phase4b_signal_level_shift_table.parquet", index=False)
    signal_table.to_csv(output / "phase4b_signal_level_shift_table.tsv", sep="\t", index=False)
    strata.to_parquet(output / "phase4b_stratum_shift_summary.parquet", index=False)
    strata.to_csv(output / "phase4b_stratum_shift_summary.tsv", sep="\t", index=False)
    pair_metrics.to_parquet(output / "phase4b_residual_attribution_decomposition.parquet", index=False)
    manual.to_parquet(output / "phase4b_manual_audit_signal_tail.parquet", index=False)
    pair_contributions.head(100_000).to_parquet(
        output / "phase4b_pair_contribution_sample.parquet", index=False
    )
    (output / "phase4b_gate_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_manual_audit_report(output, decision, manual, strata)
    _write_claim_report(output, decision)
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": "3.0.0",
                "analysis": "phase4b_residual_utility_localization",
                "gwas_pilot_root": str(config.gwas_pilot_root),
                "distal_bp_threshold": config.distal_bp_threshold,
                "high_retained_alpha_threshold": config.high_retained_alpha_threshold,
                "low_baseline_top_probability": config.low_baseline_top_probability,
                "shift_tv_threshold": config.shift_tv_threshold,
                "claim_boundary": "diagnostic_only_no_performance_claim",
            },
            input_paths=[
                gwas_root / "v3_gwas_pair_score_decomposition.parquet",
                gwas_root / "v3_gwas_signal_gene_distribution.parquet",
                gwas_root / "v3_gwas_signal_summary.parquet",
                config.signal_alpha,
                config.signal_qc,
                config.model,
            ],
            random_seed=20260628,
        ),
        output / "provenance.json",
    )
    script = Path(__file__).resolve().parents[3] / "workflow" / "scripts" / "run_v3_phase4b_residual_utility.py"
    if script.exists():
        scripts = output / "scripts"
        scripts.mkdir(exist_ok=True)
        shutil.copy2(script, scripts / script.name)
    freeze_path = output / "phase4b_freeze_manifest.json"
    freeze = {
        "schema_version": "3.0.0",
        "freeze_id": "v3_phase4b_residual_utility_20260628",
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
    freeze_path.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return decision
