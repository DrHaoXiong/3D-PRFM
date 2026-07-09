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

from rpfm.inference import V3ResidualModelArtifact
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest

from .v3_phase4b import (
    ARTIFACT_RESIDUAL_GROUPS,
    DEFAULT_GWAS_PILOT_ROOT,
    DEFAULT_OUTPUT_DIR as DEFAULT_PHASE4B_OUTPUT_DIR,
    DEFAULT_SIGNAL_ALPHA,
    DEFAULT_SIGNAL_QC,
    DEFAULT_V3_MODEL,
    DIRECT_RESIDUAL_GROUPS,
    RESIDUAL_GROUPS,
    _entropy,
    _feature_contributions,
    _load_signal_alpha,
    _read_required_pair_scores,
)


DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_phase4b_sanity_audit_20260628"
)
DEFAULT_SPIKE_SIZE = 3.0
SHIFT_TV_THRESHOLD = 0.01


@dataclass(frozen=True)
class Phase4bSanityInputs:
    gwas_pilot_root: Path = DEFAULT_GWAS_PILOT_ROOT
    phase4b_root: Path = DEFAULT_PHASE4B_OUTPUT_DIR
    signal_alpha: Path = DEFAULT_SIGNAL_ALPHA
    signal_qc: Path = DEFAULT_SIGNAL_QC
    model: Path = DEFAULT_V3_MODEL
    output_dir: Path = DEFAULT_OUTPUT_DIR
    random_seed: int = 20260628
    spike_size: float = DEFAULT_SPIKE_SIZE
    shift_tv_threshold: float = SHIFT_TV_THRESHOLD


def now_utc() -> str:
    return datetime.now(UTC).isoformat()


def _softmax_by_variant(frame: pd.DataFrame, score_col: str) -> pd.Series:
    scores = pd.to_numeric(frame[score_col], errors="coerce").fillna(-1e300)
    grouped = frame["variant_id"].astype(str)
    shifted = scores - scores.groupby(grouped, sort=False).transform("max")
    weights = np.exp(shifted.clip(lower=-745, upper=709))
    denominators = pd.Series(weights, index=frame.index).groupby(grouped, sort=False).transform("sum")
    probabilities = pd.Series(weights, index=frame.index) / denominators
    return probabilities.fillna(0.0)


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


def _scenario_metrics(
    pair_scores: pd.DataFrame,
    signal_alpha: pd.DataFrame,
    *,
    scenario: str,
    score_col: str,
    mask: pd.Series | None = None,
) -> pd.DataFrame:
    frame = pair_scores.loc[mask.fillna(False)].copy() if mask is not None else pair_scores.copy()
    if frame.empty:
        return pd.DataFrame()
    frame["scenario_probability"] = _softmax_by_variant(frame, score_col)
    frame["scenario_baseline_probability"] = _softmax_by_variant(frame, "baseline_score")
    merged = frame.merge(signal_alpha, on="variant_id", how="inner", sort=False)
    if merged.empty:
        return pd.DataFrame()
    merged["baseline_probability_mass"] = (
        merged.alpha_retained_norm * merged.scenario_baseline_probability
    )
    merged["scenario_probability_mass"] = merged.alpha_retained_norm * merged.scenario_probability
    records = []
    for signal_id, group in merged.groupby("signal_id", sort=False):
        baseline = group.groupby("gene_id", sort=False).baseline_probability_mass.sum().to_dict()
        scenario_values = (
            group.groupby("gene_id", sort=False).scenario_probability_mass.sum().to_dict()
        )
        tv, js = _distribution_metrics(baseline, scenario_values)
        baseline_top = max(baseline, key=baseline.get) if baseline else None
        scenario_top = max(scenario_values, key=scenario_values.get) if scenario_values else None
        alpha = signal_alpha.loc[signal_alpha.signal_id.eq(signal_id)]
        covered_variants = set(group.variant_id.astype(str))
        covered_alpha = float(alpha.loc[alpha.variant_id.isin(covered_variants), "alpha_retained_norm"].sum())
        records.append(
            {
                "scenario": scenario,
                "signal_id": signal_id,
                "baseline_top_gene": baseline_top,
                "scenario_top_gene": scenario_top,
                "top_gene_changed": bool(baseline_top != scenario_top),
                "TV_distance": tv,
                "JS_divergence": js,
                "entropy_baseline": _entropy(pd.Series(baseline)),
                "entropy_scenario": _entropy(pd.Series(scenario_values)),
                "entropy_reduction": _entropy(pd.Series(baseline)) - _entropy(pd.Series(scenario_values)),
                "covered_alpha_mass": covered_alpha,
                "candidate_gene_count": int(group.gene_id.nunique()),
                "candidate_pair_count": int(len(group)),
            }
        )
    return pd.DataFrame(records)


def _summarize_scenario(metrics: pd.DataFrame, *, threshold: float) -> dict[str, Any]:
    if metrics.empty:
        return {
            "n_signals": 0,
            "top_gene_changed_signals": 0,
            "high_shift_signals": 0,
            "median_TV": math.nan,
            "max_TV": math.nan,
            "median_JS": math.nan,
            "median_covered_alpha_mass": math.nan,
        }
    return {
        "n_signals": int(metrics.signal_id.nunique()),
        "top_gene_changed_signals": int(metrics.top_gene_changed.sum()),
        "high_shift_signals": int(metrics.TV_distance.gt(threshold).sum()),
        "median_TV": float(metrics.TV_distance.median()),
        "max_TV": float(metrics.TV_distance.max()),
        "median_JS": float(metrics.JS_divergence.median()),
        "median_covered_alpha_mass": float(metrics.covered_alpha_mass.median()),
    }


def _permute_within_groups(values: np.ndarray, groups: pd.Series, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    output = np.empty_like(values, dtype=float)
    for positions in pd.Series(np.arange(len(values))).groupby(groups.astype(str), sort=False).groups.values():
        idx = np.asarray(list(positions), dtype=int)
        output[idx] = rng.permutation(values[idx])
    return output


def _bin_series(values: pd.Series, bins: int = 5) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").fillna(-1.0)
    if numeric.nunique(dropna=False) <= 1:
        return pd.Series(0, index=values.index)
    return pd.qcut(numeric.rank(method="first"), q=bins, labels=False, duplicates="drop").fillna(0)


def _numeric_column(frame: pd.DataFrame, name: str, default: float) -> pd.Series:
    if name in frame.columns:
        return pd.to_numeric(frame[name], errors="coerce").fillna(default)
    return pd.Series(default, index=frame.index)


def _permute_within_degree_coverage_bins(
    values: np.ndarray,
    frame: pd.DataFrame,
    seed: int,
) -> np.ndarray:
    degree_bin = _bin_series(_numeric_column(frame, "promoter_degree_percentile", 0.0))
    coverage_bin = _bin_series(_numeric_column(frame, "coverage_score", 1.0))
    assay_bin = _bin_series(_numeric_column(frame, "assay_quality", 1.0))
    groups = degree_bin.astype(str) + "|" + coverage_bin.astype(str) + "|" + assay_bin.astype(str)
    return _permute_within_groups(values, groups, seed)


def _contribution_sums(pair_scores: pd.DataFrame, model: V3ResidualModelArtifact) -> pd.DataFrame:
    residual = _feature_contributions(
        pair_scores, model.residual_model, RESIDUAL_GROUPS, prefix="residual"
    )
    direct = residual[[column for column in DIRECT_RESIDUAL_GROUPS if column in residual]].sum(axis=1)
    artifact = residual[[column for column in ARTIFACT_RESIDUAL_GROUPS if column in residual]].sum(axis=1)
    all_non_intercept = residual[
        [column for column in RESIDUAL_GROUPS if column in residual]
    ].sum(axis=1)
    return pd.DataFrame(
        {
            "direct_residual_contribution": direct,
            "artifact_residual_contribution": artifact,
            "non_intercept_residual_contribution": all_non_intercept,
            "residual_intercept": residual.get("residual_intercept", 0.0),
        }
    )


def _isolation_audit(pair_scores: pd.DataFrame) -> dict[str, Any]:
    baseline = pd.to_numeric(pair_scores.baseline_score, errors="coerce").fillna(0.0)
    gate = pd.to_numeric(pair_scores.direct_gate, errors="coerce").fillna(0.0)
    residual = pd.to_numeric(pair_scores.residual_delta, errors="coerce").fillna(0.0)
    final = pd.to_numeric(pair_scores.final_score, errors="coerce").fillna(0.0)
    formula_error = (final - (baseline + gate * residual)).abs()
    no_direct = gate.eq(0.0)
    no_direct_error = (final.loc[no_direct] - baseline.loc[no_direct]).abs()
    r_sum = pair_scores.assign(_prob=pd.to_numeric(pair_scores.r_given_variant, errors="coerce").fillna(0.0))
    r_error = (r_sum.groupby("variant_id")._prob.sum() - 1.0).abs()
    b_error = (
        pair_scores.assign(
            _prob=pd.to_numeric(pair_scores.baseline_r_given_variant, errors="coerce").fillna(0.0)
        )
        .groupby("variant_id")
        ._prob.sum()
        - 1.0
    ).abs()
    columns = set(pair_scores.columns)
    suspicious_columns = sorted(
        column
        for column in columns
        if any(token in column.lower() for token in ("assignability", "tiered", "v1", "v2"))
    )
    return {
        "formula_max_abs_error": float(formula_error.max()),
        "formula_p99_abs_error": float(formula_error.quantile(0.99)),
        "no_direct_rows": int(no_direct.sum()),
        "no_direct_equality_max_abs_error": float(no_direct_error.max() if not no_direct_error.empty else 0.0),
        "direct_gate_min": float(gate.min()),
        "direct_gate_max": float(gate.max()),
        "r_given_variant_sum_max_error": float(r_error.max()),
        "baseline_r_given_variant_sum_max_error": float(b_error.max()),
        "suspicious_v1_v2_columns": suspicious_columns,
        "invariants_pass": bool(
            formula_error.max() <= 1e-10
            and (no_direct_error.max() if not no_direct_error.empty else 0.0) <= 1e-12
            and gate.min() >= 0.0
            and gate.max() <= 1.0
            and r_error.max() <= 1e-10
            and b_error.max() <= 1e-10
            and not suspicious_columns
        ),
    }


def _decision(
    isolation: dict[str, Any],
    scenario_summary: pd.DataFrame,
    null_summary: pd.DataFrame,
    candidate_summary: pd.DataFrame,
    spike_metrics: pd.DataFrame,
    *,
    threshold: float,
) -> dict[str, Any]:
    scenario = scenario_summary.set_index("scenario").to_dict(orient="index")
    original = scenario.get("original", {})
    no_artifact = scenario.get("no_artifact_residual_features", {})
    artifact_only = scenario.get("artifact_only_residual_features", {})
    direct_only = scenario.get("direct_only_residual_features", {})
    spike_high = int(spike_metrics.TV_distance.gt(threshold).sum()) if not spike_metrics.empty else 0
    spike_top = int(spike_metrics.top_gene_changed.sum()) if not spike_metrics.empty else 0
    original_high = int(original.get("high_shift_signals", 0) or 0)
    no_artifact_high = int(no_artifact.get("high_shift_signals", 0) or 0)
    artifact_only_high = int(artifact_only.get("high_shift_signals", 0) or 0)
    direct_only_high = int(direct_only.get("high_shift_signals", 0) or 0)
    null_max_high = int(null_summary.high_shift_signals.max()) if not null_summary.empty else 0
    direct_universe = candidate_summary.loc[candidate_summary.scenario.eq("direct_supported_only")]
    direct_universe_high = (
        int(direct_universe.iloc[0].high_shift_signals) if not direct_universe.empty else 0
    )
    status = "METHOD_NOT_READY_NONSPECIFIC_OR_ARTIFACT_LIKELY"
    reasons: list[str] = []
    if not isolation["invariants_pass"]:
        status = "PIPELINE_BUG_OR_CONTAMINATION_SUSPECT"
        reasons.append("v3 score isolation invariants failed")
    else:
        reasons.append("v3 score isolation invariants passed")
    if spike_high >= 3:
        reasons.append("oracle direct spike-in is detectable by the Phase 4b metric stack")
    else:
        status = "EVALUATION_METHOD_SUSPECT"
        reasons.append("oracle direct spike-in produced fewer than three high-shift signals")
    if original_high > 0 and no_artifact_high < max(1, original_high // 2):
        reasons.append("artifact-feature ablation removes most original high-shift tail")
    else:
        reasons.append("artifact-feature ablation does not remove most original high-shift tail")
    if artifact_only_high >= direct_only_high:
        reasons.append("artifact-only residual scenario is at least as active as direct-only residual scenario")
    else:
        reasons.append("direct-only residual scenario is more active than artifact-only residual scenario")
    if null_max_high >= max(1, original_high // 2):
        reasons.append("matched/permutation null controls remain comparable to original shift tail")
    else:
        reasons.append("null controls are clearly weaker than original shift tail")
    if direct_universe_high >= 3:
        reasons.append("direct-supported-only candidate universe exposes a residual-active subset")
    else:
        reasons.append("direct-supported-only candidate universe does not expose a robust residual-active subset")
    return {
        "phase": "Phase 4b-sanity: Residual Artifact and Evaluation Contamination Audit",
        "overall_decision": status,
        "claim_boundary": {
            "no_performance_claim": True,
            "no_training_or_tuning": True,
            "diagnostic_only": True,
        },
        "key_counts": {
            "original_high_shift_signals": original_high,
            "no_artifact_high_shift_signals": no_artifact_high,
            "artifact_only_high_shift_signals": artifact_only_high,
            "direct_only_high_shift_signals": direct_only_high,
            "oracle_spikein_high_shift_signals": spike_high,
            "oracle_spikein_top_gene_changed_signals": spike_top,
            "max_null_high_shift_signals": null_max_high,
            "direct_supported_only_high_shift_signals": direct_universe_high,
        },
        "assessments": {
            "contamination": (
                "no_v1_v2_score_path_contamination_detected"
                if isolation["invariants_pass"]
                else "v3_isolation_failed"
            ),
            "evaluation_stack": (
                "oracle_spikein_detectable"
                if spike_high >= 3
                else "oracle_spikein_not_detected"
            ),
            "residual_specificity": (
                "null_or_artifact_controls_comparable_to_original"
                if null_max_high >= max(1, original_high // 2) or artifact_only_high >= direct_only_high
                else "original_stronger_than_null_and_artifact_controls"
            ),
        },
        "isolation_invariants_pass": bool(isolation["invariants_pass"]),
        "reasons": reasons,
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    isolation: dict[str, Any],
    scenario_summary: pd.DataFrame,
    null_summary: pd.DataFrame,
    candidate_summary: pd.DataFrame,
) -> None:
    lines = [
        "# Phase 4b-sanity residual artifact and contamination audit",
        "",
        f"Decision: `{decision['overall_decision']}`",
        "",
        "This audit checks whether the Phase 4b NO-GO could be caused by v1/v2 contamination, "
        "residual artifact features, candidate-universe dilution, or an insensitive evaluation stack. "
        "It does not train, tune, or claim performance.",
        "",
        "## Gate decision",
        "",
        "```json",
        json.dumps(decision, indent=2, sort_keys=True),
        "```",
        "",
        "## V3 isolation audit",
        "",
        "```json",
        json.dumps(isolation, indent=2, sort_keys=True),
        "```",
        "",
        "## Residual ablation scenarios",
        "",
        scenario_summary.to_markdown(index=False),
        "",
        "## Null controls",
        "",
        null_summary.to_markdown(index=False),
        "",
        "## Candidate universe sensitivity",
        "",
        candidate_summary.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "- If isolation passes, the observed failure is unlikely to be a simple v1/v2 score-path contamination.",
        "- If artifact-only or null scenarios resemble the original, the residual artifact is not specific enough.",
        "- If oracle spike-in is detectable, Phase 4b can detect a direct residual signal when one exists.",
        "- If direct-supported-only sensitivity remains weak, candidate-universe dilution is not the only explanation.",
        "",
    ]
    (output / "phase4b_sanity_contamination_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def run_phase4b_sanity_audit(
    config: Phase4bSanityInputs,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    gwas_root = Path(config.gwas_pilot_root)
    pair_scores = _read_required_pair_scores(gwas_root / "v3_gwas_pair_score_decomposition.parquet")
    signal_alpha = _load_signal_alpha(config)  # type: ignore[arg-type]
    model = V3ResidualModelArtifact.from_json(config.model)
    isolation = _isolation_audit(pair_scores)

    contributions = _contribution_sums(pair_scores, model)
    pair_scores = pd.concat([pair_scores.reset_index(drop=True), contributions], axis=1)
    gate = pd.to_numeric(pair_scores.direct_gate, errors="coerce").fillna(0.0)
    baseline = pd.to_numeric(pair_scores.baseline_score, errors="coerce").fillna(0.0)
    residual = pd.to_numeric(pair_scores.residual_delta, errors="coerce").fillna(0.0)
    direct_present = pd.to_numeric(
        pair_scores.get("direct_evidence_source_count", pd.Series(0.0, index=pair_scores.index)),
        errors="coerce",
    ).fillna(0.0).gt(0.0)
    conflict_penalty = np.where(_numeric_column(pair_scores, "evidence_conflict", 0.0).gt(0.0), 0.5, 1.0)
    quality_free_gate = (
        _numeric_column(pair_scores, "mapping_confidence", 1.0).clip(0.0, 1.0)
        * _numeric_column(pair_scores, "context_compatibility", 1.0).clip(0.0, 1.0)
        * conflict_penalty
    )
    quality_free_gate = pd.Series(quality_free_gate, index=pair_scores.index).where(direct_present, 0.0)
    artifact = pair_scores.artifact_residual_contribution
    direct = pair_scores.direct_residual_contribution
    pair_scores["score_original"] = pair_scores.final_score
    pair_scores["score_no_artifact_residual_features"] = baseline + gate * (residual - artifact)
    pair_scores["score_direct_only_residual_features"] = baseline + gate * direct
    pair_scores["score_artifact_only_residual_features"] = baseline + gate * artifact
    pair_scores["score_no_artifact_quality_free_gate"] = baseline + quality_free_gate * (residual - artifact)
    pair_scores["score_oracle_direct_spikein"] = baseline + float(config.spike_size) * direct_present.astype(float)

    original_shift = (pd.to_numeric(pair_scores.final_score, errors="coerce").fillna(0.0) - baseline).to_numpy(float)
    pair_scores["score_within_variant_shift_permutation"] = baseline + _permute_within_groups(
        original_shift, pair_scores.variant_id.astype(str), config.random_seed
    )
    pair_scores["score_degree_coverage_matched_shift_permutation"] = baseline + _permute_within_degree_coverage_bins(
        original_shift, pair_scores, config.random_seed + 1
    )
    direct_permuted = _permute_within_degree_coverage_bins(
        pair_scores.direct_residual_contribution.to_numpy(float), pair_scores, config.random_seed + 2
    )
    pair_scores["score_direct_source_permutation_artifact_preserved"] = baseline + gate * (
        direct_permuted + artifact + pair_scores.residual_intercept
    )

    scenario_names = [
        "original",
        "no_artifact_residual_features",
        "direct_only_residual_features",
        "artifact_only_residual_features",
        "no_artifact_quality_free_gate",
        "oracle_direct_spikein",
    ]
    null_names = [
        "within_variant_shift_permutation",
        "degree_coverage_matched_shift_permutation",
        "direct_source_permutation_artifact_preserved",
    ]
    candidate_masks = {
        "full_candidate_universe": None,
        "direct_supported_only": direct_present,
        "top5_baseline_only": _numeric_column(pair_scores, "baseline_rank", 99).le(5),
        "direct_or_top5_baseline": direct_present
        | _numeric_column(pair_scores, "baseline_rank", 99).le(5),
        "abc_available_only": _numeric_column(pair_scores, "abc_missing", 1.0).eq(0.0),
    }

    scenario_frames = [
        _scenario_metrics(
            pair_scores,
            signal_alpha,
            scenario=name,
            score_col=f"score_{name}",
        )
        for name in scenario_names
    ]
    null_frames = [
        _scenario_metrics(pair_scores, signal_alpha, scenario=name, score_col=f"score_{name}")
        for name in null_names
    ]
    candidate_frames = [
        _scenario_metrics(
            pair_scores,
            signal_alpha,
            scenario=name,
            score_col="score_original",
            mask=mask,
        )
        for name, mask in candidate_masks.items()
    ]
    scenario_metrics = pd.concat([frame for frame in scenario_frames if not frame.empty], ignore_index=True)
    null_metrics = pd.concat([frame for frame in null_frames if not frame.empty], ignore_index=True)
    candidate_metrics = pd.concat(
        [frame for frame in candidate_frames if not frame.empty], ignore_index=True
    )
    scenario_summary = pd.DataFrame(
        [
            {"scenario": name, **_summarize_scenario(frame, threshold=config.shift_tv_threshold)}
            for name, frame in zip(scenario_names, scenario_frames, strict=True)
        ]
    )
    null_summary = pd.DataFrame(
        [
            {"scenario": name, **_summarize_scenario(frame, threshold=config.shift_tv_threshold)}
            for name, frame in zip(null_names, null_frames, strict=True)
        ]
    )
    candidate_summary = pd.DataFrame(
        [
            {"scenario": name, **_summarize_scenario(frame, threshold=config.shift_tv_threshold)}
            for (name, _), frame in zip(candidate_masks.items(), candidate_frames, strict=True)
        ]
    )
    spike_metrics = scenario_metrics.loc[scenario_metrics.scenario.eq("oracle_direct_spikein")]
    decision = _decision(
        isolation,
        scenario_summary,
        null_summary,
        candidate_summary,
        spike_metrics,
        threshold=config.shift_tv_threshold,
    )

    scenario_metrics.to_parquet(output / "sanity_signal_scenario_metrics.parquet", index=False)
    scenario_summary.to_parquet(output / "sanity_residual_ablation_summary.parquet", index=False)
    scenario_summary.to_csv(output / "sanity_residual_ablation_summary.tsv", sep="\t", index=False)
    null_metrics.to_parquet(output / "sanity_null_control_signal_metrics.parquet", index=False)
    null_summary.to_parquet(output / "sanity_null_control_summary.parquet", index=False)
    null_summary.to_csv(output / "sanity_null_control_summary.tsv", sep="\t", index=False)
    candidate_metrics.to_parquet(output / "sanity_candidate_universe_signal_metrics.parquet", index=False)
    candidate_summary.to_parquet(output / "sanity_candidate_universe_summary.parquet", index=False)
    candidate_summary.to_csv(output / "sanity_candidate_universe_summary.tsv", sep="\t", index=False)
    (output / "sanity_isolation_audit.json").write_text(
        json.dumps(isolation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "sanity_gate_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_report(output, decision, isolation, scenario_summary, null_summary, candidate_summary)
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": "3.0.0",
                "analysis": "phase4b_sanity_residual_artifact_contamination_audit",
                "gwas_pilot_root": str(config.gwas_pilot_root),
                "phase4b_root": str(config.phase4b_root),
                "random_seed": config.random_seed,
                "spike_size": config.spike_size,
                "shift_tv_threshold": config.shift_tv_threshold,
                "claim_boundary": "diagnostic_only_no_training_no_performance_claim",
            },
            input_paths=[
                gwas_root / "v3_gwas_pair_score_decomposition.parquet",
                gwas_root / "v3_gwas_signal_gene_distribution.parquet",
                gwas_root / "v3_gwas_signal_summary.parquet",
                Path(config.phase4b_root) / "phase4b_gate_decision.json",
                config.signal_alpha,
                config.signal_qc,
                config.model,
            ],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    script = (
        Path(__file__).resolve().parents[3]
        / "workflow"
        / "scripts"
        / "run_v3_phase4b_sanity_audit.py"
    )
    if script.exists():
        scripts = output / "scripts"
        scripts.mkdir(exist_ok=True)
        shutil.copy2(script, scripts / script.name)
    freeze_path = output / "sanity_freeze_manifest.json"
    freeze = {
        "schema_version": "3.0.0",
        "freeze_id": "v3_phase4b_sanity_audit_20260628",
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
