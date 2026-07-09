from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rpfm.domain.v3_1 import _json_safe, _pearson, _sigmoid, now_utc
from rpfm.domain.v3_2 import (
    AUDIT_MODE_DEFAULTS,
    V32IdentifiabilityConfig,
    _distance_bin_matched_delta,
    _fit_logistic_delta,
    _load_model_b_scores,
    _matched_null_max_delta,
    _max_abs_finite,
)
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_3_source_aware_contact_gating_20260629"
)
DEFAULT_V3_1_ROOT = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628"
)
DEFAULT_CONTACT_PAIRS = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_2_evidence_label_rescue_20260628/"
    "v3_2b_primary_contact_pair_scores.parquet"
)
SCHEMA_VERSION = "3.3.0"


@dataclass(frozen=True)
class V33SourceAwareConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v3_1_root: Path = DEFAULT_V3_1_ROOT
    primary_contact_pairs: Path = DEFAULT_CONTACT_PAIRS
    seed: int = 20260629
    audit_mode: str = "standard"
    null_replicates: int = 20
    min_source_supported_positives: int = 50
    min_source_supported_nonhits: int = 200
    min_source_nonzero_rate: float = 0.01
    min_conditional_delta_auprc: float = 0.005
    collinearity_threshold: float = 0.90
    max_log_loss_delta: float = 0.0
    max_brier_delta: float = 0.0
    primary_gate_level: str = "assay_target_group"


def _resolve_config(config: V33SourceAwareConfig) -> V33SourceAwareConfig:
    mode = str(config.audit_mode)
    if mode not in AUDIT_MODE_DEFAULTS:
        raise ValueError(f"unsupported V3.3 audit_mode: {mode}")
    if mode == "custom":
        return config
    return replace(config, null_replicates=int(AUDIT_MODE_DEFAULTS[mode]["null_replicates"]))


def _safe_feature_name(value: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")
    return clean or "unknown"


def _load_scores(config: V33SourceAwareConfig) -> pd.DataFrame:
    v32_config = V32IdentifiabilityConfig(v3_1_root=config.v3_1_root, rescued_contact_pairs=None)
    return _load_model_b_scores(v32_config)


def _load_primary_contacts(config: V33SourceAwareConfig) -> pd.DataFrame:
    if not config.primary_contact_pairs.exists():
        raise FileNotFoundError(f"missing primary contact pair table: {config.primary_contact_pairs}")
    frame = pd.read_parquet(config.primary_contact_pairs).copy()
    required = {
        "variant_id",
        "gene_id",
        "resource_id",
        "assay",
        "target",
        "assembly",
        "attach_policy",
        "loop_score_sum",
        "loop_count",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"V3.3 contact pairs missing required columns: {missing}")
    frame["assembly"] = frame.assembly.astype(str)
    frame["attach_policy"] = frame.attach_policy.astype(str)
    frame = frame.loc[
        frame.assembly.eq("GRCh38")
        & frame.attach_policy.eq("element_anchor_to_gene_promoter_anchor")
    ].copy()
    frame["assay"] = frame.assay.astype(str)
    frame["target"] = frame.target.astype(str)
    frame["resource_id"] = frame.resource_id.astype(str)
    frame["assay_target_group"] = "assay_target:" + frame.assay + "|" + frame.target
    return frame


def _source_group_manifest(contacts: pd.DataFrame, config: V33SourceAwareConfig) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if contacts.empty:
        return pd.DataFrame()
    contacts = contacts.copy()
    if "assay_target_group" not in contacts.columns:
        contacts["assay_target_group"] = (
            "assay_target:" + contacts.assay.astype(str) + "|" + contacts.target.astype(str)
        )
    rows.append(
        {
            "source_group_id": "ALL_PRIMARY",
            "source_gate_level": "all_primary_sensitivity",
            "feature_column": "contact_source__ALL_PRIMARY",
            "assay": "mixed_primary",
            "target": "mixed_primary",
            "resource_ids": ";".join(sorted(contacts.resource_id.unique())),
            "pre_registered_primary_eligible": False,
            "reason_not_primary_eligible": "aggregate_all_primary_can_mask_source_specific_effects",
        }
    )
    for group_id, group in contacts.groupby("assay_target_group", sort=True):
        feature = "contact_source__" + _safe_feature_name(group_id)
        rows.append(
            {
                "source_group_id": group_id,
                "source_gate_level": "assay_target_group",
                "feature_column": feature,
                "assay": str(group.assay.iloc[0]),
                "target": str(group.target.iloc[0]),
                "resource_ids": ";".join(sorted(group.resource_id.unique())),
                "pre_registered_primary_eligible": config.primary_gate_level == "assay_target_group",
                "reason_not_primary_eligible": ""
                if config.primary_gate_level == "assay_target_group"
                else "primary_gate_level_not_assay_target_group",
            }
        )
    for resource_id, group in contacts.groupby("resource_id", sort=True):
        feature = "contact_source__resource__" + _safe_feature_name(str(resource_id))
        rows.append(
            {
                "source_group_id": "resource:" + str(resource_id),
                "source_gate_level": "individual_resource_support",
                "feature_column": feature,
                "assay": str(group.assay.iloc[0]),
                "target": str(group.target.iloc[0]),
                "resource_ids": str(resource_id),
                "pre_registered_primary_eligible": False,
                "reason_not_primary_eligible": "individual_resource_is_supporting_diagnostic_not_primary",
            }
        )
    return pd.DataFrame(rows)


def _contacts_for_source(contacts: pd.DataFrame, source_group_id: str) -> pd.DataFrame:
    if source_group_id == "ALL_PRIMARY":
        return contacts
    if source_group_id.startswith("assay_target:"):
        return contacts.loc[contacts.assay_target_group.eq(source_group_id)]
    if source_group_id.startswith("resource:"):
        resource_id = source_group_id.split(":", 1)[1]
        return contacts.loc[contacts.resource_id.eq(resource_id)]
    return contacts.iloc[0:0].copy()


def _merge_source_feature(
    scores: pd.DataFrame,
    contacts: pd.DataFrame,
    feature_column: str,
) -> pd.DataFrame:
    if contacts.empty:
        frame = scores.copy()
        frame[feature_column] = 0.0
        return frame
    summary = (
        contacts.groupby(["variant_id", "gene_id"], sort=False)
        .agg(
            source_loop_count=("loop_count", "sum"),
            source_loop_score_sum=("loop_score_sum", "sum"),
            source_loop_score_max=("loop_score_max", "max"),
        )
        .reset_index()
    )
    frame = scores.merge(summary, on=["variant_id", "gene_id"], how="left")
    frame[feature_column] = np.log1p(
        pd.to_numeric(frame.source_loop_score_sum, errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    return frame


def _audit_source(
    scores: pd.DataFrame,
    contacts: pd.DataFrame,
    manifest_row: pd.Series,
    config: V33SourceAwareConfig,
) -> dict[str, Any]:
    source_contacts = _contacts_for_source(contacts, str(manifest_row.source_group_id))
    feature_column = str(manifest_row.feature_column)
    frame = _merge_source_feature(scores, source_contacts, feature_column)
    values = pd.to_numeric(frame[feature_column], errors="coerce").fillna(0.0)
    nonzero = values.gt(0.0)
    positive = frame.label.eq(1)
    nonhit = frame.label_status.eq("assayed_nonhit")
    residual = frame.label.astype(float) - _sigmoid(frame.baseline_calibrated_score.to_numpy(float))
    corr_distance = _pearson(values, frame.get("distance_log1p_abs", pd.Series(np.nan, index=frame.index)))
    corr_abc = _pearson(values, frame.get("abc_score", pd.Series(np.nan, index=frame.index)))
    corr_promoter = _pearson(values, frame.get("promoter_proximal", pd.Series(np.nan, index=frame.index)))
    residual_corr = _pearson(values, pd.Series(residual, index=frame.index))
    delta_auprc, delta_log_loss, delta_brier = _fit_logistic_delta(
        frame.label,
        frame.baseline_calibrated_score,
        values,
    )
    matched_delta = _distance_bin_matched_delta(
        frame.assign(**{feature_column: values}),
        feature_column,
    )
    null_max = _matched_null_max_delta(
        frame.assign(**{feature_column: values}),
        feature_column,
        seed=config.seed,
        replicates=config.null_replicates,
    )
    max_collinearity = _max_abs_finite([corr_distance, corr_abc, corr_promoter])
    metric_failures = []
    if int((nonzero & positive).sum()) < config.min_source_supported_positives:
        metric_failures.append("source_supported_positives_below_threshold")
    if int((nonzero & nonhit).sum()) < config.min_source_supported_nonhits:
        metric_failures.append("source_supported_nonhits_below_threshold")
    if float(nonzero.mean()) < config.min_source_nonzero_rate:
        metric_failures.append("source_nonzero_rate_below_threshold")
    if np.isfinite(max_collinearity) and max_collinearity >= config.collinearity_threshold:
        metric_failures.append("collinear_with_distance_abc_or_promoter")
    if not np.isfinite(residual_corr) or residual_corr <= 0:
        metric_failures.append("no_positive_residual_association_after_s0_cal")
    if not np.isfinite(delta_auprc) or delta_auprc < config.min_conditional_delta_auprc:
        metric_failures.append("conditional_delta_auprc_below_practical_threshold")
    if not np.isfinite(null_max) or not np.isfinite(delta_auprc) or delta_auprc <= null_max:
        metric_failures.append("conditional_delta_auprc_not_above_matched_null")
    if not np.isfinite(matched_delta) or matched_delta <= 0:
        metric_failures.append("distance_bin_matched_delta_not_positive")
    if np.isfinite(delta_log_loss) and delta_log_loss > config.max_log_loss_delta:
        metric_failures.append("conditional_log_loss_worse_than_baseline")
    if np.isfinite(delta_brier) and delta_brier > config.max_brier_delta:
        metric_failures.append("conditional_brier_worse_than_baseline")
    primary_eligible = bool(manifest_row.pre_registered_primary_eligible)
    primary_gate_status = (
        "PASS_PRIMARY"
        if primary_eligible and not metric_failures
        else "FAIL_PRIMARY"
        if primary_eligible
        else "NOT_PRIMARY_ELIGIBLE"
    )
    supporting_status = (
        "PASS_SUPPORTING_DIAGNOSTIC" if (not primary_eligible and not metric_failures) else "FAIL"
    )
    return {
        "source_group_id": manifest_row.source_group_id,
        "source_gate_level": manifest_row.source_gate_level,
        "feature_column": feature_column,
        "assay": manifest_row.assay,
        "target": manifest_row.target,
        "resource_ids": manifest_row.resource_ids,
        "pre_registered_primary_eligible": primary_eligible,
        "source_pair_count": int(nonzero.sum()),
        "source_positive_count": int((nonzero & positive).sum()),
        "source_nonhit_count": int((nonzero & nonhit).sum()),
        "nonzero_rate": float(nonzero.mean()) if len(frame) else 0.0,
        "correlation_with_distance": corr_distance,
        "correlation_with_abc": corr_abc,
        "correlation_with_promoter_tss": corr_promoter,
        "residual_label_correlation_after_s0_cal": residual_corr,
        "conditional_delta_auprc": delta_auprc,
        "distance_bin_matched_delta_auprc": matched_delta,
        "matched_null_max_delta_auprc": null_max,
        "conditional_delta_log_loss": delta_log_loss,
        "conditional_delta_brier": delta_brier,
        "metric_gate_status": "PASS" if not metric_failures else "FAIL",
        "primary_gate_status": primary_gate_status,
        "supporting_gate_status": supporting_status,
        "failure_reason": ";".join(metric_failures),
    }


def _source_feature_matrix(
    scores: pd.DataFrame,
    contacts: pd.DataFrame,
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    matrix = scores[
        [
            "query_id",
            "variant_id",
            "element_id",
            "gene_id",
            "gene_symbol",
            "context_id",
            "split",
            "label",
            "label_status",
            "baseline_calibrated_score",
            "final_score",
            "distance_bin",
            "abc_score",
            "abc_missing",
        ]
    ].copy()
    for row in manifest.itertuples(index=False):
        feature_column = str(row.feature_column)
        source_contacts = _contacts_for_source(contacts, str(row.source_group_id))
        source_frame = _merge_source_feature(
            scores[["variant_id", "gene_id"]].copy(),
            source_contacts,
            feature_column,
        )
        matrix[feature_column] = pd.to_numeric(source_frame[feature_column], errors="coerce").fillna(0.0)
    return matrix


def _selected_contacts(contacts: pd.DataFrame, audit: pd.DataFrame) -> pd.DataFrame:
    selected_groups = audit.loc[
        audit.primary_gate_status.eq("PASS_PRIMARY"),
        "source_group_id",
    ].astype(str)
    if selected_groups.empty:
        return contacts.iloc[0:0].copy()
    return contacts.loc[contacts.assay_target_group.isin(set(selected_groups))].copy()


def _decision(audit: pd.DataFrame, config: V33SourceAwareConfig) -> dict[str, Any]:
    selected = audit.loc[audit.primary_gate_status.eq("PASS_PRIMARY")].copy()
    supporting = audit.loc[audit.supporting_gate_status.eq("PASS_SUPPORTING_DIAGNOSTIC")].copy()
    if selected.empty:
        decision = "NO_GO_SOURCE_AWARE_CONTACT_NOT_IDENTIFIABLE"
        next_action = "do_not_enter_performance_oriented_v3_3_model; continue label/contact rescue"
    else:
        decision = "PARTIAL_GO_SOURCE_AWARE_CONTACT_GATE_READY"
        next_action = "rerun_v3_2_identifiability_with_selected_source_contact_pairs_then_design_v3_3_model"
    return {
        "schema_version": SCHEMA_VERSION,
        "phase": "V3.3 Source-aware Contact Gating",
        "audit_mode": config.audit_mode,
        "null_replicates": int(config.null_replicates),
        "decision": decision,
        "next_action": next_action,
        "selected_primary_source_groups": selected.source_group_id.astype(str).tolist(),
        "supporting_diagnostic_source_groups": supporting.source_group_id.astype(str).tolist(),
        "selected_primary_source_count": int(len(selected)),
        "supporting_diagnostic_source_count": int(len(supporting)),
        "claim_boundary": {
            "not_a_performance_claim": True,
            "not_model_training_or_tuning": True,
            "individual_resources_not_promoted_to_primary": True,
            "primary_gate_requires_pre_registered_assay_target_group": True,
        },
        "allowed_claims": [
            "source-specific contact residual identifiability audit",
            "pre-registered source gate for future Model B contact features",
            "diagnostic source filtering before V3.3 formal evaluation",
        ],
        "forbidden_claims": [
            "global superiority over distance/ABC",
            "GWAS fine-mapping performance improvement",
            "promotion of single replicate/resource to primary without group-level pass",
        ],
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    audit: pd.DataFrame,
    manifest: pd.DataFrame,
    runtime_profile: pd.DataFrame,
) -> None:
    text = f"""# 3D-RPFM V3.3 Source-aware Contact Gating

Decision: `{decision["decision"]}`

V3.3 is a diagnostic source-gating step. It does not train a new model and does
not make a performance claim. The gate is pre-registered at the assay/target
group level; individual resource-level passes are supporting diagnostics only.

## Decision

```json
{json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True)}
```

## Source gate audit

```text
{audit.to_string(index=False)}
```

## Source group manifest

```text
{manifest.to_string(index=False)}
```

## Runtime profile

```text
{runtime_profile.to_string(index=False)}
```
"""
    (output / "v3_3_source_gate_report.md").write_text(text, encoding="utf-8")


def run_v3_3_source_aware_contact_gating(
    config: V33SourceAwareConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    config = _resolve_config(config)
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    runtime_rows: list[dict[str, Any]] = []

    def mark(stage: str, func: Any) -> Any:
        start = time.perf_counter()
        result = func()
        runtime_rows.append({"stage": stage, "seconds": time.perf_counter() - start})
        return result

    scores = mark("load_model_b_scores", lambda: _load_scores(config))
    contacts = mark("load_primary_contacts", lambda: _load_primary_contacts(config))
    manifest = mark("source_group_manifest", lambda: _source_group_manifest(contacts, config))
    audit = mark(
        "source_gate_audit",
        lambda: pd.DataFrame(
            [_audit_source(scores, contacts, row, config) for _, row in manifest.iterrows()]
        ),
    )
    feature_matrix = mark("source_feature_matrix", lambda: _source_feature_matrix(scores, contacts, manifest))
    selected_contacts = mark("selected_contacts", lambda: _selected_contacts(contacts, audit))
    decision = mark("decision", lambda: _decision(audit, config))
    runtime_profile = pd.DataFrame(runtime_rows)

    manifest.to_csv(output / "v3_3_source_group_manifest.tsv", sep="\t", index=False)
    audit.to_csv(output / "v3_3_source_gate_audit.tsv", sep="\t", index=False)
    feature_matrix.to_parquet(output / "v3_3_source_feature_matrix.parquet", index=False)
    selected_contacts.to_parquet(output / "v3_3_selected_primary_contact_pairs.parquet", index=False)
    selected_contacts.to_csv(output / "v3_3_selected_primary_contact_pairs.tsv", sep="\t", index=False)
    audit.loc[audit.primary_gate_status.eq("PASS_PRIMARY")].to_csv(
        output / "v3_3_selected_primary_sources.tsv",
        sep="\t",
        index=False,
    )
    runtime_profile.to_csv(output / "v3_3_runtime_profile.tsv", sep="\t", index=False)
    (output / "v3_3_source_gate_decision.json").write_text(
        json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    policy = {
        "schema_version": SCHEMA_VERSION,
        "policy_type": "source_aware_contact_gate",
        "selected_primary_source_groups": decision["selected_primary_source_groups"],
        "selected_primary_contact_pairs": str(
            (output / "v3_3_selected_primary_contact_pairs.parquet").resolve()
        ),
        "primary_gate_level": config.primary_gate_level,
        "thresholds": {
            "min_source_supported_positives": config.min_source_supported_positives,
            "min_source_supported_nonhits": config.min_source_supported_nonhits,
            "min_source_nonzero_rate": config.min_source_nonzero_rate,
            "min_conditional_delta_auprc": config.min_conditional_delta_auprc,
            "collinearity_threshold": config.collinearity_threshold,
            "max_log_loss_delta": config.max_log_loss_delta,
            "max_brier_delta": config.max_brier_delta,
        },
    }
    (output / "v3_3_source_gate_policy.json").write_text(
        json.dumps(_json_safe(policy), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_report(output, decision, audit, manifest, runtime_profile)
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v3_3_source_aware_contact_gating",
                "v3_1_root": str(config.v3_1_root),
                "primary_contact_pairs": str(config.primary_contact_pairs),
                "audit_mode": config.audit_mode,
                "null_replicates": config.null_replicates,
                "seed": config.seed,
            },
            input_paths=[
                config.v3_1_root / "models" / "contact_context_primary" / "oof_scores.parquet",
                config.v3_1_root / "models" / "contact_context_primary" / "heldout_scores.parquet",
                config.primary_contact_pairs,
            ],
            random_seed=config.seed,
        ),
        output / "provenance.json",
    )
    script = (
        Path(__file__).resolve().parents[3]
        / "workflow"
        / "scripts"
        / "run_v3_3_source_aware_contact_gating.py"
    )
    if script.exists():
        scripts = output / "scripts"
        scripts.mkdir(exist_ok=True)
        shutil.copy2(script, scripts / script.name)
    freeze_path = output / "v3_3_freeze_manifest.json"
    freeze = {
        "schema_version": SCHEMA_VERSION,
        "freeze_id": "v3_3_source_aware_contact_gating_20260629",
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
