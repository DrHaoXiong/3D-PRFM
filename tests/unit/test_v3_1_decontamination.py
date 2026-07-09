from __future__ import annotations

import numpy as np
import pandas as pd

from rpfm.domain.v3_1 import (
    POLICIES,
    V31SprintConfig,
    _extended_metric_table,
    _per_query_assignment_metrics,
    _review_constraint_checks,
    _review_layer_decision,
    feature_informativeness_audit,
    train_constrained_policy,
)


def _synthetic_prepared() -> pd.DataFrame:
    rows = []
    for split in ("training_K562", "heldout_5_cell_types"):
        for chrom in ("1", "2", "3"):
            for query in range(4):
                variant = f"{split}:{chrom}:{query}"
                for candidate in range(3):
                    label = int(candidate == 0 and query % 2 == 0)
                    contact = float(candidate == 0)
                    rows.append(
                        {
                            "split": split,
                            "chrom": chrom,
                            "variant_id": variant,
                            "gene_id": f"ENSG{candidate}",
                            "label": label,
                            "baseline_raw_score": 0.5 - candidate,
                            "distance_log1p_abs": float(candidate + 1),
                            "distance_rank": float(candidate + 1),
                            "nearest_tss": float(candidate == 0),
                            "promoter_overlap": 0.0,
                            "within_2kb_tss": 0.0,
                            "promoter_proximal": 0.0,
                            "abc_score": 0.0,
                            "abc_missing": 1.0,
                            "abc_rank": float(candidate + 1),
                            "abc_relative_to_max": 0.0,
                            "contact_log1p": contact,
                            "pchic_score": 0.0,
                            "hic_score": 0.0,
                            "hichip_score": 0.0,
                            "ccre_gene_link": contact,
                            "enhancer_gene_link": contact,
                            "enhancer_activity_log1p": contact,
                            "promoter_activity_log1p": 0.0,
                            "contact_relative_rank": float(candidate + 1),
                            "activity_relative_rank": float(candidate + 1),
                            "direct_evidence_source_count": contact,
                            "evidence_agreement": contact,
                            "coverage_score": 1.0,
                            "assay_quality": 1.0,
                            "mapping_confidence": 1.0,
                            "context_compatibility": 1.0,
                            "promoter_degree_percentile": 0.5,
                            "evidence_conflict": 0.0,
                            "pair_eligibility": int(contact > 0),
                            "query_eligibility": 1,
                            "v31_gate": float(contact > 0),
                        }
                    )
    return pd.DataFrame(rows)


def test_feature_audit_and_constrained_training_emit_expected_tables(tmp_path) -> None:
    prepared = _synthetic_prepared()
    config = V31SprintConfig(output_dir=tmp_path, null_replicates=3)
    audit, decision = feature_informativeness_audit(
        prepared,
        output_dir=tmp_path / "audit",
        config=config,
    )
    assert "contact_log1p" in set(audit.feature)
    assert decision["trainable_feature_count"] > 0
    policy = next(policy for policy in POLICIES if policy.policy_name == "contact_context_primary")
    artifact, metrics, nulls, coefficients, heldout = train_constrained_policy(
        prepared,
        policy,
        config=config,
        output_dir=tmp_path / "model_b",
    )
    assert artifact["residual_feature_policy"]["primary_candidate"] is True
    assert np.isfinite(metrics.delta_auprc.dropna()).any()
    assert len(nulls) == 1
    assert "contact_log1p" in set(coefficients.feature)
    assert "baseline_calibrated_score" in heldout.columns


def test_review_derived_metric_layer_reports_per_query_and_selective_decisions(tmp_path) -> None:
    prepared = _synthetic_prepared()
    config = V31SprintConfig(output_dir=tmp_path, null_replicates=3)
    policy = next(policy for policy in POLICIES if policy.policy_name == "contact_context_primary")
    _, _, _, _, heldout = train_constrained_policy(
        prepared,
        policy,
        config=config,
        output_dir=tmp_path / "model_b",
    )
    per_query = _per_query_assignment_metrics(
        heldout,
        split="heldout_5_cell_types",
        policy="contact_context_primary",
    )
    extended, _, selective, _, _ = _extended_metric_table(
        heldout,
        per_query,
        policy="contact_context_primary",
        split="heldout_5_cell_types",
        seed=20260628,
    )
    assert {"top1_correct_baseline", "top3_correct_v3_1", "reciprocal_rank_v3_1"}.issubset(
        per_query.columns
    )
    assert "delta_brier" in set(extended.columns)
    assert set(selective.coverage) == {0.2, 0.5, 0.8, 0.2, 0.5, 0.8}
    final_decision = {
        "primary_model": "contact_context_primary",
        "heldout_gate_decisions": {
            "contact_context_primary": {
                "passes_heldout_gate": True,
            }
        },
    }
    constraints = _review_constraint_checks(
        final_decision=final_decision,
        extended_metrics=extended,
    )
    review = _review_layer_decision(
        final_decision,
        feature_decision={"overall_decision": "CONTACT_FEATURES_UNINFORMATIVE_OR_UNCOVERED"},
        extended_metrics=extended,
        selective_metrics=selective,
        constraint_checks=constraints,
    )
    assert review["performance_increment_decision"] in {"PARTIAL_GO", "NO_GO"}
    assert "universal calibrated variant-gene posterior" in review["forbidden_claims"]
