from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rpfm.domain.v3_2 import (
    V32IdentifiabilityConfig,
    _resolve_audit_mode_config,
    run_v3_2_identifiability_rescue,
)


def _synthetic_v3_1_root(root: Path, *, contact: bool = True, collinear: bool = False) -> Path:
    rows = []
    for split in ("training_K562", "heldout_5_cell_types"):
        for query in range(8):
            variant = f"{split}:q{query}"
            for candidate in range(4):
                label = int(candidate == 0 and query % 2 == 0)
                distance = 1000 + candidate * 10000
                contact_value = float(candidate == 0) if contact else 0.0
                if collinear:
                    contact_value = float(4 - candidate)
                rows.append(
                    {
                        "split": split,
                        "dataset": "synthetic",
                        "cell_type": "K562",
                        "variant_id": variant,
                        "element_id": variant,
                        "chrom": "chr1",
                        "gene_id": f"ENSG{candidate}",
                        "gene_symbol": f"G{candidate}",
                        "label": label,
                        "label_status": "positive" if label else "assayed_nonhit",
                        "abs_distance_to_tss": distance,
                        "distance_log1p_abs": np.log1p(distance),
                        "abc_missing": 1.0,
                        "abc_score": 0.0,
                        "promoter_proximal": float(candidate == 0),
                        "contact_log1p": contact_value,
                        "pchic_score": 0.0,
                        "hic_score": 0.0,
                        "hichip_score": 0.0,
                        "ccre_gene_link": float(candidate == 0),
                        "enhancer_gene_link": float(candidate == 0),
                        "enhancer_activity_log1p": float(candidate == 0),
                        "promoter_activity_log1p": 0.0,
                        "contact_relative_rank": float(candidate + 1),
                        "activity_relative_rank": float(candidate + 1),
                        "coverage_score": 1.0,
                        "assay_quality": 1.0,
                        "mapping_confidence": 1.0,
                        "context_compatibility": 1.0,
                        "promoter_degree_percentile": 0.5,
                        "evidence_conflict": 0.0,
                        "direct_evidence_source_count": float(contact_value > 0),
                        "evidence_agreement": float(contact_value > 0),
                        "baseline_calibrated_score": 2.0 - candidate,
                        "final_score": 2.2 - candidate + 0.3 * contact_value,
                    }
                )
    frame = pd.DataFrame(rows)
    root.mkdir(parents=True)
    (root / "encode_re2g_v3_1_candidates.parquet").parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(root / "encode_re2g_v3_1_candidates.parquet", index=False)
    model_dir = root / "models" / "contact_context_primary"
    model_dir.mkdir(parents=True)
    frame.loc[frame.split.eq("training_K562")].to_parquet(model_dir / "oof_scores.parquet", index=False)
    frame.loc[frame.split.eq("heldout_5_cell_types")].to_parquet(
        model_dir / "heldout_scores.parquet",
        index=False,
    )
    (root / "v3_1_final_decision.json").write_text("{}\n", encoding="utf-8")
    return root


def test_v3_2_identifiability_detects_coverage_failure(tmp_path) -> None:
    v3_1 = _synthetic_v3_1_root(tmp_path / "v3_1", contact=False)
    output = tmp_path / "v3_2"
    decision = run_v3_2_identifiability_rescue(
        V32IdentifiabilityConfig(
            output_dir=output,
            v3_1_root=v3_1,
            null_replicates=1,
            bootstrap_replicates=3,
            min_contact_supported_positives=1,
            min_contact_supported_nonhits=1,
            min_distal_contact_supported_positives=1,
            min_primary_positive_count=1,
        )
    )
    assert decision["performance_increment_decision"] == "COVERAGE_FAILED"
    assert "COVERAGE_FAILED" in decision["allowed_decision_states"]
    assert (output / "v3_2_identifiability_decision.json").exists()


def test_v3_2_outputs_label_registry_and_blocks_heldout_sting_training(tmp_path) -> None:
    v3_1 = _synthetic_v3_1_root(tmp_path / "v3_1", contact=True)
    output = tmp_path / "v3_2"
    run_v3_2_identifiability_rescue(
        V32IdentifiabilityConfig(
            output_dir=output,
            v3_1_root=v3_1,
            null_replicates=1,
            bootstrap_replicates=3,
            min_contact_supported_positives=1,
            min_contact_supported_nonhits=1,
            min_distal_contact_supported_positives=1,
            min_primary_positive_count=1,
            max_delta_auprc_ci_width=2.0,
        )
    )
    registry = pd.read_parquet(output / "v3_2_label_registry.parquet")
    assert set(registry.label_status).issubset(
        {"positive", "assayed_nonhit", "masked_unassayed", "ambiguous", "unusable"}
    )
    heldout = pd.read_csv(output / "v3_2_heldout_status_registry.tsv", sep="\t")
    assert (
        heldout.heldout_status.astype(str)
        .str.contains("external_heldout_not_used_for_training_or_tuning")
        .any()
    )
    decision = json.loads((output / "v3_2_identifiability_decision.json").read_text())
    assert "promotion of sensitivity Model C or D to primary" in decision["forbidden_claims"]
    profile = pd.read_csv(output / "v3_2_runtime_profile.tsv", sep="\t")
    assert {"stage", "seconds"}.issubset(profile.columns)
    assert "power_mde_audit" in set(profile.stage)


def test_v3_2_orthogonality_excludes_artifact_and_collinear_features(tmp_path) -> None:
    v3_1 = _synthetic_v3_1_root(tmp_path / "v3_1", contact=True, collinear=True)
    output = tmp_path / "v3_2"
    run_v3_2_identifiability_rescue(
        V32IdentifiabilityConfig(
            output_dir=output,
            v3_1_root=v3_1,
            null_replicates=1,
            bootstrap_replicates=3,
            min_contact_supported_positives=1,
            min_contact_supported_nonhits=1,
            min_distal_contact_supported_positives=1,
            min_primary_positive_count=1,
        )
    )
    audit = pd.read_csv(output / "v3_2_feature_orthogonality_audit.tsv", sep="\t")
    artifacts = audit.loc[audit.feature.eq("coverage_score")]
    assert not bool(artifacts.allowed_in_primary_model_b.iloc[0])
    contact = audit.loc[audit.feature.eq("contact_log1p")]
    assert "collinear" in str(contact.exclusion_reason.iloc[0])


def test_v3_2_audit_mode_presets_override_runtime_replicates() -> None:
    quick = _resolve_audit_mode_config(
        V32IdentifiabilityConfig(audit_mode="quick", null_replicates=99, bootstrap_replicates=99)
    )
    assert quick.null_replicates == 3
    assert quick.bootstrap_replicates == 5

    custom = _resolve_audit_mode_config(
        V32IdentifiabilityConfig(audit_mode="custom", null_replicates=7, bootstrap_replicates=11)
    )
    assert custom.null_replicates == 7
    assert custom.bootstrap_replicates == 11
