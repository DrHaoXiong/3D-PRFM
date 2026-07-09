from __future__ import annotations

import json

import pandas as pd

from rpfm.inference import LinearScoreModel, V3ResidualModelArtifact
from rpfm.pilot import Phase4bInputs, run_phase4b_residual_utility_gate


def _artifact() -> V3ResidualModelArtifact:
    baseline = LinearScoreModel.from_coefficients(
        {
            "distance_log1p_abs": -0.1,
            "abc_score": 0.2,
            "nearest_tss": 0.1,
        },
        feature_names=("distance_log1p_abs", "abc_score", "nearest_tss"),
    )
    residual = LinearScoreModel.from_coefficients(
        {
            "contact_log1p": 2.0,
            "enhancer_gene_link": 1.0,
            "coverage_score": 0.0,
        },
        feature_names=("contact_log1p", "enhancer_gene_link", "coverage_score"),
    )
    return V3ResidualModelArtifact(
        baseline_model=baseline,
        residual_model=residual,
        benchmark_eligibility_flags={"synthetic_phase4b": True},
    )


def test_phase4b_outputs_shift_table_manual_audit_and_gate(tmp_path) -> None:
    gwas_root = tmp_path / "gwas"
    gwas_root.mkdir()
    pair_scores = pd.DataFrame(
        [
            {
                "variant_id": "1:10:A:G",
                "gene_id": "ENSG1",
                "abs_distance_to_tss": 100,
                "ABC": 0.2,
                "abc_missing": 0.0,
                "promoter_degree_percentile": 0.1,
                "direct_gate": 0.0,
                "residual_delta": 0.0,
                "baseline_score": 1.0,
                "final_score": 1.0,
                "r_given_variant": 0.3,
                "baseline_r_given_variant": 0.7,
                "direct_evidence_sources": "",
                "distance_log1p_abs": 4.6,
                "abc_score": 0.2,
                "nearest_tss": 1.0,
                "contact_log1p": 0.0,
                "enhancer_gene_link": 0.0,
                "coverage_score": 1.0,
            },
            {
                "variant_id": "1:10:A:G",
                "gene_id": "ENSG2",
                "abs_distance_to_tss": 50_000,
                "ABC": None,
                "abc_missing": 1.0,
                "promoter_degree_percentile": 0.2,
                "direct_gate": 1.0,
                "residual_delta": 2.0,
                "baseline_score": 0.0,
                "final_score": 2.0,
                "r_given_variant": 0.7,
                "baseline_r_given_variant": 0.3,
                "direct_evidence_sources": "contact_log1p;enhancer_gene_link",
                "distance_log1p_abs": 10.8,
                "abc_score": 0.0,
                "nearest_tss": 0.0,
                "contact_log1p": 2.0,
                "enhancer_gene_link": 1.0,
                "coverage_score": 1.0,
            },
        ]
    )
    pair_scores.to_parquet(gwas_root / "v3_gwas_pair_score_decomposition.parquet", index=False)
    pd.DataFrame(
        [
            {
                "signal_id": "s1",
                "locus_id": "l1",
                "gene_id": "ENSG1",
                "baseline_probability": 0.7,
                "final_probability": 0.3,
                "delta_probability": -0.4,
            },
            {
                "signal_id": "s1",
                "locus_id": "l1",
                "gene_id": "ENSG2",
                "baseline_probability": 0.3,
                "final_probability": 0.7,
                "delta_probability": 0.4,
            },
        ]
    ).to_parquet(gwas_root / "v3_gwas_signal_gene_distribution.parquet", index=False)
    pd.DataFrame(
        [
            {
                "signal_id": "s1",
                "locus_id": "l1",
                "component_index": 1,
                "cs_id": "CS1",
                "cs_purity": 0.9,
                "retained_alpha_mass": 1.0,
                "covered_alpha_mass": 1.0,
                "unassigned_mass_candidate_missing": 0.0,
                "direct_supported_alpha_mass": 1.0,
                "top_gene_baseline": "ENSG1",
                "top_gene_final": "ENSG2",
                "top_gene_changed": True,
                "tv_distance_baseline_final": 0.4,
                "js_divergence_baseline_final": 0.12,
                "mean_abs_score_shift": 1.0,
                "max_abs_score_shift": 2.0,
                "status": "DIAGNOSTIC_ONLY_NOT_PERFORMANCE_EVALUATION",
            }
        ]
    ).to_parquet(gwas_root / "v3_gwas_signal_summary.parquet", index=False)
    alpha_path = tmp_path / "signal_alpha.parquet"
    pd.DataFrame(
        [
            {
                "signal_id": "s1",
                "variant_id_grch38": "1:10:A:G",
                "alpha_retained_norm": 1.0,
                "variant_qc_status": "PASS",
            }
        ]
    ).to_parquet(alpha_path, index=False)
    qc_path = tmp_path / "signal_qc.parquet"
    pd.DataFrame(
        [
            {
                "signal_id": "s1",
                "ld_qc_status": "PASS_PRIMARY",
                "shrinkage_tier": "PRIMARY",
                "selected_lambda": 0.02,
                "susie_converged": True,
                "signal_qc_status": "PASS",
                "cs_purity": 0.9,
                "cs_coverage": 0.95,
            }
        ]
    ).to_parquet(qc_path, index=False)
    model_path = tmp_path / "model.json"
    _artifact().write_json(model_path)
    output = tmp_path / "phase4b"

    decision = run_phase4b_residual_utility_gate(
        Phase4bInputs(
            gwas_pilot_root=gwas_root,
            signal_alpha=alpha_path,
            signal_qc=qc_path,
            model=model_path,
            output_dir=output,
        )
    )

    assert decision["overall_decision"] == "NO_GO"
    assert decision["counts"]["biologically_plausible_residual_gain"] == 1
    signal_table = pd.read_parquet(output / "phase4b_signal_level_shift_table.parquet")
    assert signal_table.loc[0, "manual_audit_category"] == "biologically plausible residual gain"
    assert signal_table.loc[0, "top_residual_attribution_group"] == "delta_contact"
    assert (output / "phase4b_top_shift_manual_audit_report.md").exists()
    assert (output / "phase4b_stratum_shift_summary.parquet").exists()
    assert (output / "phase4b_residual_attribution_decomposition.parquet").exists()
    gate = json.loads((output / "phase4b_gate_decision.json").read_text())
    assert gate["claim_boundary"]["no_performance_claim"] is True

