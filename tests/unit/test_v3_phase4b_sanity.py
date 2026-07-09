from __future__ import annotations

import json

import pandas as pd

from rpfm.inference import LinearScoreModel, V3ResidualModelArtifact
from rpfm.pilot import Phase4bSanityInputs, run_phase4b_sanity_audit


def _artifact() -> V3ResidualModelArtifact:
    baseline = LinearScoreModel.from_coefficients(
        {"distance_log1p_abs": -0.1},
        feature_names=("distance_log1p_abs",),
    )
    residual = LinearScoreModel.from_coefficients(
        {
            "contact_log1p": 1.0,
            "coverage_score": 2.0,
            "promoter_degree_percentile": 1.0,
        },
        feature_names=("contact_log1p", "coverage_score", "promoter_degree_percentile"),
    )
    return V3ResidualModelArtifact(
        baseline_model=baseline,
        residual_model=residual,
        benchmark_eligibility_flags={"synthetic_sanity": True},
    )


def test_phase4b_sanity_audit_outputs_artifact_and_isolation_tables(tmp_path) -> None:
    gwas_root = tmp_path / "gwas"
    gwas_root.mkdir()
    pd.DataFrame(
        [
            {
                "variant_id": "1:10:A:G",
                "gene_id": "ENSG1",
                "baseline_score": 1.0,
                "final_score": 1.0,
                "direct_gate": 0.0,
                "residual_delta": 0.0,
                "r_given_variant": 0.4,
                "baseline_r_given_variant": 0.7,
                "baseline_rank": 1.0,
                "abs_distance_to_tss": 100,
                "abc_missing": 0.0,
                "promoter_degree_percentile": 0.1,
                "coverage_score": 1.0,
                "assay_quality": 1.0,
                "mapping_confidence": 1.0,
                "context_compatibility": 1.0,
                "evidence_conflict": 0.0,
                "direct_evidence_source_count": 0.0,
                "direct_evidence_sources": "",
                "distance_log1p_abs": 4.6,
                "contact_log1p": 0.0,
            },
            {
                "variant_id": "1:10:A:G",
                "gene_id": "ENSG2",
                "baseline_score": 0.0,
                "final_score": 2.0,
                "direct_gate": 1.0,
                "residual_delta": 2.0,
                "r_given_variant": 0.6,
                "baseline_r_given_variant": 0.3,
                "baseline_rank": 2.0,
                "abs_distance_to_tss": 20_000,
                "abc_missing": 1.0,
                "promoter_degree_percentile": 0.9,
                "coverage_score": 1.0,
                "assay_quality": 1.0,
                "mapping_confidence": 1.0,
                "context_compatibility": 1.0,
                "evidence_conflict": 0.0,
                "direct_evidence_source_count": 1.0,
                "direct_evidence_sources": "contact_log1p",
                "distance_log1p_abs": 10.0,
                "contact_log1p": 1.0,
            },
        ]
    ).to_parquet(gwas_root / "v3_gwas_pair_score_decomposition.parquet", index=False)
    pd.DataFrame(
        [
            {
                "signal_id": "s1",
                "locus_id": "l1",
                "gene_id": "ENSG1",
                "baseline_probability": 0.7,
                "final_probability": 0.4,
                "delta_probability": -0.3,
            },
            {
                "signal_id": "s1",
                "locus_id": "l1",
                "gene_id": "ENSG2",
                "baseline_probability": 0.3,
                "final_probability": 0.6,
                "delta_probability": 0.3,
            },
        ]
    ).to_parquet(gwas_root / "v3_gwas_signal_gene_distribution.parquet", index=False)
    pd.DataFrame(
        [
            {
                "signal_id": "s1",
                "locus_id": "l1",
                "top_gene_changed": True,
                "tv_distance_baseline_final": 0.3,
            }
        ]
    ).to_parquet(gwas_root / "v3_gwas_signal_summary.parquet", index=False)
    phase4b_root = tmp_path / "phase4b"
    phase4b_root.mkdir()
    (phase4b_root / "phase4b_gate_decision.json").write_text("{}\n", encoding="utf-8")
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
    pd.DataFrame([{"signal_id": "s1", "signal_qc_status": "PASS"}]).to_parquet(
        qc_path, index=False
    )
    model_path = tmp_path / "model.json"
    _artifact().write_json(model_path)

    decision = run_phase4b_sanity_audit(
        Phase4bSanityInputs(
            gwas_pilot_root=gwas_root,
            phase4b_root=phase4b_root,
            signal_alpha=alpha_path,
            signal_qc=qc_path,
            model=model_path,
            output_dir=tmp_path / "out",
            spike_size=3.0,
        )
    )

    output = tmp_path / "out"
    assert decision["claim_boundary"]["no_training_or_tuning"] is True
    isolation = json.loads((output / "sanity_isolation_audit.json").read_text())
    assert isolation["invariants_pass"] is True
    assert (output / "sanity_residual_ablation_summary.tsv").exists()
    assert (output / "sanity_null_control_summary.tsv").exists()
    assert (output / "sanity_candidate_universe_summary.tsv").exists()
    assert (output / "phase4b_sanity_contamination_report.md").exists()

