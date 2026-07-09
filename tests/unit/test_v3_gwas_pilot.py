from __future__ import annotations

import pandas as pd

from rpfm.inference import LinearScoreModel, V3ResidualModelArtifact
from rpfm.pilot import V3GwasInputs, run_v3_gwas_integration_pilot
from rpfm.pilot.v3_gwas import _distribution_metrics, aggregate_path_candidates


def _model() -> V3ResidualModelArtifact:
    baseline = LinearScoreModel.from_coefficients(
        {"distance_log1p_abs": -0.1, "abc_score": 0.5},
        feature_names=("distance_log1p_abs", "abc_score"),
    )
    residual = LinearScoreModel.from_coefficients(
        {"contact_log1p": 2.0, "pchic_score": 1.0},
        feature_names=("contact_log1p", "pchic_score"),
    )
    return V3ResidualModelArtifact(
        baseline_model=baseline,
        residual_model=residual,
        benchmark_eligibility_flags={"synthetic": True},
    )


def _path_features() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "schema_version": "2.0.0",
                "variant_id_grch38": "1:10:A:G",
                "gene_id": "ENSG1",
                "hgnc_symbol": "G1",
                "evidence_sources": ["distance"],
                "contact_log1p": None,
                "enhancer_activity_log1p": None,
                "promoter_activity_log1p": None,
                "abc_score_baseline": 0.2,
                "distance_abs_bp": 100,
                "promoter_degree_percentile": 0.1,
                "coverage_score": 1.0,
                "assay_quality": 1.0,
                "mapping_confidence": 1.0,
            },
            {
                "schema_version": "2.0.0",
                "variant_id_grch38": "1:10:A:G",
                "gene_id": "ENSG2",
                "hgnc_symbol": "G2",
                "evidence_sources": ["contact"],
                "contact_log1p": 1.5,
                "enhancer_activity_log1p": 1.0,
                "promoter_activity_log1p": 0.0,
                "abc_score_baseline": None,
                "distance_abs_bp": 10_000,
                "promoter_degree_percentile": 0.2,
                "coverage_score": 1.0,
                "assay_quality": 1.0,
                "mapping_confidence": 1.0,
            },
            {
                "schema_version": "2.0.0",
                "variant_id_grch38": "1:20:C:T",
                "gene_id": "ENSG1",
                "hgnc_symbol": "G1",
                "evidence_sources": ["distance"],
                "contact_log1p": None,
                "enhancer_activity_log1p": None,
                "promoter_activity_log1p": None,
                "abc_score_baseline": None,
                "distance_abs_bp": 50,
                "promoter_degree_percentile": 0.1,
                "coverage_score": 1.0,
                "assay_quality": 1.0,
                "mapping_confidence": 1.0,
            },
        ]
    )


def test_aggregate_path_candidates_keeps_abc_baseline_out_of_direct_gate(tmp_path) -> None:
    path = tmp_path / "path_features.parquet"
    _path_features().to_parquet(path, index=False)
    candidates = aggregate_path_candidates(path)
    abc_only = candidates.loc[candidates.gene_id.eq("ENSG1") & candidates.variant_id.eq("1:10:A:G")].iloc[0]
    contact = candidates.loc[candidates.gene_id.eq("ENSG2")].iloc[0]
    assert abc_only["ABC"] == 0.2
    assert abc_only["enhancer_gene_link"] == 0.0
    assert contact["enhancer_gene_link"] == 1.0


def test_distribution_metrics_are_finite_for_tiny_numeric_differences() -> None:
    left = {"ENSG1": 0.9999999999999999, "ENSG2": 1e-16}
    right = {"ENSG1": 1.0, "ENSG2": 0.0}
    tv, js = _distribution_metrics(left, right)
    assert tv >= 0.0
    assert js >= 0.0
    assert pd.notna(js)


def test_run_v3_gwas_integration_pilot_outputs_diagnostic_shift(tmp_path) -> None:
    path_root = tmp_path / "paths"
    locus = path_root / "locus_000.synthetic"
    locus.mkdir(parents=True)
    _path_features().to_parquet(locus / "path_features.parquet", index=False)
    alpha = pd.DataFrame(
        [
            {
                "signal_id": "s1",
                "locus_id": "l1",
                "component_index": 1,
                "variant_id_grch38": "1:10:A:G",
                "alpha_raw": 0.7,
                "alpha_retained_norm": 0.7,
                "variant_qc_status": "PASS",
            },
            {
                "signal_id": "s1",
                "locus_id": "l1",
                "component_index": 1,
                "variant_id_grch38": "1:20:C:T",
                "alpha_raw": 0.3,
                "alpha_retained_norm": 0.3,
                "variant_qc_status": "PASS",
            },
        ]
    )
    qc = pd.DataFrame(
        [
            {
                "signal_id": "s1",
                "locus_id": "l1",
                "component_index": 1,
                "cs_id": "CS1",
                "cs_purity": 0.8,
                "retained_alpha_mass": 1.0,
                "signal_qc_status": "PASS",
            }
        ]
    )
    alpha_path = tmp_path / "signal_alpha.parquet"
    qc_path = tmp_path / "signal_qc.parquet"
    model_path = tmp_path / "model.json"
    alpha.to_parquet(alpha_path, index=False)
    qc.to_parquet(qc_path, index=False)
    _model().write_json(model_path)
    output = tmp_path / "out"

    decision = run_v3_gwas_integration_pilot(
        V3GwasInputs(
            signal_alpha=alpha_path,
            signal_qc=qc_path,
            path_build_root=path_root,
            model=model_path,
            output_dir=output,
        )
    )

    assert decision["overall_decision"] == "DIAGNOSTIC_PASS"
    assert decision["claim_boundary"]["no_performance_claim"] is True
    summary = pd.read_parquet(output / "v3_gwas_signal_summary.parquet")
    assert summary.loc[0, "tv_distance_baseline_final"] > 0.0
    assert (output / "v3_gwas_pair_score_decomposition.parquet").exists()
    assert (output / "v3_gwas_integration_freeze_manifest.json").exists()
