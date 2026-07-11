from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd

from rpfm import __version__
from rpfm.baselines import audit_baselines
from rpfm.benchmark import run_toy_benchmark, run_v3_residual_benchmark
from rpfm.domain.encode_re2g import run_encode_re2g_residual_scaffold
from rpfm.domain.v3_1 import V31SprintConfig, run_v3_1_residual_decontamination_sprint
from rpfm.domain.v3_2 import V32IdentifiabilityConfig, run_v3_2_identifiability_rescue
from rpfm.domain.v3_2_rescue import V32EvidenceRescueConfig, run_v3_2_contact_label_rescue
from rpfm.domain.v3_3 import V33SourceAwareConfig, run_v3_3_source_aware_contact_gating
from rpfm.domain.v3_3b import V33BFeasibilityConfig, run_v3_3b_intact_hic_residual_feasibility
from rpfm.domain.v4 import load_v4_config, run_v4_step
from rpfm.domain.v4_1 import load_v4_1_config, run_v4_1_step
from rpfm.domain.v4_2 import V42DryRunConfig, run_v4_2_download_manifest_dry_run
from rpfm.domain.v4_2b import (
    V42BQtlMpraDryRunConfig,
    run_v4_2b_qtl_mpra_file_selection_dry_run,
)
from rpfm.domain.v4_2c import V42CQtlFreezeConfig, run_v4_2c_qtl_credible_set_freeze
from rpfm.domain.v4_3 import (
    V43MpraDenominatorConfig,
    run_v4_3_mpra_variant_effect_denominator_rescue,
)
from rpfm.domain.v4_4 import V44MpraOverlapConfig, run_v4_4_mpra_overlap_audit
from rpfm.domain.v4_5 import V45MpraGeneBridgeConfig, run_v4_5_mpra_to_gene_bridge_audit
from rpfm.domain.v4_6 import (
    V46TaskMatchedDiscoveryConfig,
    run_v4_6_task_matched_denominator_discovery,
)
from rpfm.domain.v4_7 import (
    V47DenominatorFreezeConfig,
    run_v4_7_denominator_freeze_tapseq_rescue,
)
from rpfm.domain.v4_8 import (
    V48TapseqDenominatorConfig,
    run_v4_8_tapseq_denominator_reconstruction,
)
from rpfm.domain.v4_9 import (
    V49TapseqAttributionConfig,
    run_v4_9_tapseq_overlap_attribution,
)
from rpfm.domain.v4_10 import (
    V410TapseqSpecificGraphConfig,
    run_v4_10_tapseq_specific_graph,
)
from rpfm.domain.v4_11 import (
    V411Re2GContactRescueConfig,
    run_v4_11_re2g_contact_file_rescue,
)
from rpfm.domain.v4_12 import (
    V412Re2GTwoStageRescueConfig,
    run_v4_12_re2g_two_stage_rescue,
)
from rpfm.domain.v4_13 import (
    V413DistalDenominatorConfig,
    run_v4_13_distal_denominator_reconstruction,
)
from rpfm.domain.v4_14 import (
    V414DirectEvidenceOverlapConfig,
    run_v4_14_direct_evidence_overlap,
)
from rpfm.domain.v4_15 import (
    V415EvaluationScaffoldConfig,
    run_v4_15_evaluation_scaffold,
)
from rpfm.domain.v4_16 import (
    V416FormalEvaluationConfig,
    run_v4_16_formal_evaluation,
)
from rpfm.domain.v4_17 import (
    V417CalibrationControlsConfig,
    run_v4_17_calibration_controls,
)
from rpfm.domain.v4_18 import (
    V418QueryArtifactValidationConfig,
    run_v4_18_query_artifact_validation,
)
from rpfm.domain.v4_19 import (
    V419QueryObjectiveRescueConfig,
    run_v4_19_query_objective_rescue,
)
from rpfm.domain.v4_20 import (
    V420DecompositionGateConfig,
    run_v4_20_decomposition_gate,
)
from rpfm.domain.v4_21 import (
    V421MatchedCoverageSelectiveGateConfig,
    run_v4_21_matched_coverage_selective_gate,
)
from rpfm.domain.v4_22 import (
    V422FormalSetEfficiencyConfig,
    run_v4_22_formal_set_efficiency,
)
from rpfm.domain.v4_23 import (
    V423ConformalRiskControlConfig,
    run_v4_23_conformal_risk_control,
)
from rpfm.errors import RPFMError
from rpfm.finemap import LambdaFit, build_signal_contract, qc_susie_alpha, write_signal_contract
from rpfm.ingest import harmonize_sumstats_file, qc_sumstats_file
from rpfm.inference import (
    LinearPathModel,
    ReasonCodes,
    V3ResidualModelArtifact,
    aggregate_path_scores,
    infer_signal,
    score_v3_candidates,
    write_toy_model,
)
from rpfm.learning import TrainingConfig, train_element_first, write_training_result
from rpfm.loci import discover_distance_loci, export_locus_variant_ids
from rpfm.qc import audit_ld_matrix, audit_plink_ld_bundle
from rpfm.paths import build_paths, write_path_build
from rpfm.pilot import (
    Phase4bInputs,
    Phase4bSanityInputs,
    Phase5Config,
    V3GwasInputs,
    run_blood_trait_pilot,
    run_phase4b_residual_utility_gate,
    run_phase4b_sanity_audit,
    run_v3_gwas_integration_pilot,
)
from rpfm.runtime import archive_code_snapshot, create_run_manifest, write_manifest


def _read_json(path: str | Path) -> dict[str, object]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _write_json(value: object, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_frame(path: str | Path) -> pd.DataFrame:
    value = Path(path)
    if value.suffix == ".parquet":
        return pd.read_parquet(value)
    separator = "\t" if value.suffix in {".tsv", ".txt"} else ","
    return pd.read_csv(value, sep=separator)


def _lambda_fit(payload: dict[str, object]) -> LambdaFit:
    return LambdaFit(
        lambda_value=float(payload["lambda"]),
        alpha=_read_frame(str(payload["alpha"])),
        pip=_read_frame(str(payload["pip"])),
        credible_sets=_read_frame(str(payload["credible_sets"])),
        converged=bool(payload["converged"]),
    )


def _alpha_from_payload(payload: dict[str, object], threshold: float):
    variants = payload.get("variants")
    if not isinstance(variants, list):
        raise ValueError("alpha input requires a variants array")
    alpha: dict[str, float] = {}
    qc: dict[str, bool] = {}
    for row in variants:
        if not isinstance(row, dict):
            raise ValueError("variant rows must be JSON objects")
        variant_id = str(row["variant_id"])
        alpha[variant_id] = float(row["alpha"])
        qc[variant_id] = bool(row["qc_pass"])
    return qc_susie_alpha(
        str(payload["signal_id"]), alpha, qc, min_retained_mass=threshold
    )


def _cmd_qc_alpha(args: argparse.Namespace) -> int:
    result = _alpha_from_payload(_read_json(args.input), args.min_retained_mass)
    _write_json(result.to_dict(), args.output)
    return 2 if result.excluded else 0


def _cmd_infer(args: argparse.Namespace) -> int:
    payload = _read_json(args.input)
    alpha_qc = _alpha_from_payload(payload, args.min_retained_mass)
    raw_reasons = payload.get("reason_codes", {})
    if not isinstance(raw_reasons, dict):
        raise ValueError("reason_codes must be an object keyed by variant_id")
    reasons = {
        variant_id: ReasonCodes(**values)
        for variant_id, values in raw_reasons.items()
        if isinstance(values, dict)
    }
    gene_scores = payload.get("gene_scores", {})
    context_scores = None
    if args.path_features:
        records = _read_frame(args.path_features).to_dict(orient="records")
        model = LinearPathModel.from_json(args.model) if args.model else LinearPathModel.toy()
        aggregation = aggregate_path_scores(records, model)
        gene_scores = aggregation.gene_scores
        context_scores = aggregation.context_scores
    result = infer_signal(
        alpha_qc,
        gene_scores,
        payload.get("assignability", {}),
        temperature=args.temperature,
        assignment_threshold=args.assignment_threshold,
        credible_set_coverage=args.credible_set_coverage,
        reason_codes=reasons,
        context_scores=context_scores,
    )
    _write_json({"alpha_qc": alpha_qc.to_dict(), "inference": result.to_dict()}, args.output)
    return 0


def _cmd_export_signals(args: argparse.Namespace) -> int:
    manifest = _read_json(args.manifest)
    selected_payload = manifest["selected_fit"]
    if not isinstance(selected_payload, dict):
        raise ValueError("selected_fit must be an object")
    comparison_payloads = manifest.get("comparison_fits", [])
    if not isinstance(comparison_payloads, list):
        raise ValueError("comparison_fits must be an array")
    bundle = build_signal_contract(
        run_id=str(manifest["run_id"]),
        ld_reference_id=str(manifest["ld_reference_id"]),
        analysis_role=str(manifest["analysis_role"]),
        locus_id=str(manifest["locus_id"]),
        variants=_read_frame(str(manifest["variants"])),
        selected_fit=_lambda_fit(selected_payload),
        comparisons=[_lambda_fit(item) for item in comparison_payloads if isinstance(item, dict)],
        expected_lambdas=[float(value) for value in manifest.get("expected_lambdas", [])],
        ld_qc_status=str(manifest["ld_qc_status"]),
        shrinkage_tier=str(manifest["shrinkage_tier"]),
        min_retained_alpha_mass=args.min_retained_mass,
        min_cs_purity=args.min_cs_purity,
    )
    write_signal_contract(bundle, args.output_dir)
    write_manifest(
        create_run_manifest(
            command=sys.argv,
            config=manifest,
            input_paths=[args.manifest],
            random_seed=int(manifest.get("random_seed", 20260620)),
        ),
        Path(args.output_dir) / "provenance.json",
    )
    return 0


def _cmd_build_paths(args: argparse.Namespace) -> int:
    variants = _read_frame(args.variants)
    evidence = [_read_frame(path) for path in args.evidence]
    promoters = _read_frame(args.promoters) if args.promoters else None
    result = build_paths(
        variants,
        evidence,
        promoters=promoters,
        window_bp=args.window_bp,
    )
    write_path_build(result, args.output_dir)
    inputs = [args.variants, *args.evidence]
    if args.promoters:
        inputs.append(args.promoters)
    write_manifest(
        create_run_manifest(
            command=sys.argv,
            config={"window_bp": args.window_bp, "schema_version": "2.0.0"},
            input_paths=inputs,
            random_seed=args.random_seed,
        ),
        Path(args.output_dir) / "provenance.json",
    )
    _write_json(result.diagnostics, Path(args.output_dir) / "path_diagnostics.json")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    pairs = _read_frame(args.input)
    features = tuple(value.strip() for value in args.features.split(",") if value.strip())
    if not features:
        raise ValueError("--features must contain at least one feature")
    result = train_element_first(
        pairs,
        features,
        config=TrainingConfig(
            random_seed=args.random_seed,
            calibration_fraction=args.calibration_fraction,
            outer_folds=args.outer_folds,
            min_assay_completeness=args.min_assay_completeness,
            min_calibration_class_count=args.min_calibration_class_count,
            min_temperature_queries=args.min_temperature_queries,
            assignment_call_threshold=args.assignment_threshold,
        ),
    )
    write_training_result(result, args.output_dir)
    write_manifest(
        create_run_manifest(
            command=sys.argv,
            config={
                "schema_version": "2.0.0",
                "features": features,
                "calibration_fraction": args.calibration_fraction,
                "outer_folds": args.outer_folds,
                "min_assay_completeness": args.min_assay_completeness,
                "min_calibration_class_count": args.min_calibration_class_count,
                "min_temperature_queries": args.min_temperature_queries,
                "assignment_threshold": args.assignment_threshold,
            },
            input_paths=[args.input],
            random_seed=args.random_seed,
        ),
        Path(args.output_dir) / "provenance.json",
    )
    return 0


def _cmd_v3_export_default_model(args: argparse.Namespace) -> int:
    V3ResidualModelArtifact.default().write_json(args.output)
    return 0


def _cmd_v3_score(args: argparse.Namespace) -> int:
    frame = _read_frame(args.input)
    model = V3ResidualModelArtifact.from_json(args.model) if args.model else V3ResidualModelArtifact.default()
    scored = score_v3_candidates(frame, model)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".parquet":
        scored.to_parquet(output, index=False)
    else:
        scored.to_csv(output, sep="\t" if output.suffix in {".tsv", ".txt"} else ",", index=False)
    return 0


def _cmd_v3_benchmark(args: argparse.Namespace) -> int:
    run_v3_residual_benchmark(
        args.input,
        args.output_dir,
        model_path=args.model,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.random_seed,
        command=sys.argv,
    )
    return 0


def _cmd_v3_encode_re2g_scaffold(args: argparse.Namespace) -> int:
    run_encode_re2g_residual_scaffold(
        output_dir=args.output_dir,
        seed=args.random_seed,
        residual_l2_penalty=args.residual_l2_penalty,
        command=sys.argv,
    )
    return 0


def _cmd_v3_gwas_pilot(args: argparse.Namespace) -> int:
    run_v3_gwas_integration_pilot(
        V3GwasInputs(
            signal_alpha=Path(args.signal_alpha),
            signal_qc=Path(args.signal_qc),
            path_build_root=Path(args.path_build_root),
            model=Path(args.model),
            output_dir=Path(args.output_dir),
            max_signals=args.max_signals,
        ),
        command=sys.argv,
    )
    return 0


def _cmd_v3_phase4b(args: argparse.Namespace) -> int:
    run_phase4b_residual_utility_gate(
        Phase4bInputs(
            gwas_pilot_root=Path(args.gwas_pilot_root),
            signal_alpha=Path(args.signal_alpha),
            signal_qc=Path(args.signal_qc),
            model=Path(args.model),
            output_dir=Path(args.output_dir),
            distal_bp_threshold=args.distal_bp_threshold,
            high_retained_alpha_threshold=args.high_retained_alpha_threshold,
            low_baseline_top_probability=args.low_baseline_top_probability,
            shift_tv_threshold=args.shift_tv_threshold,
            entropy_reduction_threshold=args.entropy_reduction_threshold,
        ),
        command=sys.argv,
    )
    return 0


def _cmd_v3_phase4b_sanity(args: argparse.Namespace) -> int:
    run_phase4b_sanity_audit(
        Phase4bSanityInputs(
            gwas_pilot_root=Path(args.gwas_pilot_root),
            phase4b_root=Path(args.phase4b_root),
            signal_alpha=Path(args.signal_alpha),
            signal_qc=Path(args.signal_qc),
            model=Path(args.model),
            output_dir=Path(args.output_dir),
            random_seed=args.random_seed,
            spike_size=args.spike_size,
            shift_tv_threshold=args.shift_tv_threshold,
        ),
        command=sys.argv,
    )
    return 0


def _cmd_v3_1_decontamination(args: argparse.Namespace) -> int:
    run_v3_1_residual_decontamination_sprint(
        V31SprintConfig(
            output_dir=Path(args.output_dir),
            previous_v3_root=Path(args.previous_v3_root),
            gwas_pilot_root=Path(args.gwas_pilot_root),
            signal_alpha=Path(args.signal_alpha),
            signal_qc=Path(args.signal_qc),
            seed=args.random_seed,
            residual_l2_penalty=args.residual_l2_penalty,
            query_min_direct_candidates=args.query_min_direct_candidates,
            query_min_direct_fraction=args.query_min_direct_fraction,
            null_replicates=args.null_replicates,
        ),
        command=sys.argv,
    )
    return 0


def _cmd_v3_2_identifiability_rescue(args: argparse.Namespace) -> int:
    run_v3_2_identifiability_rescue(
        V32IdentifiabilityConfig(
            output_dir=Path(args.output_dir),
            v3_1_root=Path(args.v3_1_root),
            rescued_contact_pairs=Path(args.rescued_contact_pairs)
            if args.rescued_contact_pairs
            else None,
            seed=args.random_seed,
            audit_mode=args.audit_mode,
            null_replicates=args.null_replicates,
            bootstrap_replicates=args.bootstrap_replicates,
            min_contact_supported_positives=args.min_contact_supported_positives,
            min_contact_supported_nonhits=args.min_contact_supported_nonhits,
            min_direct_supported_query_fraction=args.min_direct_supported_query_fraction,
            min_distal_contact_supported_positives=args.min_distal_contact_supported_positives,
            min_primary_positive_count=args.min_primary_positive_count,
            max_delta_auprc_ci_width=args.max_delta_auprc_ci_width,
            collinearity_threshold=args.collinearity_threshold,
            min_feature_nonzero_rate=args.min_feature_nonzero_rate,
            run_formal_evaluation=args.run_formal_evaluation,
        ),
        command=sys.argv,
    )
    return 0


def _cmd_v3_2_contact_label_rescue(args: argparse.Namespace) -> int:
    run_v3_2_contact_label_rescue(
        V32EvidenceRescueConfig(
            output_dir=Path(args.output_dir),
            v3_1_root=Path(args.v3_1_root),
            storage_root=Path(args.storage_root),
            promoter_window_bp=args.promoter_window_bp,
            max_auto_download_bytes=args.max_auto_download_bytes,
        ),
        command=sys.argv,
    )
    return 0


def _cmd_v3_3_source_aware_contact_gating(args: argparse.Namespace) -> int:
    run_v3_3_source_aware_contact_gating(
        V33SourceAwareConfig(
            output_dir=Path(args.output_dir),
            v3_1_root=Path(args.v3_1_root),
            primary_contact_pairs=Path(args.primary_contact_pairs),
            seed=args.random_seed,
            audit_mode=args.audit_mode,
            null_replicates=args.null_replicates,
            min_source_supported_positives=args.min_source_supported_positives,
            min_source_supported_nonhits=args.min_source_supported_nonhits,
            min_source_nonzero_rate=args.min_source_nonzero_rate,
            min_conditional_delta_auprc=args.min_conditional_delta_auprc,
            collinearity_threshold=args.collinearity_threshold,
            max_log_loss_delta=args.max_log_loss_delta,
            max_brier_delta=args.max_brier_delta,
        ),
        command=sys.argv,
    )
    return 0


def _cmd_v3_3b_intact_hic_residual_feasibility(args: argparse.Namespace) -> int:
    run_v3_3b_intact_hic_residual_feasibility(
        V33BFeasibilityConfig(
            output_dir=Path(args.output_dir),
            v3_1_root=Path(args.v3_1_root),
            selected_contact_pairs=Path(args.selected_contact_pairs),
            seed=args.random_seed,
            audit_mode=args.audit_mode,
            bootstrap_replicates=args.bootstrap_replicates,
            null_replicates=args.null_replicates,
            n_folds=args.n_folds,
            l2_penalty=args.l2_penalty,
            low_baseline_probability_threshold=args.low_baseline_probability_threshold,
            min_primary_positive_count=args.min_primary_positive_count,
            min_primary_nonhit_count=args.min_primary_nonhit_count,
            max_log_loss_delta=args.max_log_loss_delta,
            max_brier_delta=args.max_brier_delta,
            min_practical_delta_auprc=args.min_practical_delta_auprc,
        ),
        command=sys.argv,
    )
    return 0


def _cmd_v4_step(args: argparse.Namespace) -> int:
    config = load_v4_config(args.config)
    if getattr(args, "output_dir", None):
        config = type(config)(**{**config.__dict__, "output_dir": Path(args.output_dir)})
    run_v4_step(config, args.v4_step, command=sys.argv)
    return 0


def _cmd_v4_1_step(args: argparse.Namespace) -> int:
    config = load_v4_1_config(args.config)
    if getattr(args, "output_dir", None):
        config = type(config)(**{**config.__dict__, "output_dir": Path(args.output_dir)})
    run_v4_1_step(config, args.v4_1_step, command=sys.argv)
    return 0


def _cmd_v4_2_download_manifest_dryrun(args: argparse.Namespace) -> int:
    config = V42DryRunConfig(output_dir=Path(args.output_dir))
    run_v4_2_download_manifest_dry_run(config, command=sys.argv)
    return 0


def _cmd_v4_2b_qtl_mpra_file_selection_dryrun(args: argparse.Namespace) -> int:
    config = V42BQtlMpraDryRunConfig(
        output_dir=Path(args.output_dir),
        probe_primary_qtl_sizes=not args.skip_primary_size_probe,
        probe_secondary_qtl_sizes=args.probe_secondary_size,
        probe_optional_lbf_sizes=args.probe_optional_lbf_sizes,
        max_auto_download_bytes=args.max_auto_download_bytes,
        size_probe_workers=args.size_probe_workers,
        size_probe_retries=args.size_probe_retries,
    )
    run_v4_2b_qtl_mpra_file_selection_dry_run(config, command=sys.argv)
    return 0


def _cmd_v4_2c_qtl_credible_set_freeze(args: argparse.Namespace) -> int:
    config = V42CQtlFreezeConfig(
        selection_manifest=Path(args.selection_manifest),
        output_dir=Path(args.output_dir),
        workers=args.workers,
        retries=args.retries,
        max_file_bytes=args.max_file_bytes,
        redownload_mismatched=args.redownload_mismatched,
    )
    run_v4_2c_qtl_credible_set_freeze(config, command=sys.argv)
    return 0


def _cmd_v4_3_mpra_denominator_rescue(args: argparse.Namespace) -> int:
    config = V43MpraDenominatorConfig(
        output_dir=Path(args.output_dir),
        raw_dir=Path(args.raw_dir),
        tool_path=Path(args.tool_path),
        max_auto_download_bytes=args.max_auto_download_bytes,
        retries=args.retries,
    )
    run_v4_3_mpra_variant_effect_denominator_rescue(config, command=sys.argv)
    return 0


def _cmd_v4_4_mpra_overlap_audit(args: argparse.Namespace) -> int:
    config = V44MpraOverlapConfig(
        mpra_registry=Path(args.mpra_registry),
        signal_alpha=Path(args.signal_alpha),
        candidate_universe=Path(args.candidate_universe),
        abc_overlap_registry=Path(args.abc_overlap_registry),
        sting_queries=Path(args.sting_queries),
        sting_pairs=Path(args.sting_pairs),
        output_dir=Path(args.output_dir),
    )
    run_v4_4_mpra_overlap_audit(config, command=sys.argv)
    return 0


def _cmd_v4_5_mpra_gene_bridge_audit(args: argparse.Namespace) -> int:
    config = V45MpraGeneBridgeConfig(
        mpra_registry=Path(args.mpra_registry),
        candidate_universe=Path(args.candidate_universe),
        abc_overlap_registry=Path(args.abc_overlap_registry),
        qtl_checksum_manifest=Path(args.qtl_checksum_manifest),
        v44_candidate_overlap=Path(args.v44_candidate_overlap),
        output_dir=Path(args.output_dir),
        max_qtl_files=args.max_qtl_files,
    )
    run_v4_5_mpra_to_gene_bridge_audit(config, command=sys.argv)
    return 0


def _cmd_v4_6_task_matched_denominator_discovery(args: argparse.Namespace) -> int:
    config = V46TaskMatchedDiscoveryConfig(
        output_dir=Path(args.output_dir),
        network_probe=not args.skip_network_probe,
        timeout_seconds=args.timeout_seconds,
        max_auto_download_bytes=args.max_auto_download_bytes,
        min_ready_positives=args.min_ready_positives,
        min_ready_nonhits=args.min_ready_nonhits,
    )
    run_v4_6_task_matched_denominator_discovery(config, command=sys.argv)
    return 0


def _cmd_v4_7_denominator_freeze_tapseq_rescue(args: argparse.Namespace) -> int:
    config = V47DenominatorFreezeConfig(
        v46_recommendations=Path(args.v46_recommendations),
        output_dir=Path(args.output_dir),
        raw_dir=Path(args.raw_dir),
        max_auto_download_bytes=args.max_auto_download_bytes,
        timeout_seconds=args.timeout_seconds,
        redownload_mismatched=args.redownload_mismatched,
    )
    run_v4_7_denominator_freeze_tapseq_rescue(config, command=sys.argv)
    return 0


def _cmd_v4_8_tapseq_denominator_reconstruction(args: argparse.Namespace) -> int:
    config = V48TapseqDenominatorConfig(
        v47_output_dir=Path(args.v47_output_dir),
        v47_raw_dir=Path(args.v47_raw_dir),
        candidate_universe=Path(args.candidate_universe),
        output_dir=Path(args.output_dir),
        min_positive_pairs=args.min_positive_pairs,
        min_assayed_nonhit_pairs=args.min_assayed_nonhit_pairs,
        min_direct_supported_positive_pairs=args.min_direct_supported_positive_pairs,
        min_direct_supported_nonhit_pairs=args.min_direct_supported_nonhit_pairs,
        min_direct_supported_query_fraction=args.min_direct_supported_query_fraction,
        min_multi_gene_direct_supported_queries=args.min_multi_gene_direct_supported_queries,
    )
    run_v4_8_tapseq_denominator_reconstruction(config, command=sys.argv)
    return 0


def _cmd_v4_9_tapseq_overlap_attribution(args: argparse.Namespace) -> int:
    config = V49TapseqAttributionConfig(
        v48_output_dir=Path(args.v48_output_dir),
        candidate_universe=Path(args.candidate_universe),
        output_dir=Path(args.output_dir),
    )
    run_v4_9_tapseq_overlap_attribution(config, command=sys.argv)
    return 0


def _cmd_v4_10_tapseq_specific_graph(args: argparse.Namespace) -> int:
    contexts = tuple(value.strip() for value in args.nasser_contexts.split(",") if value.strip())
    config = V410TapseqSpecificGraphConfig(
        v48_output_dir=Path(args.v48_output_dir),
        nasser_root=Path(args.nasser_root),
        encode_contact_dir=Path(args.encode_contact_dir),
        engreitz_k562_label_file=Path(args.engreitz_k562_label_file),
        output_dir=Path(args.output_dir),
        nasser_contexts=contexts or V410TapseqSpecificGraphConfig().nasser_contexts,
        promoter_window_bp=args.promoter_window_bp,
        min_positive_pairs=args.min_positive_pairs,
        min_assayed_nonhit_pairs=args.min_assayed_nonhit_pairs,
        min_direct_supported_positive_pairs=args.min_direct_supported_positive_pairs,
        min_direct_supported_nonhit_pairs=args.min_direct_supported_nonhit_pairs,
        min_direct_supported_query_fraction=args.min_direct_supported_query_fraction,
        min_distal_direct_supported_positives=args.min_distal_direct_supported_positives,
        min_multigene_direct_supported_queries=args.min_multigene_direct_supported_queries,
        random_seed=args.random_seed,
    )
    run_v4_10_tapseq_specific_graph(config, command=sys.argv)
    return 0


def _cmd_v4_11_re2g_contact_file_rescue(args: argparse.Namespace) -> int:
    config = V411Re2GContactRescueConfig(
        output_dir=Path(args.output_dir),
        v48_output_dir=Path(args.v48_output_dir),
        v410_output_dir=Path(args.v410_output_dir),
        local_re2g_dir=Path(args.local_re2g_dir),
        local_contact_dir=Path(args.local_contact_dir),
        encode_re2g_annotation=args.encode_re2g_annotation,
        encode_contact_experiment=args.encode_contact_experiment,
        timeout_seconds=args.timeout_seconds,
        random_seed=args.random_seed,
    )
    run_v4_11_re2g_contact_file_rescue(config, command=sys.argv)
    return 0


def _cmd_v4_12_re2g_two_stage_rescue(args: argparse.Namespace) -> int:
    config = V412Re2GTwoStageRescueConfig(
        output_dir=Path(args.output_dir),
        v48_output_dir=Path(args.v48_output_dir),
        v410_output_dir=Path(args.v410_output_dir),
        v411_output_dir=Path(args.v411_output_dir),
        download_dir=Path(args.download_dir),
        chunk_size=args.chunk_size,
        random_seed=args.random_seed,
    )
    run_v4_12_re2g_two_stage_rescue(config, command=sys.argv)
    return 0


def _cmd_v4_13_distal_denominator_reconstruction(args: argparse.Namespace) -> int:
    config = V413DistalDenominatorConfig(
        output_dir=Path(args.output_dir),
        v47_output_dir=Path(args.v47_output_dir),
        v47_raw_dir=Path(args.v47_raw_dir),
        fulco_xlsx=Path(args.fulco_xlsx),
        random_seed=args.random_seed,
        min_distal_positive_pairs=args.min_distal_positive_pairs,
        min_distal_assayed_nonhit_pairs=args.min_distal_assayed_nonhit_pairs,
        min_distal_query_count=args.min_distal_query_count,
        primary_distal_threshold_bp=args.primary_distal_threshold_bp,
    )
    run_v4_13_distal_denominator_reconstruction(config, command=sys.argv)
    return 0


def _cmd_v4_14_direct_evidence_overlap(args: argparse.Namespace) -> int:
    contexts = tuple(value.strip() for value in args.nasser_contexts.split(",") if value.strip())
    config = V414DirectEvidenceOverlapConfig(
        output_dir=Path(args.output_dir),
        v413_output_dir=Path(args.v413_output_dir),
        nasser_root=Path(args.nasser_root),
        encode_contact_dir=Path(args.encode_contact_dir),
        re2g_dir=Path(args.re2g_dir),
        nasser_contexts=contexts or V414DirectEvidenceOverlapConfig().nasser_contexts,
        promoter_window_bp=args.promoter_window_bp,
        random_seed=args.random_seed,
        chunk_size=args.chunk_size,
        primary_distal_threshold_bp=args.primary_distal_threshold_bp,
        min_direct_supported_positive_pairs=args.min_direct_supported_positive_pairs,
        min_direct_supported_nonhit_pairs=args.min_direct_supported_nonhit_pairs,
        min_direct_supported_query_fraction=args.min_direct_supported_query_fraction,
        min_distal_direct_supported_positives=args.min_distal_direct_supported_positives,
        min_multigene_direct_supported_queries=args.min_multigene_direct_supported_queries,
        full_score_re2g_policy=args.full_score_re2g_policy,
    )
    run_v4_14_direct_evidence_overlap(config, command=sys.argv)
    return 0


def _cmd_v4_15_evaluation_scaffold(args: argparse.Namespace) -> int:
    config = V415EvaluationScaffoldConfig(
        output_dir=Path(args.output_dir),
        v414_output_dir=Path(args.v414_output_dir),
        random_seed=args.random_seed,
        bootstrap_replicates=args.bootstrap_replicates,
        residual_l2_penalty=args.residual_l2_penalty,
        baseline_c=args.baseline_c,
        primary_distal_threshold_bp=args.primary_distal_threshold_bp,
        min_train_positive_pairs=args.min_train_positive_pairs,
        min_train_nonhit_pairs=args.min_train_nonhit_pairs,
        min_eval_positive_pairs=args.min_eval_positive_pairs,
        min_eval_nonhit_pairs=args.min_eval_nonhit_pairs,
    )
    run_v4_15_evaluation_scaffold(config, command=sys.argv)
    return 0


def _cmd_v4_16_formal_evaluation(args: argparse.Namespace) -> int:
    config = V416FormalEvaluationConfig(
        output_dir=Path(args.output_dir),
        v415_output_dir=Path(args.v415_output_dir),
        random_seed=args.random_seed,
        bootstrap_replicates=args.bootstrap_replicates,
        null_replicates=args.null_replicates,
        min_eval_positive_pairs=args.min_eval_positive_pairs,
        min_eval_nonhit_pairs=args.min_eval_nonhit_pairs,
        max_global_auprc_worsening=args.max_global_auprc_worsening,
        max_global_logloss_worsening=args.max_global_logloss_worsening,
        null_alpha=args.null_alpha,
    )
    run_v4_16_formal_evaluation(config, command=sys.argv)
    return 0


def _cmd_v4_17_calibration_controls(args: argparse.Namespace) -> int:
    config = V417CalibrationControlsConfig(
        output_dir=Path(args.output_dir),
        v415_output_dir=Path(args.v415_output_dir),
        random_seed=args.random_seed,
        bootstrap_replicates=args.bootstrap_replicates,
        null_replicates=args.null_replicates,
        residual_l2_penalty=args.residual_l2_penalty,
        min_eval_positive_pairs=args.min_eval_positive_pairs,
        min_eval_nonhit_pairs=args.min_eval_nonhit_pairs,
        max_calibrated_logloss_worsening_ci=args.max_calibrated_logloss_worsening_ci,
        max_calibrated_brier_worsening_ci=args.max_calibrated_brier_worsening_ci,
        min_no_source_count_retention_fraction=args.min_no_source_count_retention_fraction,
    )
    run_v4_17_calibration_controls(config, command=sys.argv)
    return 0


def _cmd_v4_18_query_artifact_validation(args: argparse.Namespace) -> int:
    config = V418QueryArtifactValidationConfig(
        output_dir=Path(args.output_dir),
        v417_output_dir=Path(args.v417_output_dir),
        storage_root=Path(args.storage_root),
        random_seed=args.random_seed,
        bootstrap_replicates=args.bootstrap_replicates,
        null_replicates=args.null_replicates,
        min_eval_queries=args.min_eval_queries,
        min_eval_positive_queries=args.min_eval_positive_queries,
        min_eval_positive_pairs=args.min_eval_positive_pairs,
        min_eval_nonhit_pairs=args.min_eval_nonhit_pairs,
        query_metric_tolerance=args.query_metric_tolerance,
    )
    run_v4_18_query_artifact_validation(config, command=sys.argv)
    return 0


def _cmd_v4_19_query_objective_rescue(args: argparse.Namespace) -> int:
    config = V419QueryObjectiveRescueConfig(
        output_dir=Path(args.output_dir),
        v417_output_dir=Path(args.v417_output_dir),
        random_seed=args.random_seed,
        bootstrap_replicates=args.bootstrap_replicates,
        null_replicates=args.null_replicates,
        l2_penalty=args.l2_penalty,
        max_iter=args.max_iter,
        min_eval_queries=args.min_eval_queries,
        min_eval_positive_queries=args.min_eval_positive_queries,
        min_eval_positive_pairs=args.min_eval_positive_pairs,
        min_eval_nonhit_pairs=args.min_eval_nonhit_pairs,
        min_improvement_ci_low=args.min_improvement_ci_low,
    )
    run_v4_19_query_objective_rescue(config, command=sys.argv)
    return 0


def _cmd_v4_20_decomposition_gate(args: argparse.Namespace) -> int:
    target_coverages = tuple(
        float(value.strip()) for value in args.target_coverages.split(",") if value.strip()
    )
    config = V420DecompositionGateConfig(
        output_dir=Path(args.output_dir),
        v417_output_dir=Path(args.v417_output_dir),
        v419_output_dir=Path(args.v419_output_dir),
        target_coverages=target_coverages or V420DecompositionGateConfig().target_coverages,
        min_concentrated_queries=args.min_concentrated_queries,
        min_concentrated_positive_queries=args.min_concentrated_positive_queries,
        useful_set_fraction=args.useful_set_fraction,
        useful_set_max_size=args.useful_set_max_size,
        weak_baseline_gap_quantile=args.weak_baseline_gap_quantile,
    )
    run_v4_20_decomposition_gate(config, command=sys.argv)
    return 0


def _cmd_v4_21_matched_coverage_selective_gate(args: argparse.Namespace) -> int:
    retention_fractions = tuple(
        float(value.strip()) for value in args.retention_fractions.split(",") if value.strip()
    )
    config = V421MatchedCoverageSelectiveGateConfig(
        output_dir=Path(args.output_dir),
        v417_output_dir=Path(args.v417_output_dir),
        v419_output_dir=Path(args.v419_output_dir),
        v420_output_dir=Path(args.v420_output_dir),
        coverage_grid_min=args.coverage_grid_min,
        coverage_grid_max=args.coverage_grid_max,
        coverage_grid_step=args.coverage_grid_step,
        matched_coverage_tolerance=args.matched_coverage_tolerance,
        min_query_count=args.min_query_count,
        min_set_size_reduction=args.min_set_size_reduction,
        min_top1_delta=args.min_top1_delta,
        retention_fractions=retention_fractions
        or V421MatchedCoverageSelectiveGateConfig().retention_fractions,
        useful_set_fraction=args.useful_set_fraction,
        useful_set_max_size=args.useful_set_max_size,
    )
    run_v4_21_matched_coverage_selective_gate(config, command=sys.argv)
    return 0


def _cmd_v4_22_formal_set_efficiency(args: argparse.Namespace) -> int:
    retention_fractions = tuple(
        float(value.strip()) for value in args.retention_fractions.split(",") if value.strip()
    )
    config = V422FormalSetEfficiencyConfig(
        output_dir=Path(args.output_dir),
        v417_output_dir=Path(args.v417_output_dir),
        v419_output_dir=Path(args.v419_output_dir),
        v421_output_dir=Path(args.v421_output_dir),
        random_seed=args.random_seed,
        bootstrap_replicates=args.bootstrap_replicates,
        coverage_grid_min=args.coverage_grid_min,
        coverage_grid_max=args.coverage_grid_max,
        coverage_grid_step=args.coverage_grid_step,
        matched_coverage_tolerance=args.matched_coverage_tolerance,
        min_query_count=args.min_query_count,
        min_set_size_reduction=args.min_set_size_reduction,
        min_top1_delta=args.min_top1_delta,
        ci_alpha=args.ci_alpha,
        retention_fractions=retention_fractions
        or V422FormalSetEfficiencyConfig().retention_fractions,
        useful_set_fraction=args.useful_set_fraction,
        useful_set_max_size=args.useful_set_max_size,
    )
    run_v4_22_formal_set_efficiency(config, command=sys.argv)
    return 0


def _cmd_v4_23_conformal_risk_control(args: argparse.Namespace) -> int:
    config = V423ConformalRiskControlConfig(
        output_dir=Path(args.output_dir),
        v417_output_dir=Path(args.v417_output_dir),
        v419_output_dir=Path(args.v419_output_dir),
        random_seed=args.random_seed,
        bootstrap_replicates=args.bootstrap_replicates,
        target_coverage=args.target_coverage,
        matched_coverage_tolerance=args.matched_coverage_tolerance,
        target_selective_risk=args.target_selective_risk,
        risk_control_delta=args.risk_control_delta,
        lambda_grid_size=args.lambda_grid_size,
        family_wise_alpha=args.family_wise_alpha,
        guarantee_check_alpha=args.guarantee_check_alpha,
        min_calibration_query_count=args.min_calibration_query_count,
        min_evaluation_query_count=args.min_evaluation_query_count,
        track_b_source_id=args.track_b_source_id,
        track_b_sources_exhausted=args.track_b_sources_exhausted,
    )
    run_v4_23_conformal_risk_control(config, command=sys.argv)
    return 0


def _cmd_export_toy_model(args: argparse.Namespace) -> int:
    write_toy_model(args.output)
    return 0


def _cmd_qc_ld(args: argparse.Namespace) -> int:
    payload = _read_json(args.input)
    report = audit_ld_matrix(
        payload["matrix"],
        gwas_variant_count=payload.get("gwas_variant_count"),
        matched_variant_count=payload.get("matched_variant_count"),
        gwas_allele_frequencies=payload.get("gwas_allele_frequencies"),
        ld_allele_frequencies=payload.get("ld_allele_frequencies"),
        z_scores=payload.get("z_scores"),
        max_symmetry_error=args.max_symmetry_error,
        max_diagonal_error=args.max_diagonal_error,
        min_variant_overlap=args.min_variant_overlap,
        max_allele_frequency_difference=args.max_af_difference,
        psd_tolerance=args.psd_tolerance,
        severe_psd_tolerance=args.severe_psd_tolerance,
        z_ld_null_z_max=args.z_ld_null_z_max,
        z_ld_outlier_p_threshold=args.z_ld_outlier_p_threshold,
        max_z_ld_outlier_fraction=args.max_z_ld_outlier_fraction,
    )
    _write_json(report.to_dict(), args.output)
    return 0 if report.passed else 2


def _cmd_qc_ld_bundle(args: argparse.Namespace) -> int:
    report = audit_plink_ld_bundle(
        gwas_path=args.gwas,
        matrix_path=args.matrix,
        variants_path=args.variants,
        afreq_path=args.afreq,
        output_prefix=args.output_prefix,
        chrom=args.chrom,
        start=args.start,
        end=args.end,
        min_variant_overlap=args.min_variant_overlap,
        max_allele_frequency_difference=args.max_af_difference,
        palindromic_resolution_margin=args.palindromic_resolution_margin,
    )
    return 0 if report["passed"] else 2


def _cmd_qc_sumstats(args: argparse.Namespace) -> int:
    qc_sumstats_file(
        args.input,
        args.output,
        args.report,
        accession=args.accession,
        maf_threshold=args.maf_threshold,
        info_threshold=args.info_threshold,
        max_pz_delta_log10=args.max_pz_delta_log10,
        pz_warning_delta_log10=args.pz_warning_delta_log10,
        chunk_size=args.chunk_size,
    )
    return 0


def _cmd_harmonize(args: argparse.Namespace) -> int:
    harmonize_sumstats_file(
        args.input,
        args.output,
        args.report,
        grch37_fasta_path=args.grch37_fasta,
        grch38_fasta_path=args.grch38_fasta,
        chain_path=args.chain,
        liftover_binary=args.liftover_binary,
        bcftools_binary=args.bcftools_binary,
    )
    return 0


def _cmd_define_loci(args: argparse.Namespace) -> int:
    discover_distance_loci(
        args.input,
        args.output,
        args.report,
        p_value_threshold=args.p_value_threshold,
        flank_bp=args.flank_bp,
    )
    return 0


def _cmd_export_locus_variants(args: argparse.Namespace) -> int:
    export_locus_variant_ids(
        args.input,
        args.output,
        chrom=args.chrom,
        start=args.start,
        end=args.end,
    )
    return 0


def _cmd_archive_code(args: argparse.Namespace) -> int:
    archive_code_snapshot(
        args.project_root,
        args.output_prefix,
        run_label=args.run_label,
    )
    return 0


def _cmd_audit_baselines(args: argparse.Namespace) -> int:
    payload = _read_json(args.input)
    rows = audit_baselines(
        payload.get("available_inputs", []), payload.get("locus_overlap", {})
    )
    _write_json({"baselines": rows}, args.output)
    unavailable_core = any(
        row["tier"] == "core_mandatory" and row["status"] == "unavailable" for row in rows
    )
    return 2 if unavailable_core else 0


def _cmd_finemap(args: argparse.Namespace) -> int:
    command = [
        args.rscript,
        args.script,
        args.z,
        args.ld_rds,
        str(args.sample_size),
        str(args.max_effects),
        args.output,
    ]
    completed = subprocess.run(command, check=False)
    return completed.returncode


def _cmd_benchmark(args: argparse.Namespace) -> int:
    if args.blood_pilot:
        required = {
            "signal_alpha": args.signal_alpha,
            "signal_qc": args.signal_qc,
            "path_build_root": args.path_build_root,
            "onekg_root": args.onekg_root,
            "model": args.model,
        }
        missing = sorted(name for name, value in required.items() if not value)
        if missing:
            raise RPFMError(
                "blood pilot is missing required arguments: " + ", ".join(missing)
            )
        run_blood_trait_pilot(
            Phase5Config(
                signal_alpha=Path(args.signal_alpha),
                signal_qc=Path(args.signal_qc),
                path_build_root=Path(args.path_build_root),
                onekg_root=Path(args.onekg_root),
                model=Path(args.model),
                output_dir=Path(args.output),
                domain_query_features=(
                    Path(args.domain_query_features) if args.domain_query_features else None
                ),
                random_seed=args.random_seed,
                depth_permutations=args.depth_permutations,
            )
        )
        return 0
    if not args.toy:
        raise RPFMError(
            "full benchmark orchestration requires prepared public-data manifests; use --toy"
        )
    result = run_toy_benchmark(
        min_retained_mass=args.min_retained_mass,
        assignment_threshold=args.assignment_threshold,
    )
    _write_json(result, args.output)
    return 0


def _cmd_scaffold_only(args: argparse.Namespace) -> int:
    raise RPFMError(
        f"'{args.command}' is registered but requires the next data-pipeline milestone; "
        "no placeholder result was written"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rpfm")
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_paths_parser = subparsers.add_parser(
        "build-paths", help="build auditable variant-element-gene-context paths"
    )
    build_paths_parser.add_argument("--variants", required=True)
    build_paths_parser.add_argument("--evidence", action="append", default=[])
    build_paths_parser.add_argument("--promoters")
    build_paths_parser.add_argument("--window-bp", type=int, default=1_000_000)
    build_paths_parser.add_argument("--random-seed", type=int, default=20260620)
    build_paths_parser.add_argument("--output-dir", required=True)
    build_paths_parser.set_defaults(func=_cmd_build_paths)

    train = subparsers.add_parser("train", help="fit the leakage-safe element-first model")
    train.add_argument("--input", required=True)
    train.add_argument("--features", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--random-seed", type=int, default=20260620)
    train.add_argument("--calibration-fraction", type=float, default=0.20)
    train.add_argument("--outer-folds", type=int, default=5)
    train.add_argument("--min-assay-completeness", type=float, default=0.80)
    train.add_argument("--min-calibration-class-count", type=int, default=50)
    train.add_argument("--min-temperature-queries", type=int, default=50)
    train.add_argument("--assignment-threshold", type=float, default=0.80)
    train.set_defaults(func=_cmd_train)

    export_signals = subparsers.add_parser(
        "export-signals", help="freeze SuSiE outputs into schema-2.0 signal tables"
    )
    export_signals.add_argument("--manifest", required=True)
    export_signals.add_argument("--output-dir", required=True)
    export_signals.add_argument("--min-retained-mass", type=float, default=0.95)
    export_signals.add_argument("--min-cs-purity", type=float, default=0.50)
    export_signals.set_defaults(func=_cmd_export_signals)

    export_toy_model = subparsers.add_parser(
        "export-toy-model", help="write the frozen toy path-model artifact"
    )
    export_toy_model.add_argument("--output", required=True)
    export_toy_model.set_defaults(func=_cmd_export_toy_model)

    v3_model = subparsers.add_parser(
        "v3-export-default-model", help="write the default v3 baseline-plus-residual artifact"
    )
    v3_model.add_argument("--output", required=True)
    v3_model.set_defaults(func=_cmd_v3_export_default_model)

    v3_score = subparsers.add_parser(
        "v3-score", help="score candidate pairs with the v3 baseline-plus-gated-residual model"
    )
    v3_score.add_argument("--input", required=True)
    v3_score.add_argument("--output", required=True)
    v3_score.add_argument("--model")
    v3_score.set_defaults(func=_cmd_v3_score)

    v3_benchmark = subparsers.add_parser(
        "v3-benchmark", help="run the v3 residual feasibility benchmark"
    )
    v3_benchmark.add_argument("--input", required=True)
    v3_benchmark.add_argument("--output-dir", required=True)
    v3_benchmark.add_argument("--model")
    v3_benchmark.add_argument("--bootstrap-replicates", type=int, default=500)
    v3_benchmark.add_argument("--random-seed", type=int, default=20260628)
    v3_benchmark.set_defaults(func=_cmd_v3_benchmark)

    v3_encode = subparsers.add_parser(
        "v3-encode-re2g-scaffold",
        help="download/freeze ENCODE-rE2G labels and train/evaluate v3 offset residual",
    )
    v3_encode.add_argument("--output-dir", required=True)
    v3_encode.add_argument("--random-seed", type=int, default=20260628)
    v3_encode.add_argument("--residual-l2-penalty", type=float, default=1.0)
    v3_encode.set_defaults(func=_cmd_v3_encode_re2g_scaffold)

    v3_gwas = subparsers.add_parser(
        "v3-gwas-pilot",
        help="integrate frozen v3 residual scores into SuSiE/path-graph signals",
    )
    v3_gwas.add_argument("--signal-alpha", required=True)
    v3_gwas.add_argument("--signal-qc", required=True)
    v3_gwas.add_argument("--path-build-root", required=True)
    v3_gwas.add_argument("--model", required=True)
    v3_gwas.add_argument("--output-dir", required=True)
    v3_gwas.add_argument("--max-signals", type=int)
    v3_gwas.set_defaults(func=_cmd_v3_gwas_pilot)

    v3_phase4b = subparsers.add_parser(
        "v3-phase4b",
        help="localize residual utility and run the Phase 4b claim viability gate",
    )
    v3_phase4b.add_argument("--gwas-pilot-root", required=True)
    v3_phase4b.add_argument("--signal-alpha", required=True)
    v3_phase4b.add_argument("--signal-qc", required=True)
    v3_phase4b.add_argument("--model", required=True)
    v3_phase4b.add_argument("--output-dir", required=True)
    v3_phase4b.add_argument("--distal-bp-threshold", type=int, default=10_000)
    v3_phase4b.add_argument("--high-retained-alpha-threshold", type=float, default=0.95)
    v3_phase4b.add_argument("--low-baseline-top-probability", type=float, default=0.50)
    v3_phase4b.add_argument("--shift-tv-threshold", type=float, default=0.01)
    v3_phase4b.add_argument("--entropy-reduction-threshold", type=float, default=0.05)
    v3_phase4b.set_defaults(func=_cmd_v3_phase4b)

    v3_phase4b_sanity = subparsers.add_parser(
        "v3-phase4b-sanity",
        help="audit residual artifacts, contamination, spike-in, nulls, and candidate sensitivity",
    )
    v3_phase4b_sanity.add_argument("--gwas-pilot-root", required=True)
    v3_phase4b_sanity.add_argument("--phase4b-root", required=True)
    v3_phase4b_sanity.add_argument("--signal-alpha", required=True)
    v3_phase4b_sanity.add_argument("--signal-qc", required=True)
    v3_phase4b_sanity.add_argument("--model", required=True)
    v3_phase4b_sanity.add_argument("--output-dir", required=True)
    v3_phase4b_sanity.add_argument("--random-seed", type=int, default=20260628)
    v3_phase4b_sanity.add_argument("--spike-size", type=float, default=3.0)
    v3_phase4b_sanity.add_argument("--shift-tv-threshold", type=float, default=0.01)
    v3_phase4b_sanity.set_defaults(func=_cmd_v3_phase4b_sanity)

    v3_1 = subparsers.add_parser(
        "v3-1-decontamination",
        help="run the v3.1 residual artifact decontamination diagnostic sprint",
    )
    v3_1.add_argument("--output-dir", required=True)
    v3_1.add_argument(
        "--previous-v3-root",
        default="/mnt/d/3D_RPFM/storage/processed/v3_encode_re2g_residual_20260628",
    )
    v3_1.add_argument(
        "--gwas-pilot-root",
        default="/mnt/d/3D_RPFM/storage/processed/v3_gwas_integration_pilot_20260628",
    )
    v3_1.add_argument(
        "--signal-alpha",
        default="/mnt/d/3D_RPFM/storage/processed/finemap/polyfun_ukbb_schema2/pilot_20260623/signal_alpha.parquet",
    )
    v3_1.add_argument(
        "--signal-qc",
        default="/mnt/d/3D_RPFM/storage/processed/finemap/polyfun_ukbb_schema2/pilot_20260623/signal_qc.parquet",
    )
    v3_1.add_argument("--random-seed", type=int, default=20260628)
    v3_1.add_argument("--residual-l2-penalty", type=float, default=1.0)
    v3_1.add_argument("--query-min-direct-candidates", type=int, default=2)
    v3_1.add_argument("--query-min-direct-fraction", type=float, default=0.05)
    v3_1.add_argument("--null-replicates", type=int, default=50)
    v3_1.set_defaults(func=_cmd_v3_1_decontamination)

    v3_2 = subparsers.add_parser(
        "v3-2-identifiability-rescue",
        help="run the v3.2 contact/context identifiability rescue audit",
    )
    v3_2.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v3_2_identifiability_rescue_20260628",
    )
    v3_2.add_argument(
        "--v3-1-root",
        default="/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628",
    )
    v3_2.add_argument("--rescued-contact-pairs", default=None)
    v3_2.add_argument("--random-seed", type=int, default=20260628)
    v3_2.add_argument(
        "--audit-mode",
        choices=["custom", "quick", "standard", "final"],
        default="custom",
        help="preset null/bootstrap replicate counts; custom preserves explicit replicate arguments",
    )
    v3_2.add_argument("--null-replicates", type=int, default=20)
    v3_2.add_argument("--bootstrap-replicates", type=int, default=100)
    v3_2.add_argument("--min-contact-supported-positives", type=int, default=50)
    v3_2.add_argument("--min-contact-supported-nonhits", type=int, default=200)
    v3_2.add_argument("--min-direct-supported-query-fraction", type=float, default=0.05)
    v3_2.add_argument("--min-distal-contact-supported-positives", type=int, default=20)
    v3_2.add_argument("--min-primary-positive-count", type=int, default=100)
    v3_2.add_argument("--max-delta-auprc-ci-width", type=float, default=0.05)
    v3_2.add_argument("--collinearity-threshold", type=float, default=0.90)
    v3_2.add_argument("--min-feature-nonzero-rate", type=float, default=0.01)
    v3_2.add_argument("--run-formal-evaluation", action="store_true")
    v3_2.set_defaults(func=_cmd_v3_2_identifiability_rescue)

    v3_2_rescue = subparsers.add_parser(
        "v3-2-evidence-rescue",
        help="download small K562 contact loop files and audit rescued contact/label coverage",
    )
    v3_2_rescue.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v3_2_evidence_label_rescue_20260628",
    )
    v3_2_rescue.add_argument(
        "--v3-1-root",
        default="/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628",
    )
    v3_2_rescue.add_argument("--storage-root", default="/mnt/d/3D_RPFM/storage")
    v3_2_rescue.add_argument("--promoter-window-bp", type=int, default=2000)
    v3_2_rescue.add_argument("--max-auto-download-bytes", type=int, default=10_000_000)
    v3_2_rescue.set_defaults(func=_cmd_v3_2_contact_label_rescue)

    v3_3 = subparsers.add_parser(
        "v3-3-source-aware-contact-gating",
        help="run the v3.3 source-aware contact gating diagnostic",
    )
    v3_3.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v3_3_source_aware_contact_gating_20260629",
    )
    v3_3.add_argument(
        "--v3-1-root",
        default="/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628",
    )
    v3_3.add_argument(
        "--primary-contact-pairs",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v3_2_evidence_label_rescue_20260628/"
            "v3_2b_primary_contact_pair_scores.parquet"
        ),
    )
    v3_3.add_argument("--random-seed", type=int, default=20260629)
    v3_3.add_argument(
        "--audit-mode",
        choices=["custom", "quick", "standard", "final"],
        default="standard",
    )
    v3_3.add_argument("--null-replicates", type=int, default=20)
    v3_3.add_argument("--min-source-supported-positives", type=int, default=50)
    v3_3.add_argument("--min-source-supported-nonhits", type=int, default=200)
    v3_3.add_argument("--min-source-nonzero-rate", type=float, default=0.01)
    v3_3.add_argument("--min-conditional-delta-auprc", type=float, default=0.005)
    v3_3.add_argument("--collinearity-threshold", type=float, default=0.90)
    v3_3.add_argument("--max-log-loss-delta", type=float, default=0.0)
    v3_3.add_argument("--max-brier-delta", type=float, default=0.0)
    v3_3.set_defaults(func=_cmd_v3_3_source_aware_contact_gating)

    v3_3b = subparsers.add_parser(
        "v3-3b-intact-hic-residual-feasibility",
        help="run the V3.3b selected intact-Hi-C residual feasibility sprint",
    )
    v3_3b.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v3_3b_intact_hic_residual_feasibility_20260629"
        ),
    )
    v3_3b.add_argument(
        "--v3-1-root",
        default="/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628",
    )
    v3_3b.add_argument(
        "--selected-contact-pairs",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v3_3_source_aware_contact_gating_final_20260629/"
            "v3_3_selected_primary_contact_pairs.parquet"
        ),
    )
    v3_3b.add_argument("--random-seed", type=int, default=20260629)
    v3_3b.add_argument(
        "--audit-mode",
        choices=["custom", "quick", "standard", "final"],
        default="standard",
    )
    v3_3b.add_argument("--bootstrap-replicates", type=int, default=50)
    v3_3b.add_argument("--null-replicates", type=int, default=20)
    v3_3b.add_argument("--n-folds", type=int, default=5)
    v3_3b.add_argument("--l2-penalty", type=float, default=1.0)
    v3_3b.add_argument("--low-baseline-probability-threshold", type=float, default=0.50)
    v3_3b.add_argument("--min-primary-positive-count", type=int, default=100)
    v3_3b.add_argument("--min-primary-nonhit-count", type=int, default=200)
    v3_3b.add_argument("--max-log-loss-delta", type=float, default=0.0)
    v3_3b.add_argument("--max-brier-delta", type=float, default=0.0)
    v3_3b.add_argument("--min-practical-delta-auprc", type=float, default=0.005)
    v3_3b.set_defaults(func=_cmd_v3_3b_intact_hic_residual_feasibility)

    v4_commands = {
        "v4-freeze-manifest": "freeze_manifest",
        "v4-benchmark-inventory": "benchmark_inventory",
        "v4-label-registry": "label_registry",
        "v4-candidate-universe": "candidate_universe",
        "v4-baseline-s0": "baseline_s0",
        "v4-evidence-features": "evidence_features",
        "v4-feature-audit": "feature_audit",
        "v4-identifiability-gates": "identifiability_gates",
        "v4-model-evaluation": "model_evaluation",
        "v4-selective-assignment": "selective_assignment",
        "v4-final-report": "decision_report",
    }
    for command_name, step in v4_commands.items():
        v4 = subparsers.add_parser(command_name, help=f"run V4 rescue sprint step: {step}")
        v4.add_argument(
            "--config",
            default="/mnt/d/3D_RPFM/public/config/v4_rescue_20260629.yaml",
        )
        v4.add_argument("--output-dir")
        v4.set_defaults(func=_cmd_v4_step, v4_step=step)

    v4_1_commands = {
        "v4-1-resource-discovery": "resource_discovery",
        "v4-1-resource-inventory": "resource_inventory",
        "v4-1-coordinate-harmonization": "coordinate_harmonization",
        "v4-1-abc-overlap-rescue": "abc_overlap_rescue",
        "v4-1-variant-effect-ingestion": "variant_effect_ingestion",
        "v4-1-sting-beesting-ingestion": "sting_beesting_ingestion",
        "v4-1-denominator-builder": "denominator_builder",
        "v4-1-q-identifiability": "q_identifiability",
        "v4-1-r-identifiability": "r_identifiability",
        "v4-1-distance-matched-benchmarks": "distance_matched_benchmarks",
        "v4-1-direct-supported-multigene": "direct_supported_multigene",
        "v4-1-data-rescue-gates": "data_rescue_gates",
        "v4-1-identifiability-data-rescue": "final_report",
    }
    for command_name, step in v4_1_commands.items():
        v4_1 = subparsers.add_parser(command_name, help=f"run V4.1 data-rescue step: {step}")
        v4_1.add_argument(
            "--config",
            default="/mnt/d/3D_RPFM/public/config/v4_1_identifiability_data_rescue_20260629.yaml",
        )
        v4_1.add_argument("--output-dir")
        v4_1.set_defaults(func=_cmd_v4_1_step, v4_1_step=step)

    v4_2_dryrun = subparsers.add_parser(
        "v4-2-download-manifest-dryrun",
        help="probe V4.2 candidate resource URLs and estimate download/storage budget",
    )
    v4_2_dryrun.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_2_download_manifest_dryrun_20260629",
    )
    v4_2_dryrun.set_defaults(func=_cmd_v4_2_download_manifest_dryrun)

    v4_2b_dryrun = subparsers.add_parser(
        "v4-2b-qtl-mpra-file-selection-dryrun",
        help="select exact processed QTL/MPRA file URLs and estimate minimal download budget",
    )
    v4_2b_dryrun.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_2b_qtl_mpra_file_selection_dryrun_20260629"
        ),
    )
    v4_2b_dryrun.add_argument(
        "--skip-primary-size-probe",
        action="store_true",
        help="do not HEAD primary QTL credible-set files",
    )
    v4_2b_dryrun.add_argument(
        "--probe-secondary-size",
        action="store_true",
        help="HEAD secondary QTL candidate files; disabled by default for speed",
    )
    v4_2b_dryrun.add_argument(
        "--probe-optional-lbf-sizes",
        action="store_true",
        help="HEAD optional eQTL Catalogue SuSiE LBF files; they are not minimal downloads",
    )
    v4_2b_dryrun.add_argument(
        "--max-auto-download-bytes",
        type=int,
        default=5_000_000_000,
        help="single-file size guardrail for auto-download eligibility in dry-run metadata",
    )
    v4_2b_dryrun.add_argument(
        "--size-probe-workers",
        type=int,
        default=8,
        help="number of concurrent HEAD probes for exact QTL files",
    )
    v4_2b_dryrun.add_argument(
        "--size-probe-retries",
        type=int,
        default=2,
        help="retry count for transient HEAD failures",
    )
    v4_2b_dryrun.set_defaults(func=_cmd_v4_2b_qtl_mpra_file_selection_dryrun)

    v4_2c_freeze = subparsers.add_parser(
        "v4-2c-qtl-credible-set-freeze",
        help="download and freeze V4.2b primary eQTL Catalogue SuSiE credible sets",
    )
    v4_2c_freeze.add_argument(
        "--selection-manifest",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_2b_qtl_mpra_file_selection_dryrun_20260629/"
            "v4_2b_exact_file_selection_manifest.tsv"
        ),
    )
    v4_2c_freeze.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_2c_qtl_credible_set_freeze_20260629",
    )
    v4_2c_freeze.add_argument("--workers", type=int, default=6)
    v4_2c_freeze.add_argument("--retries", type=int, default=2)
    v4_2c_freeze.add_argument("--max-file-bytes", type=int, default=5_000_000_000)
    v4_2c_freeze.add_argument(
        "--redownload-mismatched",
        action="store_true",
        help="replace existing files whose size differs from the V4.2b manifest",
    )
    v4_2c_freeze.set_defaults(func=_cmd_v4_2c_qtl_credible_set_freeze)

    v4_3_mpra = subparsers.add_parser(
        "v4-3-mpra-denominator-rescue",
        help="download/convert UCSC MPRAVarDB hg38 MPRA variant-effect denominator",
    )
    v4_3_mpra.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_3_mpra_variant_effect_denominator_rescue_20260629"
        ),
    )
    v4_3_mpra.add_argument(
        "--raw-dir",
        default="/mnt/d/3D_RPFM/storage/raw/variant_effect/mpra/ucsc_mpravardb/hg38",
    )
    v4_3_mpra.add_argument(
        "--tool-path",
        default="/mnt/d/3D_RPFM/storage/tools/ucsc/bigBedToBed",
    )
    v4_3_mpra.add_argument("--max-auto-download-bytes", type=int, default=100_000_000)
    v4_3_mpra.add_argument("--retries", type=int, default=2)
    v4_3_mpra.set_defaults(func=_cmd_v4_3_mpra_denominator_rescue)

    v4_4_overlap = subparsers.add_parser(
        "v4-4-mpra-overlap-audit",
        help="audit V4.3 MPRA variant-effect overlap with SuSiE, candidate, ABC/rE2G, and STING objects",
    )
    v4_4_overlap.add_argument(
        "--mpra-registry",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_3_mpra_variant_effect_denominator_rescue_20260629/"
            "v4_3_mpravardb_variant_effect_registry.parquet"
        ),
    )
    v4_4_overlap.add_argument(
        "--signal-alpha",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/finemap/"
            "polyfun_ukbb_schema2/pilot_20260623/signal_alpha.parquet"
        ),
    )
    v4_4_overlap.add_argument(
        "--candidate-universe",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629/"
            "v4_candidate_universe.parquet"
        ),
    )
    v4_4_overlap.add_argument(
        "--abc-overlap-registry",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v4_1_identifiability_data_rescue_20260629/"
            "v4_1_abc_overlap_pair_registry.parquet"
        ),
    )
    v4_4_overlap.add_argument(
        "--sting-queries",
        default="/mnt/d/3D_RPFM/storage/processed/v2_sting_benchmark_20260625/sting_queries.parquet",
    )
    v4_4_overlap.add_argument(
        "--sting-pairs",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v2_sting_benchmark_20260625/"
            "sting_candidate_pairs.parquet"
        ),
    )
    v4_4_overlap.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_4_mpra_overlap_audit_20260629",
    )
    v4_4_overlap.set_defaults(func=_cmd_v4_4_mpra_overlap_audit)

    v4_5_bridge = subparsers.add_parser(
        "v4-5-mpra-gene-bridge-audit",
        help="audit whether MPRA variant-effect evidence bridges to candidate genes via ABC/rE2G/QTL",
    )
    v4_5_bridge.add_argument(
        "--mpra-registry",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_3_mpra_variant_effect_denominator_rescue_20260629/"
            "v4_3_mpravardb_variant_effect_registry.parquet"
        ),
    )
    v4_5_bridge.add_argument(
        "--candidate-universe",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629/"
            "v4_candidate_universe.parquet"
        ),
    )
    v4_5_bridge.add_argument(
        "--abc-overlap-registry",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v4_1_identifiability_data_rescue_20260629/"
            "v4_1_abc_overlap_pair_registry.parquet"
        ),
    )
    v4_5_bridge.add_argument(
        "--qtl-checksum-manifest",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v4_2c_qtl_credible_set_freeze_20260629/"
            "v4_2c_checksum_manifest.tsv"
        ),
    )
    v4_5_bridge.add_argument(
        "--v44-candidate-overlap",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v4_4_mpra_overlap_audit_20260629/"
            "v4_4_mpra_candidate_query_overlap.tsv"
        ),
    )
    v4_5_bridge.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_5_mpra_to_gene_bridge_audit_20260629",
    )
    v4_5_bridge.add_argument("--max-qtl-files", type=int)
    v4_5_bridge.set_defaults(func=_cmd_v4_5_mpra_gene_bridge_audit)

    v4_6_discovery = subparsers.add_parser(
        "v4-6-task-matched-denominator-discovery",
        help=(
            "discover task-matched perturbation->gene-expression denominator resources "
            "without downloading large raw data or training"
        ),
    )
    v4_6_discovery.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_6_task_matched_denominator_discovery_20260629"
        ),
    )
    v4_6_discovery.add_argument(
        "--skip-network-probe",
        action="store_true",
        help="write the pre-registered manifest without live URL probes",
    )
    v4_6_discovery.add_argument("--timeout-seconds", type=int, default=25)
    v4_6_discovery.add_argument("--max-auto-download-bytes", type=int, default=250_000_000)
    v4_6_discovery.add_argument("--min-ready-positives", type=int, default=100)
    v4_6_discovery.add_argument("--min-ready-nonhits", type=int, default=200)
    v4_6_discovery.set_defaults(func=_cmd_v4_6_task_matched_denominator_discovery)

    v4_7_freeze = subparsers.add_parser(
        "v4-7-denominator-freeze-tapseq-rescue",
        help=(
            "freeze Gasperini/Engreitz denominator candidates and rescue exact TAP-seq "
            "supplement/status files without training"
        ),
    )
    v4_7_freeze.add_argument(
        "--v46-recommendations",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_6_task_matched_denominator_discovery_20260629/"
            "v4_6_minimal_download_recommendations.tsv"
        ),
    )
    v4_7_freeze.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_7_denominator_freeze_tapseq_rescue_20260630"
        ),
    )
    v4_7_freeze.add_argument(
        "--raw-dir",
        default="/mnt/d/3D_RPFM/storage/raw/perturbation_denominator/v4_7_20260630",
    )
    v4_7_freeze.add_argument("--max-auto-download-bytes", type=int, default=250_000_000)
    v4_7_freeze.add_argument("--timeout-seconds", type=int, default=120)
    v4_7_freeze.add_argument("--redownload-mismatched", action="store_true")
    v4_7_freeze.set_defaults(func=_cmd_v4_7_denominator_freeze_tapseq_rescue)

    v4_8_tapseq = subparsers.add_parser(
        "v4-8-tapseq-denominator-reconstruction",
        help=(
            "reconstruct TAP-seq assayed enhancer-gene denominator and audit "
            "multi-gene/direct-supported identifiability"
        ),
    )
    v4_8_tapseq.add_argument(
        "--v47-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_7_denominator_freeze_tapseq_rescue_20260630"
        ),
    )
    v4_8_tapseq.add_argument(
        "--v47-raw-dir",
        default="/mnt/d/3D_RPFM/storage/raw/perturbation_denominator/v4_7_20260630",
    )
    v4_8_tapseq.add_argument(
        "--candidate-universe",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629/"
            "v4_candidate_universe.parquet"
        ),
    )
    v4_8_tapseq.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_8_tapseq_denominator_reconstruction_20260630"
        ),
    )
    v4_8_tapseq.add_argument("--min-positive-pairs", type=int, default=20)
    v4_8_tapseq.add_argument("--min-assayed-nonhit-pairs", type=int, default=200)
    v4_8_tapseq.add_argument("--min-direct-supported-positive-pairs", type=int, default=50)
    v4_8_tapseq.add_argument("--min-direct-supported-nonhit-pairs", type=int, default=200)
    v4_8_tapseq.add_argument("--min-direct-supported-query-fraction", type=float, default=0.05)
    v4_8_tapseq.add_argument("--min-multi-gene-direct-supported-queries", type=int, default=20)
    v4_8_tapseq.set_defaults(func=_cmd_v4_8_tapseq_denominator_reconstruction)

    v4_9_tapseq = subparsers.add_parser(
        "v4-9-tapseq-overlap-attribution",
        help="attribute why TAP-seq denominator overlap lacks direct/ABC/rE2G support",
    )
    v4_9_tapseq.add_argument(
        "--v48-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_8_tapseq_denominator_reconstruction_20260630"
        ),
    )
    v4_9_tapseq.add_argument(
        "--candidate-universe",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629/"
            "v4_candidate_universe.parquet"
        ),
    )
    v4_9_tapseq.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_9_tapseq_overlap_support_attribution_20260630"
        ),
    )
    v4_9_tapseq.set_defaults(func=_cmd_v4_9_tapseq_overlap_attribution)

    v4_10_tapseq = subparsers.add_parser(
        "v4-10-tapseq-specific-graph",
        help="build TAP-seq-specific candidate graph with K562/hematopoietic ABC/contact evidence",
    )
    v4_10_tapseq.add_argument(
        "--v48-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_8_tapseq_denominator_reconstruction_20260630"
        ),
    )
    v4_10_tapseq.add_argument(
        "--nasser-root",
        default="/mnt/d/3D_RPFM/storage/raw/regulatory/nasser_2021/ABC-Output",
    )
    v4_10_tapseq.add_argument(
        "--encode-contact-dir",
        default="/mnt/d/3D_RPFM/storage/raw/regulatory/encode_k562_contact_v3_2b",
    )
    v4_10_tapseq.add_argument(
        "--engreitz-k562-label-file",
        default=(
            "/mnt/d/3D_RPFM/storage/raw/perturbation_denominator/v4_7_20260630/"
            "engreitz_crispr_comparison/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz"
        ),
    )
    v4_10_tapseq.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_10_tapseq_specific_candidate_graph_20260630"
        ),
    )
    v4_10_tapseq.add_argument(
        "--nasser-contexts",
        default=",".join(V410TapseqSpecificGraphConfig().nasser_contexts),
    )
    v4_10_tapseq.add_argument("--promoter-window-bp", type=int, default=2000)
    v4_10_tapseq.add_argument("--min-positive-pairs", type=int, default=20)
    v4_10_tapseq.add_argument("--min-assayed-nonhit-pairs", type=int, default=200)
    v4_10_tapseq.add_argument("--min-direct-supported-positive-pairs", type=int, default=50)
    v4_10_tapseq.add_argument("--min-direct-supported-nonhit-pairs", type=int, default=200)
    v4_10_tapseq.add_argument("--min-direct-supported-query-fraction", type=float, default=0.05)
    v4_10_tapseq.add_argument("--min-distal-direct-supported-positives", type=int, default=20)
    v4_10_tapseq.add_argument("--min-multigene-direct-supported-queries", type=int, default=20)
    v4_10_tapseq.add_argument("--random-seed", type=int, default=20260630)
    v4_10_tapseq.set_defaults(func=_cmd_v4_10_tapseq_specific_graph)

    v4_11_rescue = subparsers.add_parser(
        "v4-11-re2g-contact-file-rescue-dryrun",
        help="select exact ENCODE rE2G/contact files for a no-download TAP-seq coverage rescue",
    )
    v4_11_rescue.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_11_re2g_contact_file_rescue_dryrun_20260630"
        ),
    )
    v4_11_rescue.add_argument(
        "--v48-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_8_tapseq_denominator_reconstruction_20260630"
        ),
    )
    v4_11_rescue.add_argument(
        "--v410-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_10_tapseq_specific_candidate_graph_20260630"
        ),
    )
    v4_11_rescue.add_argument(
        "--local-re2g-dir",
        default="/mnt/d/3D_RPFM/storage/raw/regulatory/encode_re2g_k562_v4_11",
    )
    v4_11_rescue.add_argument(
        "--local-contact-dir",
        default="/mnt/d/3D_RPFM/storage/raw/regulatory/encode_k562_contact_v3_2b",
    )
    v4_11_rescue.add_argument("--encode-re2g-annotation", default="ENCSR171UQE")
    v4_11_rescue.add_argument("--encode-contact-experiment", default="ENCSR479XDG")
    v4_11_rescue.add_argument("--timeout-seconds", type=int, default=35)
    v4_11_rescue.add_argument("--random-seed", type=int, default=20260630)
    v4_11_rescue.set_defaults(func=_cmd_v4_11_re2g_contact_file_rescue)

    v4_12_rescue = subparsers.add_parser(
        "v4-12-re2g-two-stage-rescue",
        help="download primary rE2G links, conditionally download full BED, and audit TAP-seq coverage",
    )
    v4_12_rescue.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_12_re2g_two_stage_tapseq_rescue_20260630"
        ),
    )
    v4_12_rescue.add_argument(
        "--v48-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_8_tapseq_denominator_reconstruction_20260630"
        ),
    )
    v4_12_rescue.add_argument(
        "--v410-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_10_tapseq_specific_candidate_graph_20260630"
        ),
    )
    v4_12_rescue.add_argument(
        "--v411-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_11_re2g_contact_file_rescue_dryrun_20260630"
        ),
    )
    v4_12_rescue.add_argument(
        "--download-dir",
        default="/mnt/d/3D_RPFM/storage/raw/regulatory/encode_re2g_k562_v4_12",
    )
    v4_12_rescue.add_argument("--chunk-size", type=int, default=250000)
    v4_12_rescue.add_argument("--random-seed", type=int, default=20260630)
    v4_12_rescue.set_defaults(func=_cmd_v4_12_re2g_two_stage_rescue)

    v4_13_denominator = subparsers.add_parser(
        "v4-13-distal-denominator-reconstruction",
        help=(
            "reconstruct a distal perturbation denominator from local files first, "
            "then emit a conditional download plan only if gates fail"
        ),
    )
    v4_13_denominator.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_13_distal_perturbation_denominator_20260630"
        ),
    )
    v4_13_denominator.add_argument(
        "--v47-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_7_denominator_freeze_tapseq_rescue_20260630"
        ),
    )
    v4_13_denominator.add_argument(
        "--v47-raw-dir",
        default="/mnt/d/3D_RPFM/storage/raw/perturbation_denominator/v4_7_20260630",
    )
    v4_13_denominator.add_argument(
        "--fulco-xlsx",
        default=(
            "/mnt/d/3D_RPFM/storage/raw/training/fulco2019/supplement/"
            "NIHMS1541544-supplement-2.xlsx"
        ),
    )
    v4_13_denominator.add_argument("--random-seed", type=int, default=20260630)
    v4_13_denominator.add_argument("--min-distal-positive-pairs", type=int, default=50)
    v4_13_denominator.add_argument("--min-distal-assayed-nonhit-pairs", type=int, default=200)
    v4_13_denominator.add_argument("--min-distal-query-count", type=int, default=50)
    v4_13_denominator.add_argument("--primary-distal-threshold-bp", type=int, default=50_000)
    v4_13_denominator.set_defaults(func=_cmd_v4_13_distal_denominator_reconstruction)

    v4_14_overlap = subparsers.add_parser(
        "v4-14-direct-evidence-overlap",
        help=(
            "attach real rE2G/contact/ABC evidence overlap to the V4.13 distal "
            "perturbation denominator without training"
        ),
    )
    v4_14_overlap.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_14_denominator_direct_evidence_overlap_20260630"
        ),
    )
    v4_14_overlap.add_argument(
        "--v413-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_13_distal_perturbation_denominator_20260630"
        ),
    )
    v4_14_overlap.add_argument(
        "--nasser-root",
        default="/mnt/d/3D_RPFM/storage/raw/regulatory/nasser_2021/ABC-Output",
    )
    v4_14_overlap.add_argument(
        "--encode-contact-dir",
        default="/mnt/d/3D_RPFM/storage/raw/regulatory/encode_k562_contact_v3_2b",
    )
    v4_14_overlap.add_argument(
        "--re2g-dir",
        default="/mnt/d/3D_RPFM/storage/raw/regulatory/encode_re2g_k562_v4_12",
    )
    v4_14_overlap.add_argument(
        "--nasser-contexts",
        default=",".join(V414DirectEvidenceOverlapConfig().nasser_contexts),
    )
    v4_14_overlap.add_argument("--promoter-window-bp", type=int, default=2000)
    v4_14_overlap.add_argument("--random-seed", type=int, default=20260630)
    v4_14_overlap.add_argument("--chunk-size", type=int, default=250000)
    v4_14_overlap.add_argument("--primary-distal-threshold-bp", type=int, default=50_000)
    v4_14_overlap.add_argument("--min-direct-supported-positive-pairs", type=int, default=50)
    v4_14_overlap.add_argument("--min-direct-supported-nonhit-pairs", type=int, default=200)
    v4_14_overlap.add_argument("--min-direct-supported-query-fraction", type=float, default=0.05)
    v4_14_overlap.add_argument("--min-distal-direct-supported-positives", type=int, default=20)
    v4_14_overlap.add_argument("--min-multigene-direct-supported-queries", type=int, default=20)
    v4_14_overlap.add_argument(
        "--full-score-re2g-policy",
        choices=["if_primary_fails", "always", "skip"],
        default="if_primary_fails",
        help="full-score rE2G is sensitivity-only; by default it is skipped after primary gate pass",
    )
    v4_14_overlap.set_defaults(func=_cmd_v4_14_direct_evidence_overlap)

    v4_15_eval = subparsers.add_parser(
        "v4-15-evaluation-scaffold",
        help="run non-claiming V4.15 baseline-vs-gated-direct-residual evaluation scaffold",
    )
    v4_15_eval.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_15_nonclaiming_evaluation_scaffold_20260630"
        ),
    )
    v4_15_eval.add_argument(
        "--v414-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_14_denominator_direct_evidence_overlap_20260630"
        ),
    )
    v4_15_eval.add_argument("--random-seed", type=int, default=20260630)
    v4_15_eval.add_argument("--bootstrap-replicates", type=int, default=200)
    v4_15_eval.add_argument("--residual-l2-penalty", type=float, default=1.0)
    v4_15_eval.add_argument("--baseline-c", type=float, default=1.0)
    v4_15_eval.add_argument("--primary-distal-threshold-bp", type=int, default=50_000)
    v4_15_eval.add_argument("--min-train-positive-pairs", type=int, default=50)
    v4_15_eval.add_argument("--min-train-nonhit-pairs", type=int, default=200)
    v4_15_eval.add_argument("--min-eval-positive-pairs", type=int, default=20)
    v4_15_eval.add_argument("--min-eval-nonhit-pairs", type=int, default=200)
    v4_15_eval.set_defaults(func=_cmd_v4_15_evaluation_scaffold)

    v4_16_eval = subparsers.add_parser(
        "v4-16-formal-evaluation",
        help=(
            "evaluate frozen V4.15 residual scores with query bootstrap and "
            "distance-bin permutation nulls; no retraining"
        ),
    )
    v4_16_eval.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_16_formal_residual_evaluation_20260630"
        ),
    )
    v4_16_eval.add_argument(
        "--v415-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_15_nonclaiming_evaluation_scaffold_20260630"
        ),
    )
    v4_16_eval.add_argument("--random-seed", type=int, default=20260630)
    v4_16_eval.add_argument("--bootstrap-replicates", type=int, default=500)
    v4_16_eval.add_argument("--null-replicates", type=int, default=300)
    v4_16_eval.add_argument("--min-eval-positive-pairs", type=int, default=20)
    v4_16_eval.add_argument("--min-eval-nonhit-pairs", type=int, default=200)
    v4_16_eval.add_argument("--max-global-auprc-worsening", type=float, default=0.005)
    v4_16_eval.add_argument("--max-global-logloss-worsening", type=float, default=0.02)
    v4_16_eval.add_argument("--null-alpha", type=float, default=0.05)
    v4_16_eval.set_defaults(func=_cmd_v4_16_formal_evaluation)

    v4_17_eval = subparsers.add_parser(
        "v4-17-calibration-controls",
        help=(
            "calibrate frozen V4.15 residual scores and test source-count, "
            "distance-bin, and artifact controls; no retraining of ranking model"
        ),
    )
    v4_17_eval.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_17_calibration_source_controls_20260630"
        ),
    )
    v4_17_eval.add_argument(
        "--v415-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_15_nonclaiming_evaluation_scaffold_20260630"
        ),
    )
    v4_17_eval.add_argument("--random-seed", type=int, default=20260630)
    v4_17_eval.add_argument("--bootstrap-replicates", type=int, default=500)
    v4_17_eval.add_argument("--null-replicates", type=int, default=300)
    v4_17_eval.add_argument("--residual-l2-penalty", type=float, default=1.0)
    v4_17_eval.add_argument("--min-eval-positive-pairs", type=int, default=20)
    v4_17_eval.add_argument("--min-eval-nonhit-pairs", type=int, default=200)
    v4_17_eval.add_argument("--max-calibrated-logloss-worsening-ci", type=float, default=0.005)
    v4_17_eval.add_argument("--max-calibrated-brier-worsening-ci", type=float, default=0.002)
    v4_17_eval.add_argument("--min-no-source-count-retention-fraction", type=float, default=0.70)
    v4_17_eval.set_defaults(func=_cmd_v4_17_calibration_controls)

    v4_18_eval = subparsers.add_parser(
        "v4-18-query-artifact-validation",
        help=(
            "evaluate frozen V4.17 scores with query-level metrics, query-fixed "
            "artifact controls, and external/contact/GWAS readiness registries"
        ),
    )
    v4_18_eval.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_18_query_artifact_validation_20260701"
        ),
    )
    v4_18_eval.add_argument(
        "--v417-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_17_calibration_source_controls_20260630"
        ),
    )
    v4_18_eval.add_argument("--storage-root", default="/mnt/d/3D_RPFM/storage")
    v4_18_eval.add_argument("--random-seed", type=int, default=20260701)
    v4_18_eval.add_argument("--bootstrap-replicates", type=int, default=500)
    v4_18_eval.add_argument("--null-replicates", type=int, default=300)
    v4_18_eval.add_argument("--min-eval-queries", type=int, default=50)
    v4_18_eval.add_argument("--min-eval-positive-queries", type=int, default=20)
    v4_18_eval.add_argument("--min-eval-positive-pairs", type=int, default=20)
    v4_18_eval.add_argument("--min-eval-nonhit-pairs", type=int, default=200)
    v4_18_eval.add_argument("--query-metric-tolerance", type=float, default=0.0)
    v4_18_eval.set_defaults(func=_cmd_v4_18_query_artifact_validation)

    v4_19_eval = subparsers.add_parser(
        "v4-19-query-objective-rescue",
        help=(
            "train a development-only query-softmax residual model with artifact "
            "residualization and evaluate query-level rescue"
        ),
    )
    v4_19_eval.add_argument(
        "--output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_19_query_objective_rescue_20260701"
        ),
    )
    v4_19_eval.add_argument(
        "--v417-output-dir",
        default=(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_17_calibration_source_controls_20260630"
        ),
    )
    v4_19_eval.add_argument("--random-seed", type=int, default=20260701)
    v4_19_eval.add_argument("--bootstrap-replicates", type=int, default=500)
    v4_19_eval.add_argument("--null-replicates", type=int, default=300)
    v4_19_eval.add_argument("--l2-penalty", type=float, default=1.0)
    v4_19_eval.add_argument("--max-iter", type=int, default=1000)
    v4_19_eval.add_argument("--min-eval-queries", type=int, default=50)
    v4_19_eval.add_argument("--min-eval-positive-queries", type=int, default=20)
    v4_19_eval.add_argument("--min-eval-positive-pairs", type=int, default=20)
    v4_19_eval.add_argument("--min-eval-nonhit-pairs", type=int, default=200)
    v4_19_eval.add_argument("--min-improvement-ci-low", type=float, default=0.0)
    v4_19_eval.set_defaults(func=_cmd_v4_19_query_objective_rescue)

    v4_20_eval = subparsers.add_parser(
        "v4-20-decomposition-gate",
        help=(
            "decompose V4.17/V4.19 pair-vs-query failures, audit concentrated evidence, "
            "conformal set assignment, and fair-denominator feasibility"
        ),
    )
    v4_20_eval.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_20_decomposition_gate_20260701",
    )
    v4_20_eval.add_argument(
        "--v417-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630",
    )
    v4_20_eval.add_argument(
        "--v419-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260701",
    )
    v4_20_eval.add_argument("--target-coverages", default="0.80,0.90,0.95")
    v4_20_eval.add_argument("--min-concentrated-queries", type=int, default=50)
    v4_20_eval.add_argument("--min-concentrated-positive-queries", type=int, default=20)
    v4_20_eval.add_argument("--useful-set-fraction", type=float, default=0.50)
    v4_20_eval.add_argument("--useful-set-max-size", type=int, default=5)
    v4_20_eval.add_argument("--weak-baseline-gap-quantile", type=float, default=0.50)
    v4_20_eval.set_defaults(func=_cmd_v4_20_decomposition_gate)

    v4_21_eval = subparsers.add_parser(
        "v4-21-matched-coverage-selective-gate",
        help=(
            "test whether residual gene sets are smaller at matched empirical coverage "
            "and whether abstention-retained assignments are more reliable"
        ),
    )
    v4_21_eval.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_21_matched_coverage_selective_gate_20260701",
    )
    v4_21_eval.add_argument(
        "--v417-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630",
    )
    v4_21_eval.add_argument(
        "--v419-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260701",
    )
    v4_21_eval.add_argument(
        "--v420-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_20_decomposition_gate_20260701",
    )
    v4_21_eval.add_argument("--coverage-grid-min", type=float, default=0.50)
    v4_21_eval.add_argument("--coverage-grid-max", type=float, default=0.99)
    v4_21_eval.add_argument("--coverage-grid-step", type=float, default=0.01)
    v4_21_eval.add_argument("--matched-coverage-tolerance", type=float, default=0.015)
    v4_21_eval.add_argument("--min-query-count", type=int, default=30)
    v4_21_eval.add_argument("--min-set-size-reduction", type=float, default=0.05)
    v4_21_eval.add_argument("--min-top1-delta", type=float, default=0.01)
    v4_21_eval.add_argument("--retention-fractions", default="0.10,0.20,0.30,0.50,0.80,1.00")
    v4_21_eval.add_argument("--useful-set-fraction", type=float, default=0.50)
    v4_21_eval.add_argument("--useful-set-max-size", type=int, default=5)
    v4_21_eval.set_defaults(func=_cmd_v4_21_matched_coverage_selective_gate)

    v4_22_eval = subparsers.add_parser(
        "v4-22-formal-set-efficiency",
        help=(
            "run query-level conformal set-efficiency and abstention-reliability "
            "evaluation with query bootstrap CIs and residual permutation controls"
        ),
    )
    v4_22_eval.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_22_formal_set_efficiency_20260701",
    )
    v4_22_eval.add_argument(
        "--v417-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630",
    )
    v4_22_eval.add_argument(
        "--v419-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260701",
    )
    v4_22_eval.add_argument(
        "--v421-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_21_matched_coverage_selective_gate_20260701",
    )
    v4_22_eval.add_argument("--random-seed", type=int, default=20260701)
    v4_22_eval.add_argument("--bootstrap-replicates", type=int, default=200)
    v4_22_eval.add_argument("--coverage-grid-min", type=float, default=0.50)
    v4_22_eval.add_argument("--coverage-grid-max", type=float, default=0.99)
    v4_22_eval.add_argument("--coverage-grid-step", type=float, default=0.01)
    v4_22_eval.add_argument("--matched-coverage-tolerance", type=float, default=0.015)
    v4_22_eval.add_argument("--min-query-count", type=int, default=30)
    v4_22_eval.add_argument("--min-set-size-reduction", type=float, default=0.05)
    v4_22_eval.add_argument("--min-top1-delta", type=float, default=0.01)
    v4_22_eval.add_argument("--ci-alpha", type=float, default=0.05)
    v4_22_eval.add_argument("--retention-fractions", default="0.10,0.20,0.30,0.50,0.80")
    v4_22_eval.add_argument("--useful-set-fraction", type=float, default=0.50)
    v4_22_eval.add_argument("--useful-set-max-size", type=int, default=5)
    v4_22_eval.set_defaults(func=_cmd_v4_22_formal_set_efficiency)

    v4_23_eval = subparsers.add_parser(
        "v4-23-conformal-risk-control",
        help=(
            "run Mondrian split-conformal coverage and Learn-then-Test selective risk "
            "control with a matched-guarantee-level efficiency comparison against the "
            "frozen distance/ABC baseline (see "
            "docs/v4_23_conformal_risk_control_preregistration_20260711.md)"
        ),
    )
    v4_23_eval.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_23_conformal_risk_control_20260711",
    )
    v4_23_eval.add_argument(
        "--v417-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_17_calibration_source_controls_20260630",
    )
    v4_23_eval.add_argument(
        "--v419-output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v4_19_query_objective_rescue_20260701",
    )
    v4_23_eval.add_argument("--random-seed", type=int, default=20260711)
    v4_23_eval.add_argument("--bootstrap-replicates", type=int, default=500)
    v4_23_eval.add_argument("--target-coverage", type=float, default=0.90)
    v4_23_eval.add_argument("--matched-coverage-tolerance", type=float, default=0.08)
    v4_23_eval.add_argument("--target-selective-risk", type=float, default=0.20)
    v4_23_eval.add_argument("--risk-control-delta", type=float, default=0.10)
    v4_23_eval.add_argument("--lambda-grid-size", type=int, default=21)
    v4_23_eval.add_argument("--family-wise-alpha", type=float, default=0.05)
    v4_23_eval.add_argument("--guarantee-check-alpha", type=float, default=0.01)
    v4_23_eval.add_argument("--min-calibration-query-count", type=int, default=20)
    v4_23_eval.add_argument("--min-evaluation-query-count", type=int, default=20)
    v4_23_eval.add_argument("--track-b-source-id", default="")
    v4_23_eval.add_argument("--track-b-sources-exhausted", action="store_true")
    v4_23_eval.set_defaults(func=_cmd_v4_23_conformal_risk_control)

    harmonize = subparsers.add_parser(
        "harmonize", help="liftover and reference-normalize Stage-1 summary statistics"
    )
    harmonize.add_argument("--input", required=True)
    harmonize.add_argument("--output", required=True)
    harmonize.add_argument("--report", required=True)
    harmonize.add_argument("--grch37-fasta", required=True)
    harmonize.add_argument("--grch38-fasta", required=True)
    harmonize.add_argument("--chain", required=True)
    harmonize.add_argument("--liftover-binary", default="liftOver")
    harmonize.add_argument("--bcftools-binary", default="bcftools")
    harmonize.set_defaults(func=_cmd_harmonize)

    define_loci = subparsers.add_parser(
        "define-loci", help="define distance-based extraction loci before LD refinement"
    )
    define_loci.add_argument("--input", required=True)
    define_loci.add_argument("--output", required=True)
    define_loci.add_argument("--report", required=True)
    define_loci.add_argument("--p-value-threshold", type=float, default=5e-8)
    define_loci.add_argument("--flank-bp", type=int, default=1_500_000)
    define_loci.set_defaults(func=_cmd_define_loci)

    export_locus = subparsers.add_parser(
        "export-locus-variants", help="write ordered normalized IDs for PLINK extraction"
    )
    export_locus.add_argument("--input", required=True)
    export_locus.add_argument("--output", required=True)
    export_locus.add_argument("--chrom", required=True)
    export_locus.add_argument("--start", required=True, type=int)
    export_locus.add_argument("--end", required=True, type=int)
    export_locus.set_defaults(func=_cmd_export_locus_variants)

    archive_code = subparsers.add_parser(
        "archive-code", help="archive source, configuration, tests, and file-level hashes"
    )
    archive_code.add_argument("--project-root", required=True)
    archive_code.add_argument("--output-prefix", required=True)
    archive_code.add_argument("--run-label", required=True)
    archive_code.set_defaults(func=_cmd_archive_code)

    qc_alpha = subparsers.add_parser("qc-alpha", help="QC and renormalize SuSiE alpha")
    qc_alpha.add_argument("--input", required=True)
    qc_alpha.add_argument("--output", required=True)
    qc_alpha.add_argument("--min-retained-mass", type=float, default=0.95)
    qc_alpha.set_defaults(func=_cmd_qc_alpha)

    infer = subparsers.add_parser("infer", help="infer signal-conditioned gene probabilities")
    infer.add_argument("--input", required=True)
    infer.add_argument("--output", required=True)
    infer.add_argument("--min-retained-mass", type=float, default=0.95)
    infer.add_argument("--temperature", type=float, default=1.0)
    infer.add_argument("--assignment-threshold", type=float, default=0.8)
    infer.add_argument("--credible-set-coverage", type=float, default=0.95)
    infer.add_argument("--path-features")
    infer.add_argument("--model")
    infer.set_defaults(func=_cmd_infer)

    qc_ld = subparsers.add_parser("qc-ld", help="audit an LD correlation matrix")
    qc_ld.add_argument("--input", required=True)
    qc_ld.add_argument("--output", required=True)
    qc_ld.add_argument("--max-symmetry-error", type=float, default=1e-8)
    qc_ld.add_argument("--max-diagonal-error", type=float, default=1e-6)
    qc_ld.add_argument("--min-variant-overlap", type=float, default=0.95)
    qc_ld.add_argument("--max-af-difference", type=float, default=0.10)
    qc_ld.add_argument("--psd-tolerance", type=float, default=1e-8)
    qc_ld.add_argument("--severe-psd-tolerance", type=float, default=1e-4)
    qc_ld.add_argument("--z-ld-null-z-max", type=float, default=6.0)
    qc_ld.add_argument("--z-ld-outlier-p-threshold", type=float, default=1e-6)
    qc_ld.add_argument("--max-z-ld-outlier-fraction", type=float, default=0.01)
    qc_ld.set_defaults(func=_cmd_qc_ld)

    qc_ld_bundle = subparsers.add_parser(
        "qc-ld-bundle", help="align GWAS alleles and audit a PLINK locus LD bundle"
    )
    qc_ld_bundle.add_argument("--gwas", required=True)
    qc_ld_bundle.add_argument("--matrix", required=True)
    qc_ld_bundle.add_argument("--variants", required=True)
    qc_ld_bundle.add_argument("--afreq", required=True)
    qc_ld_bundle.add_argument("--output-prefix", required=True)
    qc_ld_bundle.add_argument("--chrom", required=True)
    qc_ld_bundle.add_argument("--start", required=True, type=int)
    qc_ld_bundle.add_argument("--end", required=True, type=int)
    qc_ld_bundle.add_argument("--min-variant-overlap", type=float, default=0.95)
    qc_ld_bundle.add_argument("--max-af-difference", type=float, default=0.10)
    qc_ld_bundle.add_argument("--palindromic-resolution-margin", type=float, default=0.10)
    qc_ld_bundle.set_defaults(func=_cmd_qc_ld_bundle)

    qc_sumstats = subparsers.add_parser(
        "qc-sumstats", help="stream raw GWAS summary statistics into QC-annotated Parquet"
    )
    qc_sumstats.add_argument("--input", required=True)
    qc_sumstats.add_argument("--accession", required=True)
    qc_sumstats.add_argument("--output", required=True)
    qc_sumstats.add_argument("--report", required=True)
    qc_sumstats.add_argument("--maf-threshold", type=float, default=0.01)
    qc_sumstats.add_argument("--info-threshold", type=float, default=0.80)
    qc_sumstats.add_argument("--max-pz-delta-log10", type=float, default=1.0)
    qc_sumstats.add_argument("--pz-warning-delta-log10", type=float, default=0.20)
    qc_sumstats.add_argument("--chunk-size", type=int, default=500_000)
    qc_sumstats.set_defaults(func=_cmd_qc_sumstats)

    audit = subparsers.add_parser("audit-baselines", help="audit baseline feasibility")
    audit.add_argument("--input", required=True)
    audit.add_argument("--output", required=True)
    audit.set_defaults(func=_cmd_audit_baselines)

    finemap = subparsers.add_parser("finemap", help="run official susieR through Rscript")
    finemap.add_argument("--z", required=True)
    finemap.add_argument("--ld-rds", required=True)
    finemap.add_argument("--sample-size", required=True, type=float)
    finemap.add_argument("--max-effects", type=int, default=10)
    finemap.add_argument("--output", required=True)
    finemap.add_argument("--rscript", default="Rscript")
    finemap.add_argument("--script", default="r/susie_rss.R")
    finemap.set_defaults(func=_cmd_finemap)

    benchmark = subparsers.add_parser("benchmark")
    modes = benchmark.add_mutually_exclusive_group(required=True)
    modes.add_argument("--toy", action="store_true")
    modes.add_argument("--blood-pilot", action="store_true")
    benchmark.add_argument("--output", required=True)
    benchmark.add_argument("--min-retained-mass", type=float, default=0.95)
    benchmark.add_argument("--assignment-threshold", type=float, default=0.8)
    benchmark.add_argument("--signal-alpha")
    benchmark.add_argument("--signal-qc")
    benchmark.add_argument("--path-build-root")
    benchmark.add_argument("--onekg-root")
    benchmark.add_argument("--model")
    benchmark.add_argument("--domain-query-features")
    benchmark.add_argument("--random-seed", type=int, default=20260620)
    benchmark.add_argument("--depth-permutations", type=int, default=500)
    benchmark.set_defaults(func=_cmd_benchmark)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (RPFMError, ValueError, KeyError, OSError) as exc:
        print(f"rpfm: error: {exc}", file=sys.stderr)
        return 2
