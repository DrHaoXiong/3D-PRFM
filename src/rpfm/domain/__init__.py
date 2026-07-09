"""Phase 4b domain audit and selective assignment."""

from .audit import DomainAuditResult, audit_domains, extract_inference_query_features, write_domain_audit
from .diagnostics import (
    path_complexity_summary,
    run_no_training_diagnostics,
    write_no_training_diagnostics,
)
from .external import require_external_validation_freeze
from .reconstruction import ReconstructionResult, reconstruct_fulco_queries, write_reconstruction
from .selective import (
    SelectiveTrainingResult,
    apply_domain_gate,
    coverage_gate,
    train_selective_assignment,
    write_selective_training,
)
from .sting import (
    attach_baselines as attach_sting_baselines,
    build_candidate_universe as build_sting_candidate_universe,
    build_resource_manifest as build_sting_resource_manifest,
    candidate_universe_metrics as sting_candidate_universe_metrics,
    download_manifest_small_files as download_sting_manifest_small_files,
    gate_benchmark_readiness as gate_sting_benchmark_readiness,
    harmonize_coordinates_and_genes as harmonize_sting_coordinates_and_genes,
    parse_label_tables as parse_sting_label_tables,
    run_scaffold as run_sting_scaffold,
    validate_label_registry as validate_sting_label_registry,
    write_baselines as write_sting_baselines,
    write_candidate_metrics as write_sting_candidate_metrics,
    write_candidate_universe as write_sting_candidate_universe,
    write_data_manifest as write_sting_data_manifest,
    write_gate_decision as write_sting_gate_decision,
    write_harmonized_outputs as write_sting_harmonized_outputs,
    write_label_registry as write_sting_label_registry,
    write_queries as write_sting_queries,
    write_report as write_sting_report,
)
from .tapseq import prepare_tapseq_external, write_tapseq_preparation
from .validation import evaluate_external_pairs, write_external_validation

__all__ = [
    "DomainAuditResult",
    "ReconstructionResult",
    "SelectiveTrainingResult",
    "apply_domain_gate",
    "attach_sting_baselines",
    "audit_domains",
    "build_sting_candidate_universe",
    "build_sting_resource_manifest",
    "coverage_gate",
    "download_sting_manifest_small_files",
    "extract_inference_query_features",
    "evaluate_external_pairs",
    "gate_sting_benchmark_readiness",
    "harmonize_sting_coordinates_and_genes",
    "path_complexity_summary",
    "parse_sting_label_tables",
    "prepare_tapseq_external",
    "reconstruct_fulco_queries",
    "require_external_validation_freeze",
    "run_no_training_diagnostics",
    "run_sting_scaffold",
    "sting_candidate_universe_metrics",
    "train_selective_assignment",
    "validate_sting_label_registry",
    "write_domain_audit",
    "write_external_validation",
    "write_no_training_diagnostics",
    "write_reconstruction",
    "write_selective_training",
    "write_sting_baselines",
    "write_sting_candidate_metrics",
    "write_sting_candidate_universe",
    "write_sting_data_manifest",
    "write_sting_gate_decision",
    "write_sting_harmonized_outputs",
    "write_sting_label_registry",
    "write_sting_queries",
    "write_sting_report",
    "write_tapseq_preparation",
]
