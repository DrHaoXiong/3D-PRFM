from __future__ import annotations

from collections.abc import Iterable, Mapping

from rpfm.errors import SchemaError

SCHEMA_VERSION = "2.0.0"

TABLE_CONTRACTS: dict[str, tuple[str, ...]] = {
    "summary_statistics": (
        "variant_id", "chrom", "pos", "ref", "alt", "effect_allele",
        "z", "sample_size", "genome_build", "ancestry",
    ),
    "signal_alpha": (
        "schema_version", "run_id", "ld_reference_id", "analysis_role",
        "locus_id", "signal_id", "component_index", "variant_id_grch38",
        "chrom", "pos", "ref", "alt", "alpha_raw", "alpha_retained_norm",
        "variant_pip", "variant_qc_status", "variant_qc_reason_codes", "cs_id",
        "cs_member",
    ),
    "signal_qc": (
        "schema_version", "run_id", "ld_reference_id", "analysis_role",
        "locus_id", "signal_id", "component_index", "alpha_original_mass",
        "retained_alpha_mass", "cs_id", "cs_coverage", "cs_purity",
        "selected_lambda", "susie_converged", "ld_qc_status", "shrinkage_tier",
        "signal_qc_status", "exclusion_reason_codes",
    ),
    "lambda_stability": (
        "schema_version", "run_id", "ld_reference_id", "locus_id",
        "signal_id", "comparison_lambda", "matched_signal_id", "matched",
        "grid_complete", "comparison_converged", "pip_spearman_vs_selected",
        "pip_max_abs_delta_vs_selected", "top50_jaccard_vs_selected",
        "alpha_cosine_similarity", "credible_set_jaccard",
    ),
    "finemap_signal_contract": (
        "schema_version", "locus_id", "signal_id", "variant_id_grch38",
        "chrom", "pos", "ref", "alt", "alpha_raw", "alpha_retained_norm",
        "variant_pip", "cs_id", "cs_purity", "selected_lambda",
        "lambda_stability_metrics", "retained_alpha_mass", "ld_qc_status",
    ),
    "fine_mapping": (
        "locus_id", "signal_id", "variant_id", "alpha_original", "variant_pip",
        "qc_pass", "retained_alpha_mass", "alpha_qc_renorm", "credible_set_id",
        "credible_set_purity", "backend",
    ),
    "path_evidence_raw": (
        "schema_version", "source_record_id", "variant_id_grch38", "element_id",
        "element_type", "gene_id", "hgnc_symbol", "context_id", "evidence_source",
        "contact_raw", "enhancer_activity_raw", "promoter_activity_raw",
        "distance_genomic_signed_bp", "abc_score_baseline",
        "distance_strand_signed_bp", "distance_abs_bp",
        "promoter_degree_raw", "coverage_binary", "coverage_score", "assay_quality",
        "mapping_confidence", "source_build", "source_version", "source_checksum",
    ),
    "path_features": (
        "schema_version", "variant_id_grch38", "element_id", "element_type",
        "gene_id", "hgnc_symbol", "context_id", "evidence_sources",
        "contact_log1p", "enhancer_activity_log1p", "promoter_activity_log1p",
        "abc_score_baseline",
        "distance_genomic_signed_bp", "distance_strand_signed_bp", "distance_abs_bp",
        "distance_log1p_abs", "promoter_degree_raw", "promoter_degree_percentile",
        "coverage_binary", "coverage_score", "assay_quality", "mapping_confidence",
        "projection_weight",
    ),
    "path_coverage": (
        "schema_version", "variant_id_grch38", "candidate_gene_count",
        "path_count", "context_count", "covered_sources", "missing_sources",
        "reason_codes", "drop_count", "qc_status",
    ),
    "path_evidence": (
        "variant_id", "element_id", "gene_id", "cell_context", "contact",
        "enhancer_activity", "promoter_activity", "distance", "promoter_degree",
        "coverage", "assay_quality",
    ),
    "variant_gene_results": (
        "locus_id", "signal_id", "variant_id", "gene_id", "path_probability",
        "assignability_prob", "gene_probability_given_variant", "gene_entropy",
    ),
    "unassigned_results": (
        "locus_id", "signal_id", "variant_id", "unassigned_prob",
        "reason_missing_coverage", "reason_coding_splicing",
        "reason_promoter_proximal", "reason_low_support", "reason_no_candidate_gene",
    ),
}


def validate_records(table_name: str, records: Iterable[Mapping[str, object]]) -> None:
    if table_name not in TABLE_CONTRACTS:
        raise SchemaError(f"unknown table contract: {table_name}")
    required = set(TABLE_CONTRACTS[table_name])
    for index, record in enumerate(records):
        missing = sorted(required.difference(record))
        if missing:
            raise SchemaError(f"{table_name} row {index} missing columns: {', '.join(missing)}")
