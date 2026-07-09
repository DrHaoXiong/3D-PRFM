from __future__ import annotations

from enum import Enum


SCHEMA_VERSION = "4.0.0"

ALLOWED_LABEL_STATUSES = (
    "positive",
    "assayed_nonhit",
    "masked_unassayed",
    "ambiguous",
    "unusable",
)

SUPERVISED_LABEL_STATUSES = ("positive", "assayed_nonhit")

BENCHMARK_DECISIONS = (
    "PRIMARY_ALLOWED",
    "SECONDARY_ALLOWED",
    "DIAGNOSTIC_ONLY",
    "NOT_EVALUABLE",
    "LEAKAGE_RISK_EXCLUDED",
    "DENOMINATOR_FAILED",
    "COVERAGE_FAILED",
)

FEATURE_AUDIT_STATUSES = (
    "PASS_LEGACY_REGULATORY_ONLY",
    "PASS_LEGACY_ACTIVITY_ONLY",
    "PASS_CONTACT_GATE_ONLY",
    "PASS_NEW_RESIDUAL_PRIMARY",
    "PASS_NEW_RESIDUAL_SECONDARY",
    "PASS_QC_ONLY",
    "ARTIFACT_ONLY",
    "FAIL_LOW_COVERAGE",
    "FAIL_COLLINEARITY",
    "FAIL_NO_RESIDUAL_SIGNAL",
    "FAIL_NULL_CONTROL",
    "NOT_EVALUABLE",
)

FEATURE_ROLES = (
    "baseline_feature",
    "legacy_regulatory_annotation",
    "legacy_activity_feature",
    "contact_support_or_gate",
    "new_variant_effect_evidence",
    "perturbation_derived_residual",
    "context_specific_molecular_evidence",
    "path_specificity_evidence",
    "artifact_only",
    "qc_only",
    "unknown",
)

FEATURE_ROLE_MAP = {
    "ccre_gene_link": "legacy_regulatory_annotation",
    "enhancer_gene_link": "legacy_regulatory_annotation",
    "enhancer_activity_log1p": "legacy_activity_feature",
    "contact_log1p": "contact_support_or_gate",
    "contact_source_count": "artifact_only",
    "coverage_score": "artifact_only",
    "assay_quality": "artifact_only",
    "assay_depth": "artifact_only",
    "promoter_degree": "artifact_only",
    "promoter_degree_percentile": "artifact_only",
    "direct_evidence_source_count": "artifact_only",
    "evidence_agreement": "artifact_only",
    "mapping_confidence": "artifact_only",
    "motif_disruption_score": "new_variant_effect_evidence",
    "tf_expression_weighted_motif_disruption": "new_variant_effect_evidence",
    "caQTL_support": "new_variant_effect_evidence",
    "hQTL_support": "new_variant_effect_evidence",
    "asQTL_support": "new_variant_effect_evidence",
    "allele_specific_accessibility": "new_variant_effect_evidence",
    "sequence_model_delta_accessibility": "new_variant_effect_evidence",
    "sequence_model_delta_expression": "new_variant_effect_evidence",
    "base_editing_variant_effect": "new_variant_effect_evidence",
    "sting_target_gene_support": "perturbation_derived_residual",
    "beesting_variant_gene_support": "perturbation_derived_residual",
    "crispri_element_gene_prior": "perturbation_derived_residual",
    "perturbation_effect_size": "perturbation_derived_residual",
    "perturbation_fdr": "perturbation_derived_residual",
    "perturbation_context_match": "perturbation_derived_residual",
    "context_matched_expression": "context_specific_molecular_evidence",
    "context_matched_accessibility": "context_specific_molecular_evidence",
    "context_matched_tf_activity": "context_specific_molecular_evidence",
    "cell_state_specificity": "context_specific_molecular_evidence",
    "stimulus_response_specificity": "context_specific_molecular_evidence",
    "disease_relevant_context_flag": "context_specific_molecular_evidence",
    "variant_to_element_confidence": "path_specificity_evidence",
    "element_to_gene_specificity": "path_specificity_evidence",
    "promoter_competition_score": "path_specificity_evidence",
    "degree_corrected_contact_specificity": "path_specificity_evidence",
    "query_relative_direct_support": "path_specificity_evidence",
}

NEW_RESIDUAL_PRIMARY_ROLES = (
    "new_variant_effect_evidence",
    "perturbation_derived_residual",
    "context_specific_molecular_evidence",
    "path_specificity_evidence",
)

LEGACY_FEATURE_ROLES = (
    "legacy_regulatory_annotation",
    "legacy_activity_feature",
)

CORE_V4_REGIMES = (
    "low_baseline_confidence",
    "LD_stable_signals",
    "ABC_overlap",
    "variant_effect_supported",
    "contact_and_variant_effect_supported",
    "context_matched",
)

FAILURE_MODES = (
    "ABC_OVERLAP_FAILED",
    "DIRECT_EVIDENCE_COVERAGE_FAILED",
    "VARIANT_EFFECT_EVIDENCE_MISSING",
    "DISTAL_STRATUM_UNDERPOWERED",
    "NO_ORTHOGONAL_RESIDUAL_FEATURE",
    "RESIDUAL_EFFECT_EXPLAINED_BY_DISTANCE",
    "RESIDUAL_EFFECT_EXPLAINED_BY_ABC",
    "RESIDUAL_EFFECT_EXPLAINED_BY_COVERAGE",
    "SOURCE_META_ARTIFACT",
    "HELDOUT_LEAKAGE_RISK",
    "SELECTIVE_ASSIGNMENT_NOT_IMPROVED",
)


class V4Decision(Enum):
    PERFORMANCE_GO = "PERFORMANCE_GO"
    SELECTIVE_ASSIGNMENT_GO = "SELECTIVE_ASSIGNMENT_GO"
    FRAMEWORK_ONLY = "FRAMEWORK_ONLY"
    DIAGNOSTIC_ONLY = "DIAGNOSTIC_ONLY"
    NO_GO = "NO_GO"
