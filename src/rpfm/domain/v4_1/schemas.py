from __future__ import annotations

SCHEMA_VERSION = "4.1.0"

ALLOWED_LABEL_STATUSES = (
    "positive",
    "assayed_nonhit",
    "masked_unassayed",
    "ambiguous",
    "unusable",
)

SUPERVISED_LABEL_STATUSES = ("positive", "assayed_nonhit")

RESOURCE_CLASSES = (
    "STING_seq_or_equivalent",
    "beeSTING_seq_or_equivalent",
    "base_editing_variant_effect",
    "MPRA_variant_effect",
    "caQTL",
    "hQTL",
    "asQTL",
    "allele_specific_accessibility",
    "motif_disruption",
    "sequence_model_delta",
    "ABC",
    "rE2G",
    "CRISPRi_element_gene",
    "contact_map",
    "previous_v4_registry",
)

INGESTION_STATUSES = (
    "LOADED",
    "CONFIGURED_BUT_EMPTY",
    "PATH_MISSING",
    "SCHEMA_MISMATCH",
    "NOT_CONFIGURED",
    "NOT_IMPLEMENTED",
    "COORDINATE_BUILD_UNRESOLVED",
    "DENOMINATOR_INCOMPLETE",
    "LEAKAGE_RISK_ONLY",
)

Q_DECISIONS = (
    "PASS",
    "FAIL_NO_VARIANT_EFFECT",
    "FAIL_NO_ASSAYED_NONASSIGNABLE",
    "FAIL_INSUFFICIENT_POSITIVES",
    "FAIL_UNSUPPORTED_DENOMINATOR",
    "DIAGNOSTIC_ONLY",
)

R_DECISIONS = (
    "PASS",
    "FAIL_NO_PAIR_DENOMINATOR",
    "FAIL_NO_ABC_OVERLAP",
    "FAIL_NO_VARIANT_EFFECT_EVIDENCE",
    "FAIL_DIRECT_SUPPORTED_MULTIGENE",
    "FAIL_UNDERPOWERED",
    "DIAGNOSTIC_ONLY",
)

DATA_RESCUE_DECISIONS = (
    "DATA_RESCUE_PASS_READY_FOR_MODELING",
    "PARTIAL_RESCUE_Q_ONLY",
    "PARTIAL_RESCUE_R_ONLY",
    "ABC_OVERLAP_RESCUED_ONLY",
    "VARIANT_EFFECT_RESCUED_ONLY",
    "DIRECT_MULTIGENE_RESCUED_ONLY",
    "DIAGNOSTIC_ONLY_DATA_NOT_IDENTIFIABLE",
    "NO_GO_DATA_INSUFFICIENT",
)

VARIANT_EFFECT_EVIDENCE_TYPES = (
    "base_editing_variant_effect",
    "beeSTING_variant_gene_effect",
    "MPRA_variant_effect",
    "caQTL_support",
    "hQTL_support",
    "asQTL_support",
    "allele_specific_accessibility",
    "motif_disruption_score",
    "tf_expression_weighted_motif_disruption",
    "sequence_model_delta_accessibility",
    "sequence_model_delta_expression",
)

ARTIFACT_CONTROLS = (
    "distance_bin_matched_permutation",
    "ABC_score_matched_control",
    "gene_degree_preserving_permutation",
    "promoter_degree_preserving_permutation",
    "coverage_only_control",
    "assay_depth_only_control",
    "source_meta_only_control",
    "context_mismatch_control",
    "gate_permutation",
    "label_permutation_within_query",
    "chromosome_or_locus_grouped_bootstrap",
)
