from __future__ import annotations

import pandas as pd

from .schemas import ARTIFACT_CONTROLS

IMPLEMENTED_CONTROLS = {
    "distance_bin_matched_permutation": True,
    "chromosome_or_locus_grouped_bootstrap": False,
    "ABC_score_matched_control": False,
    "gene_degree_preserving_permutation": False,
    "promoter_degree_preserving_permutation": False,
    "coverage_only_control": False,
    "assay_depth_only_control": False,
    "source_meta_only_control": False,
    "context_mismatch_control": False,
    "gate_permutation": False,
    "label_permutation_within_query": False,
}


def build_artifact_control_readiness(
    pair_frame: pd.DataFrame,
    abc_pair_registry: pd.DataFrame,
    distance_matched_pairs: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for control in ARTIFACT_CONTROLS:
        implemented = IMPLEMENTED_CONTROLS.get(control, False)
        missing = []
        if control in {"distance_bin_matched_permutation", "ABC_score_matched_control"} and distance_matched_pairs.empty:
            missing.append("distance_matched_pairs")
        if control == "ABC_score_matched_control" and (
            abc_pair_registry.empty or not abc_pair_registry.abc_available.fillna(False).astype(bool).any()
        ):
            missing.append("abc_scores")
        if control in {"coverage_only_control", "assay_depth_only_control", "source_meta_only_control"}:
            required = {
                "coverage_only_control": "coverage_score",
                "assay_depth_only_control": "assay_depth",
                "source_meta_only_control": "contact_source_count",
            }[control]
            if required not in pair_frame.columns:
                missing.append(required)
        if control == "context_mismatch_control" and "cell_context" not in pair_frame.columns:
            missing.append("cell_context")
        if control == "gate_permutation" and "direct_evidence_available" not in pair_frame.columns:
            missing.append("direct_evidence_available")
        required_inputs_available = not missing
        eligible = implemented and required_inputs_available
        if eligible:
            status = "READY"
        elif not implemented:
            status = "NOT_IMPLEMENTED"
        elif missing:
            status = "INPUT_MISSING"
        else:
            status = "NOT_ELIGIBLE"
        rows.append(
            {
                "control_name": control,
                "required_inputs_available": required_inputs_available,
                "implemented": implemented,
                "eligible_to_run": eligible,
                "blocking_if_missing": control
                in {
                    "distance_bin_matched_permutation",
                    "ABC_score_matched_control",
                    "gene_degree_preserving_permutation",
                    "coverage_only_control",
                    "assay_depth_only_control",
                    "source_meta_only_control",
                },
                "status": status,
                "missing_inputs": ";".join(missing),
                "notes": "V4.1 readiness only; formal null execution belongs to a later modeling sprint",
            }
        )
    return pd.DataFrame(rows)
