from __future__ import annotations

import pandas as pd


NULL_CONTROLS = (
    "distance_bin_matched_permutation",
    "gene_degree_preserving_permutation",
    "promoter_degree_preserving_permutation",
    "source_meta_only_control",
    "coverage_only_control",
    "assay_depth_only_control",
    "gate_permutation",
    "label_permutation_within_query",
    "chromosome_block_permutation",
    "context_mismatch_control",
)

IMPLEMENTED_NULL_CONTROLS: dict[str, bool] = {
    # Listed here as a contract matrix. Formal null-control execution is still
    # intentionally blocked until identifiability gates pass and concrete input
    # tables exist for the selected control.
    "distance_bin_matched_permutation": False,
    "gene_degree_preserving_permutation": False,
    "promoter_degree_preserving_permutation": False,
    "source_meta_only_control": False,
    "coverage_only_control": False,
    "assay_depth_only_control": False,
    "gate_permutation": False,
    "label_permutation_within_query": False,
    "chromosome_block_permutation": False,
    "context_mismatch_control": False,
}


def build_null_control_metrics(gates: dict[str, object]) -> pd.DataFrame:
    eligible = bool(gates.get("all_identifiability_gates_passed", False))
    rows = []
    for control in NULL_CONTROLS:
        implemented = IMPLEMENTED_NULL_CONTROLS.get(control, False)
        if not implemented:
            run_status = "NOT_IMPLEMENTED"
            skip_reason = "formal_null_control_not_implemented_in_diagnostic_scaffold"
        elif not eligible:
            run_status = "NOT_RUN_GATES_FAILED"
            skip_reason = "identifiability_gates_failed"
        else:
            run_status = "NOT_RUN_INPUT_MISSING"
            skip_reason = "formal_null_control_inputs_not_prepared"
        rows.append(
            {
                "control_name": control,
                "control": control,
                "implemented": implemented,
                "eligible_to_run": bool(eligible and implemented),
                "run_status": run_status,
                "skip_reason": skip_reason,
                "blocks_performance_claim": True,
                "delta_auprc": pd.NA,
                "notes": "V4 requires this control before PERFORMANCE_GO",
            }
        )
    return pd.DataFrame(rows)
