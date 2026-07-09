from __future__ import annotations

import numpy as np
import pandas as pd

from .config import V4Config


def build_model_scores(
    config: V4Config,
    label_registry: pd.DataFrame,
    evidence: pd.DataFrame,
    s0_scores: pd.DataFrame,
    gates: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = label_registry.loc[:, ["pair_id", "label_status", "label_value", "is_distal"]]
    frame = evidence.merge(labels, on="pair_id", how="left").merge(
        s0_scores.loc[:, ["pair_id", "s0_score"]],
        on="pair_id",
        how="left",
    )
    distance = pd.to_numeric(frame.get("distance_to_tss", 0.0), errors="coerce").abs().fillna(0.0)
    frame["M0_distance_score"] = -np.log1p(distance)
    frame["M2_s0_score"] = pd.to_numeric(frame.s0_score, errors="coerce").fillna(frame.M0_distance_score)
    frame["direct_supported"] = (
        frame.contact_available.fillna(False).astype(bool)
        | frame.variant_effect_available.fillna(False).astype(bool)
    )
    frame["contact_and_variant_effect_supported"] = (
        frame.contact_available.fillna(False).astype(bool)
        & frame.variant_effect_available.fillna(False).astype(bool)
    )
    frame["context_matched"] = (
        pd.to_numeric(frame.get("context_matched_expression", 0.0), errors="coerce").fillna(0.0).gt(0.0)
        if "context_matched_expression" in frame.columns
        else False
    )
    eligible = bool(gates.get("all_identifiability_gates_passed", False))
    frame["M5_score"] = frame.M2_s0_score
    frame["M5_status"] = "not_run_identifiability_gates_failed" if not eligible else "eligible_untrained_placeholder"
    frame["residual_training_skipped"] = not eligible
    frame["m5_equals_m2_by_construction"] = not eligible
    frame["m5_placeholder_reason"] = "identifiability_gates_failed" if not eligible else ""
    frame["trained_residual_model_available"] = False
    artifact = pd.DataFrame(
        [
            {
                "model": "M5_placeholder_equals_M2"
                if not eligible
                else "M5_s0_contact_gated_variant_effect",
                "status": "not_run_identifiability_gates_failed"
                if not eligible
                else "eligible_placeholder_not_optimized",
                "reason": "V4 gate-first contract prevents residual training before gates pass"
                if not eligible
                else "residual training hook available",
                "residual_training_skipped": not eligible,
                "m5_equals_m2_by_construction": not eligible,
                "m5_placeholder_reason": "identifiability_gates_failed" if not eligible else "",
                "trained_residual_model_available": False,
                "random_seed": config.random_seed,
            }
        ]
    )
    return frame, artifact
