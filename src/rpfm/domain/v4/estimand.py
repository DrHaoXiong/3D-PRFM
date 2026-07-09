from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SignalAssignmentResult:
    regulatory_mass: pd.DataFrame
    unassigned_mass: pd.DataFrame
    mass_error: float


def normalize_alpha(alpha: Mapping[str, float]) -> dict[str, float]:
    total = float(sum(max(float(value), 0.0) for value in alpha.values()))
    if total <= 0 or not math.isfinite(total):
        raise ValueError("alpha mass must be positive and finite")
    return {str(key): max(float(value), 0.0) / total for key, value in alpha.items()}


def softmax_by_variant(scores: pd.DataFrame, score_col: str = "score") -> pd.DataFrame:
    required = {"variant_id", "gene_id", score_col}
    if missing := required.difference(scores.columns):
        raise ValueError(f"gene score table missing columns: {sorted(missing)}")
    frame = scores.loc[:, ["variant_id", "gene_id", score_col]].copy()
    frame[score_col] = pd.to_numeric(frame[score_col], errors="coerce").fillna(-1e300)
    group = frame.variant_id.astype(str)
    shifted = frame[score_col] - frame[score_col].groupby(group, sort=False).transform("max")
    weights = np.exp(shifted.clip(lower=-745, upper=709))
    denom = pd.Series(weights, index=frame.index).groupby(group, sort=False).transform("sum")
    frame["r_given_variant"] = (pd.Series(weights, index=frame.index) / denom).fillna(0.0)
    return frame.drop(columns=[score_col])


def assign_signal_mass(
    *,
    signal_id: str,
    alpha_qc: Mapping[str, float],
    assignability: Mapping[str, float],
    gene_probabilities: pd.DataFrame,
) -> SignalAssignmentResult:
    alpha = normalize_alpha(alpha_qc)
    probs = gene_probabilities.copy()
    required = {"variant_id", "gene_id", "r_given_variant"}
    if missing := required.difference(probs.columns):
        raise ValueError(f"gene probabilities missing columns: {sorted(missing)}")
    rows = []
    unassigned_rows = []
    for variant_id, alpha_value in alpha.items():
        q = min(max(float(assignability.get(variant_id, 0.0)), 0.0), 1.0)
        subset = probs.loc[probs.variant_id.astype(str).eq(str(variant_id))].copy()
        if subset.empty:
            q = 0.0
        else:
            total = float(pd.to_numeric(subset.r_given_variant, errors="coerce").sum())
            if total <= 0:
                q = 0.0
            else:
                subset["r_given_variant"] = subset.r_given_variant.astype(float) / total
                for row in subset.itertuples(index=False):
                    rows.append(
                        {
                            "signal_id": signal_id,
                            "variant_id": variant_id,
                            "gene_id": str(row.gene_id),
                            "R_k_v_g": float(alpha_value * q * row.r_given_variant),
                        }
                    )
        unassigned_rows.append(
            {
                "signal_id": signal_id,
                "variant_id": variant_id,
                "U_k_v": float(alpha_value * (1.0 - q)),
            }
        )
    regulatory = pd.DataFrame(rows, columns=["signal_id", "variant_id", "gene_id", "R_k_v_g"])
    unassigned = pd.DataFrame(unassigned_rows, columns=["signal_id", "variant_id", "U_k_v"])
    mass = float(regulatory.R_k_v_g.sum() if not regulatory.empty else 0.0)
    mass += float(unassigned.U_k_v.sum() if not unassigned.empty else 0.0)
    return SignalAssignmentResult(regulatory, unassigned, abs(mass - 1.0))


def assert_mass_conservation(result: SignalAssignmentResult, tolerance: float = 1e-12) -> None:
    if result.mass_error > tolerance:
        raise AssertionError(f"signal mass conservation failed: {result.mass_error}")

