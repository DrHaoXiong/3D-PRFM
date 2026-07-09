from __future__ import annotations

from typing import Sequence

import numpy as np


def apply_diagonal_shrinkage(
    matrix: Sequence[Sequence[float]], shrinkage_lambda: float
) -> np.ndarray:
    """Return ``(1-lambda) * R + lambda * I`` without any PSD projection.

    This is the only LD regularization permitted by the v1 protocol.  The
    original matrix must be retained and audited separately.
    """

    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[0] != values.shape[1]:
        raise ValueError("LD matrix must be non-empty and square")
    if not np.isfinite(values).all():
        raise ValueError("LD matrix contains non-finite values")
    shrinkage_lambda = float(shrinkage_lambda)
    if not 0.0 <= shrinkage_lambda <= 1.0:
        raise ValueError("shrinkage_lambda must be in [0, 1]")
    return (1.0 - shrinkage_lambda) * values + shrinkage_lambda * np.eye(
        values.shape[0], dtype=np.float64
    )


def shrinkage_interpretation(shrinkage_lambda: float, *, qc_pass: bool) -> str:
    """Return the preregistered interpretation tier for one locus."""

    value = float(shrinkage_lambda)
    if not 0.0 <= value <= 1.0:
        raise ValueError("shrinkage_lambda must be in [0, 1]")
    if not qc_pass or value > 0.10:
        return "excluded_or_sensitivity_only"
    if value <= 0.02:
        return "primary"
    if value <= 0.05:
        return "primary_strong_sensitivity"
    return "downgraded_cautious"
