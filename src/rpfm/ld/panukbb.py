from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


ORDERED_MANIFEST_COLUMNS = (
    "matrix_index",
    "panukbb_idx",
    "normalized_variant_id",
    "grch38_chrom",
    "grch38_pos",
    "grch38_ref",
    "grch38_alt",
)


def construct_signed_matrix(
    upper_half: np.ndarray,
    allele_order_signs: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Symmetrize Pan-UKBB's upper half and orient it to target ALT dosage.

    ``allele_order_signs`` is +1 when Pan-UKBB ALT dosage already represents
    the target ALT allele and -1 when the dosage orientation is reversed.
    """

    half = np.asarray(upper_half, dtype=np.float64)
    signs = np.asarray(allele_order_signs, dtype=np.int8)
    if half.ndim != 2 or half.shape[0] == 0 or half.shape[0] != half.shape[1]:
        raise ValueError("upper_half must be nonempty and square")
    if signs.shape != (half.shape[0],) or not np.isin(signs, (-1, 1)).all():
        raise ValueError("allele_order_signs must contain one +1/-1 value per variant")
    if not np.isfinite(half).all():
        raise ValueError("upper_half contains non-finite values")
    lower_triangle_error = float(np.max(np.abs(np.tril(half, k=-1)), initial=0.0))
    if lower_triangle_error > 1e-12:
        raise ValueError(
            f"Pan-UKBB matrix is not upper-triangular; lower error={lower_triangle_error}"
        )
    matrix = half + half.T - np.diag(np.diag(half))
    matrix *= np.outer(signs, signs)
    np.fill_diagonal(matrix, 1.0)
    return matrix


def validate_ordered_manifest(frame: pd.DataFrame) -> None:
    """Fail unless a Pan-UKBB manifest has a strict, reproducible matrix order."""

    missing = set(ORDERED_MANIFEST_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"ordered LD manifest missing columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("ordered LD manifest is empty")
    expected = np.arange(len(frame), dtype=np.int64)
    observed = frame["matrix_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(observed, expected):
        raise ValueError("matrix_index must be contiguous, zero-based, and in row order")
    pan_indices = frame["panukbb_idx"].to_numpy(dtype=np.int64)
    if np.any(np.diff(pan_indices) <= 0):
        raise ValueError("panukbb_idx must be strictly increasing")
    if frame["normalized_variant_id"].duplicated().any():
        raise ValueError("ordered LD manifest contains duplicate GRCh38 variant IDs")
    if frame["panukbb_idx"].duplicated().any():
        raise ValueError("ordered LD manifest contains duplicate Pan-UKBB indices")
