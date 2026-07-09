from __future__ import annotations

import numpy as np
import pytest

from rpfm.ld import apply_diagonal_shrinkage, shrinkage_interpretation
from rpfm.qc import audit_diagonal_shrinkage_grid


def test_diagonal_shrinkage_is_exactly_convex_identity_mix() -> None:
    matrix = np.array([[1.0, 1.1], [1.1, 1.0]])
    observed = apply_diagonal_shrinkage(matrix, 0.10)
    expected = 0.90 * matrix + 0.10 * np.eye(2)
    np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_diagonal_shrinkage_rejects_invalid_lambda(value: float) -> None:
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        apply_diagonal_shrinkage(np.eye(2), value)


@pytest.mark.parametrize(
    ("value", "qc_pass", "expected"),
    [
        (0.02, True, "primary"),
        (0.05, True, "primary_strong_sensitivity"),
        (0.10, True, "downgraded_cautious"),
        (0.11, True, "excluded_or_sensitivity_only"),
        (0.01, False, "excluded_or_sensitivity_only"),
    ],
)
def test_shrinkage_interpretation_boundaries(
    value: float, qc_pass: bool, expected: str
) -> None:
    assert shrinkage_interpretation(value, qc_pass=qc_pass) == expected


def test_grid_selects_smallest_psd_and_z_ld_passing_lambda() -> None:
    matrix = np.array([[1.0, 1.01], [1.01, 1.0]])
    result = audit_diagonal_shrinkage_grid(
        matrix,
        [0.0, 0.0],
        lambdas=[0.0, 0.005, 0.01, 0.02],
    )
    assert result.nearest_psd_prohibited
    assert result.selected_lambda == 0.01
    assert not result.points[1].psd_pass
    assert result.points[2].preliminary_qc_pass


def test_grid_requires_strictly_increasing_frozen_lambdas() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        audit_diagonal_shrinkage_grid(np.eye(2), [0.0, 0.0], lambdas=[0.02, 0.01])
