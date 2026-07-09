from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from .ld import _z_ld_diagnostics


DEFAULT_SHRINKAGE_GRID = (0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10)


@dataclass(frozen=True)
class ShrinkageQCPoint:
    shrinkage_lambda: float
    minimum_eigenvalue: float
    psd_pass: bool
    z_ld_evaluated_count: int
    z_ld_max_chi2: float
    z_ld_outlier_count: int
    z_ld_outlier_fraction: float
    z_ld_pass: bool
    preliminary_qc_pass: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ShrinkageGridQC:
    transform: str
    nearest_psd_prohibited: bool
    selected_lambda: float | None
    points: tuple[ShrinkageQCPoint, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "transform": self.transform,
            "nearest_psd_prohibited": self.nearest_psd_prohibited,
            "selected_lambda": self.selected_lambda,
            "points": [point.to_dict() for point in self.points],
        }


def audit_diagonal_shrinkage_grid(
    matrix: Sequence[Sequence[float]],
    z_scores: Sequence[float],
    *,
    lambdas: Sequence[float] = DEFAULT_SHRINKAGE_GRID,
    psd_tolerance: float = 1e-8,
    z_ld_null_z_max: float = 6.0,
    z_ld_outlier_p_threshold: float = 1e-6,
    max_z_ld_outlier_fraction: float = 0.01,
    pseudoinverse_rcond: float = 1e-8,
) -> ShrinkageGridQC:
    """Audit a frozen diagonal-shrinkage grid with one eigendecomposition.

    The selected value is only a *preliminary* choice.  Downstream code must
    additionally require SuSiE convergence, credible-set purity, retained
    alpha mass, and lambda-sensitivity before releasing results.
    """

    values = np.asarray(matrix, dtype=np.float64)
    z = np.asarray(z_scores, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[0] != values.shape[1]:
        raise ValueError("LD matrix must be non-empty and square")
    if z.shape != (values.shape[0],):
        raise ValueError("z_scores length must equal the LD matrix dimension")
    if not np.isfinite(values).all() or not np.isfinite(z).all():
        raise ValueError("LD matrix and z_scores must be finite")
    checked = tuple(float(value) for value in lambdas)
    if not checked or any(value < 0.0 or value > 1.0 for value in checked):
        raise ValueError("all shrinkage lambdas must be in [0, 1]")
    if any(right <= left for left, right in zip(checked, checked[1:], strict=False)):
        raise ValueError("shrinkage lambdas must be strictly increasing")

    symmetric = (values + values.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    points: list[ShrinkageQCPoint] = []
    for shrinkage_lambda in checked:
        transformed = (1.0 - shrinkage_lambda) * eigenvalues + shrinkage_lambda
        evaluated, maximum, outliers, fraction = _z_ld_diagnostics(
            transformed,
            eigenvectors,
            z,
            null_z_max=z_ld_null_z_max,
            outlier_p_threshold=z_ld_outlier_p_threshold,
            pseudoinverse_rcond=pseudoinverse_rcond,
        )
        psd_pass = bool(transformed[0] >= -psd_tolerance)
        z_ld_pass = bool(fraction <= max_z_ld_outlier_fraction)
        points.append(
            ShrinkageQCPoint(
                shrinkage_lambda=shrinkage_lambda,
                minimum_eigenvalue=float(transformed[0]),
                psd_pass=psd_pass,
                z_ld_evaluated_count=evaluated,
                z_ld_max_chi2=maximum,
                z_ld_outlier_count=outliers,
                z_ld_outlier_fraction=fraction,
                z_ld_pass=z_ld_pass,
                preliminary_qc_pass=psd_pass and z_ld_pass,
            )
        )
    selected = next(
        (point.shrinkage_lambda for point in points if point.preliminary_qc_pass),
        None,
    )
    return ShrinkageGridQC(
        transform="R_lambda=(1-lambda)R+lambda*I",
        nearest_psd_prohibited=True,
        selected_lambda=selected,
        points=tuple(points),
    )
