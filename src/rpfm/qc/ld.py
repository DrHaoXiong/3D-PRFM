from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from scipy.stats import chi2


@dataclass(frozen=True)
class AlleleAlignment:
    status: str
    effect_is_alt: bool | None
    strand_flip: bool | None
    ld_effect_allele_frequency: float | None
    allele_frequency_difference: float | None
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LDQCReport:
    n_variants: int
    symmetry_error: float
    diagonal_error: float
    psd_pass: bool
    minimum_cholesky_pivot: float
    minimum_eigenvalue: float
    numerical_rank: int
    condition_number: float
    severe_psd_failure: bool
    variant_overlap: float | None
    allele_frequency_max_difference: float | None
    allele_frequency_median_difference: float | None
    allele_frequency_mismatch_count: int | None
    z_ld_evaluated_count: int | None
    z_ld_max_chi2: float | None
    z_ld_outlier_count: int | None
    z_ld_outlier_fraction: float | None
    passed: bool
    failures: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _reverse_complement(allele: str) -> str:
    value = allele.upper()
    if not value or any(base not in "ACGT" for base in value):
        raise ValueError(f"allele is not a DNA sequence: {allele!r}")
    return value.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def align_alleles_to_ld(
    effect_allele: str,
    other_allele: str,
    gwas_effect_allele_frequency: float,
    ld_ref: str,
    ld_alt: str,
    ld_alt_allele_frequency: float,
    *,
    max_allele_frequency_difference: float = 0.10,
    palindromic_resolution_margin: float = 0.10,
) -> AlleleAlignment:
    """Align one normalized GWAS allele pair to the LD panel.

    Palindromic SNPs are retained only when allele frequency distinguishes the
    two possible orientations. The threshold is never used to alter a
    continuous frequency; it only determines whether the alignment is usable.
    """

    ea = effect_allele.upper()
    oa = other_allele.upper()
    ref = ld_ref.upper()
    alt = ld_alt.upper()
    eaf = float(gwas_effect_allele_frequency)
    alt_af = float(ld_alt_allele_frequency)
    if not 0.0 <= eaf <= 1.0 or not 0.0 <= alt_af <= 1.0:
        raise ValueError("allele frequencies must be in [0, 1]")

    candidates: dict[tuple[bool, bool], tuple[float, float]] = {}
    for strand_flip in (False, True):
        aligned_ea = _reverse_complement(ea) if strand_flip else ea
        aligned_oa = _reverse_complement(oa) if strand_flip else oa
        if (aligned_ea, aligned_oa) == (alt, ref):
            effect_is_alt = True
        elif (aligned_ea, aligned_oa) == (ref, alt):
            effect_is_alt = False
        else:
            continue
        ld_effect_af = alt_af if effect_is_alt else 1.0 - alt_af
        difference = abs(eaf - ld_effect_af)
        candidates[(effect_is_alt, strand_flip)] = (ld_effect_af, difference)

    if not candidates:
        return AlleleAlignment("allele_mismatch", None, None, None, None, False)

    collapsed: dict[bool, tuple[bool, float, float]] = {}
    for (effect_is_alt, strand_flip), (ld_effect_af, difference) in candidates.items():
        previous = collapsed.get(effect_is_alt)
        if previous is None or difference < previous[2]:
            collapsed[effect_is_alt] = (strand_flip, ld_effect_af, difference)
    ordered = sorted(
        (
            (effect_is_alt, strand_flip, ld_effect_af, difference)
            for effect_is_alt, (strand_flip, ld_effect_af, difference) in collapsed.items()
        ),
        key=lambda value: value[3],
    )
    effect_is_alt, strand_flip, ld_effect_af, difference = ordered[0]
    palindromic = len(ea) == len(oa) == 1 and {ea, oa} in ({"A", "T"}, {"C", "G"})
    if palindromic and len(ordered) > 1:
        orientation_gap = ordered[1][3] - difference
        if orientation_gap < palindromic_resolution_margin:
            return AlleleAlignment(
                "palindromic_ambiguous",
                None,
                None,
                None,
                difference,
                False,
            )
    if difference > max_allele_frequency_difference:
        return AlleleAlignment(
            "allele_frequency_mismatch",
            effect_is_alt,
            strand_flip,
            ld_effect_af,
            difference,
            False,
        )
    status = "palindromic_resolved" if palindromic else ("strand_flip" if strand_flip else "aligned")
    return AlleleAlignment(
        status,
        effect_is_alt,
        strand_flip,
        ld_effect_af,
        difference,
        True,
    )


def _z_ld_diagnostics(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    z_scores: np.ndarray,
    *,
    null_z_max: float,
    outlier_p_threshold: float,
    pseudoinverse_rcond: float,
) -> tuple[int, float, int, float]:
    """Return null-variant kriging diagnostics using the LD precision matrix.

    The pseudoinverse is diagnostic only; the returned matrix is never used as
    a silently repaired fine-mapping LD matrix.
    """

    keep = np.abs(eigenvalues) > pseudoinverse_rcond
    if not np.any(keep):
        return 0, 0.0, 0, 0.0
    vectors = eigenvectors[:, keep]
    inverse_values = 1.0 / eigenvalues[keep]
    # Compute Pz and diag(P) from the eigendecomposition without materializing
    # the dense pseudoinverse P. This avoids a second O(n^3) decomposition.
    score = vectors @ (inverse_values * (vectors.T @ z_scores))
    diagonal = np.square(vectors) @ inverse_values
    eligible = np.isfinite(z_scores) & (np.abs(z_scores) <= null_z_max) & (diagonal > 0.0)
    if not np.any(eligible):
        return 0, 0.0, 0, 0.0
    statistics = np.square(score[eligible]) / diagonal[eligible]
    p_values = chi2.sf(statistics, df=1)
    outliers = int(np.sum(p_values < outlier_p_threshold))
    evaluated = int(statistics.size)
    return evaluated, float(np.max(statistics)), outliers, outliers / evaluated


def audit_ld_matrix(
    matrix: Sequence[Sequence[float]],
    *,
    gwas_variant_count: int | None = None,
    matched_variant_count: int | None = None,
    gwas_allele_frequencies: Sequence[float] | None = None,
    ld_allele_frequencies: Sequence[float] | None = None,
    z_scores: Sequence[float] | None = None,
    max_symmetry_error: float = 1e-8,
    max_diagonal_error: float = 1e-6,
    min_variant_overlap: float = 0.95,
    max_allele_frequency_difference: float = 0.10,
    psd_tolerance: float = 1e-8,
    severe_psd_tolerance: float = 1e-4,
    z_ld_null_z_max: float = 6.0,
    z_ld_outlier_p_threshold: float = 1e-6,
    max_z_ld_outlier_fraction: float = 0.01,
    pseudoinverse_rcond: float = 1e-8,
) -> LDQCReport:
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[0] != values.shape[1]:
        raise ValueError("LD matrix must be non-empty and square")
    if not np.isfinite(values).all():
        raise ValueError("LD matrix contains non-finite values")
    n = values.shape[0]

    symmetry_error = float(np.max(np.abs(values - values.T)))
    diagonal_error = float(np.max(np.abs(np.diag(values) - 1.0)))
    symmetric = (values + values.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    minimum_eigenvalue = float(eigenvalues[0])
    maximum_eigenvalue = float(eigenvalues[-1])
    numerical_rank = int(np.sum(np.abs(eigenvalues) > pseudoinverse_rcond))
    positive = eigenvalues[eigenvalues > pseudoinverse_rcond]
    condition_number = (
        float(maximum_eigenvalue / positive[0]) if positive.size else math.inf
    )
    try:
        lower = np.linalg.cholesky(symmetric + np.eye(n) * psd_tolerance)
        cholesky_pass = True
        minimum_pivot = float(np.min(np.square(np.diag(lower))) - psd_tolerance)
    except np.linalg.LinAlgError:
        cholesky_pass = False
        minimum_pivot = minimum_eigenvalue
    psd_pass = minimum_eigenvalue >= -psd_tolerance and cholesky_pass
    severe_psd_failure = minimum_eigenvalue < -severe_psd_tolerance

    overlap = None
    if gwas_variant_count is not None or matched_variant_count is not None:
        if not gwas_variant_count or matched_variant_count is None:
            raise ValueError("both positive gwas_variant_count and matched_variant_count are required")
        overlap = matched_variant_count / gwas_variant_count

    af_max = None
    af_median = None
    af_mismatch_count = None
    if gwas_allele_frequencies is not None or ld_allele_frequencies is not None:
        if gwas_allele_frequencies is None or ld_allele_frequencies is None:
            raise ValueError("both GWAS and LD allele frequencies are required")
        gwas_af = np.asarray(gwas_allele_frequencies, dtype=float)
        ld_af = np.asarray(ld_allele_frequencies, dtype=float)
        if gwas_af.shape != ld_af.shape:
            raise ValueError("allele-frequency arrays must have equal length")
        differences = np.abs(gwas_af - ld_af)
        af_max = float(np.max(differences, initial=0.0))
        af_median = float(np.median(differences)) if differences.size else 0.0
        af_mismatch_count = int(np.sum(differences > max_allele_frequency_difference))

    z_evaluated = None
    z_max = None
    z_outliers = None
    z_outlier_fraction = None
    if z_scores is not None:
        z = np.asarray(z_scores, dtype=float)
        if z.shape != (n,):
            raise ValueError("z_scores length must equal the LD matrix dimension")
        z_evaluated, z_max, z_outliers, z_outlier_fraction = _z_ld_diagnostics(
            eigenvalues,
            eigenvectors,
            z,
            null_z_max=z_ld_null_z_max,
            outlier_p_threshold=z_ld_outlier_p_threshold,
            pseudoinverse_rcond=pseudoinverse_rcond,
        )

    failures: list[str] = []
    if symmetry_error > max_symmetry_error:
        failures.append("ld_not_symmetric")
    if diagonal_error > max_diagonal_error:
        failures.append("ld_diagonal_not_one")
    if not psd_pass:
        failures.append("ld_not_psd")
    if severe_psd_failure:
        failures.append("ld_severely_non_psd")
    if overlap is not None and overlap < min_variant_overlap:
        failures.append("insufficient_variant_overlap")
    if af_mismatch_count:
        failures.append("allele_frequency_mismatch")
    if z_outlier_fraction is not None and z_outlier_fraction > max_z_ld_outlier_fraction:
        failures.append("z_ld_inconsistency")

    return LDQCReport(
        n_variants=n,
        symmetry_error=symmetry_error,
        diagonal_error=diagonal_error,
        psd_pass=psd_pass,
        minimum_cholesky_pivot=minimum_pivot,
        minimum_eigenvalue=minimum_eigenvalue,
        numerical_rank=numerical_rank,
        condition_number=condition_number,
        severe_psd_failure=severe_psd_failure,
        variant_overlap=overlap,
        allele_frequency_max_difference=af_max,
        allele_frequency_median_difference=af_median,
        allele_frequency_mismatch_count=af_mismatch_count,
        z_ld_evaluated_count=z_evaluated,
        z_ld_max_chi2=z_max,
        z_ld_outlier_count=z_outliers,
        z_ld_outlier_fraction=z_outlier_fraction,
        passed=not failures,
        failures=tuple(failures),
    )
