from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Mapping

from rpfm.contracts.validation import finite_probability
from rpfm.errors import SignalQCError


@dataclass(frozen=True)
class AlphaVariant:
    variant_id: str
    alpha_original: float
    qc_pass: bool
    alpha_qc_renorm: float | None


@dataclass(frozen=True)
class AlphaQCResult:
    signal_id: str
    original_mass: float
    retained_mass: float
    min_retained_mass: float
    excluded: bool
    variants: tuple[AlphaVariant, ...]
    exclusion_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "signal_id": self.signal_id,
            "original_mass": self.original_mass,
            "retained_mass": self.retained_mass,
            "min_retained_mass": self.min_retained_mass,
            "excluded": self.excluded,
            "exclusion_reason": self.exclusion_reason,
            "variants": [asdict(v) for v in self.variants],
        }


def qc_susie_alpha(
    signal_id: str,
    alpha_original: Mapping[str, float],
    qc_pass: Mapping[str, bool],
    *,
    min_retained_mass: float = 0.95,
    original_mass_tolerance: float = 1e-6,
) -> AlphaQCResult:
    """Restrict SuSiE alpha to QC-passed variants and conditionally renormalize."""

    if not signal_id:
        raise SignalQCError("signal_id must be non-empty")
    if not alpha_original:
        raise SignalQCError("a SuSiE signal must contain at least one variant")
    finite_probability(
        min_retained_mass, "min_retained_mass", error_type=SignalQCError
    )

    unknown_qc = set(qc_pass).difference(alpha_original)
    if unknown_qc:
        raise SignalQCError(f"QC flags contain unknown variants: {sorted(unknown_qc)}")

    checked: dict[str, float] = {}
    for variant_id, alpha in alpha_original.items():
        if not variant_id:
            raise SignalQCError("variant_id must be non-empty")
        checked[variant_id] = finite_probability(
            alpha, f"alpha[{variant_id}]", error_type=SignalQCError
        )

    original_mass = math.fsum(checked.values())
    if abs(original_mass - 1.0) > original_mass_tolerance:
        raise SignalQCError(
            f"original alpha mass for {signal_id} is {original_mass:.17g}, expected 1"
        )

    passed_ids = [variant_id for variant_id in checked if bool(qc_pass.get(variant_id, False))]
    retained_mass = math.fsum(checked[variant_id] for variant_id in passed_ids)
    excluded = retained_mass < min_retained_mass or retained_mass <= 0.0
    reason = None
    if excluded:
        reason = (
            f"retained_alpha_mass={retained_mass:.17g} below "
            f"min_retained_alpha_mass={min_retained_mass:.17g}"
        )

    variants = tuple(
        AlphaVariant(
            variant_id=variant_id,
            alpha_original=alpha,
            qc_pass=variant_id in passed_ids,
            alpha_qc_renorm=(alpha / retained_mass)
            if (not excluded and variant_id in passed_ids)
            else None,
        )
        for variant_id, alpha in checked.items()
    )
    return AlphaQCResult(
        signal_id=signal_id,
        original_mass=original_mass,
        retained_mass=retained_mass,
        min_retained_mass=min_retained_mass,
        excluded=excluded,
        variants=variants,
        exclusion_reason=reason,
    )

