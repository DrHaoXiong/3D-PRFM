from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Mapping

from rpfm.errors import SignalQCError


@dataclass(frozen=True)
class StabilityThresholds:
    max_total_variation: float = 0.20
    max_jensen_shannon: float = 0.05
    min_top3_jaccard: float = 2.0 / 3.0
    max_unassigned_delta: float = 0.10
    require_top_gene_agreement: bool = True


@dataclass(frozen=True)
class GeneAssignmentStability:
    total_variation: float
    jensen_shannon: float
    top_gene_primary: str
    top_gene_sensitivity: str
    top_gene_agreement: bool
    top3_jaccard: float
    unassigned_delta: float
    primary_ld_qc_status: str
    sensitivity_ld_qc_status: str
    stability_pass: bool
    high_confidence_eligible: bool
    interpretation: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _distribution(
    genes: Mapping[str, float], unassigned: float
) -> dict[str, float]:
    values = {str(gene): float(value) for gene, value in genes.items()}
    values["UNASSIGNED"] = float(unassigned)
    if any(not math.isfinite(value) or value < 0.0 for value in values.values()):
        raise SignalQCError("gene assignment distribution must be finite and non-negative")
    total = math.fsum(values.values())
    if abs(total - 1.0) > 1e-12:
        raise SignalQCError(f"gene assignment distribution mass is {total}")
    return values


def compare_gene_assignments(
    primary_genes: Mapping[str, float],
    primary_unassigned: float,
    sensitivity_genes: Mapping[str, float],
    sensitivity_unassigned: float,
    *,
    primary_ld_qc_status: str,
    sensitivity_ld_qc_status: str,
    thresholds: StabilityThresholds = StabilityThresholds(),
) -> GeneAssignmentStability:
    primary = _distribution(primary_genes, primary_unassigned)
    sensitivity = _distribution(sensitivity_genes, sensitivity_unassigned)
    members = sorted(set(primary) | set(sensitivity))
    p = [primary.get(member, 0.0) for member in members]
    q = [sensitivity.get(member, 0.0) for member in members]
    total_variation = 0.5 * math.fsum(abs(left - right) for left, right in zip(p, q, strict=True))
    midpoint = [(left + right) / 2.0 for left, right in zip(p, q, strict=True)]

    def kl(left: list[float], right: list[float]) -> float:
        return math.fsum(
            value * math.log(value / target)
            for value, target in zip(left, right, strict=True)
            if value > 0.0 and target > 0.0
        )

    js = 0.5 * kl(p, midpoint) + 0.5 * kl(q, midpoint)
    primary_ranked = sorted(primary.items(), key=lambda item: (-item[1], item[0]))
    sensitivity_ranked = sorted(sensitivity.items(), key=lambda item: (-item[1], item[0]))
    top_primary = primary_ranked[0][0]
    top_sensitivity = sensitivity_ranked[0][0]
    top3_primary = {member for member, _ in primary_ranked[:3]}
    top3_sensitivity = {member for member, _ in sensitivity_ranked[:3]}
    top3_union = top3_primary | top3_sensitivity
    top3_jaccard = len(top3_primary & top3_sensitivity) / len(top3_union)
    unassigned_delta = abs(primary["UNASSIGNED"] - sensitivity["UNASSIGNED"])
    top_agreement = top_primary == top_sensitivity
    stability_pass = (
        total_variation <= thresholds.max_total_variation
        and js <= thresholds.max_jensen_shannon
        and top3_jaccard >= thresholds.min_top3_jaccard
        and unassigned_delta <= thresholds.max_unassigned_delta
        and (top_agreement or not thresholds.require_top_gene_agreement)
    )
    accepted_qc = {"PASS", "PASS_PRIMARY", "PASS_SENSITIVITY"}
    both_qc = primary_ld_qc_status in accepted_qc and sensitivity_ld_qc_status in accepted_qc
    high_confidence = both_qc and stability_pass
    if high_confidence:
        interpretation = "high_confidence_ld_robust"
    elif not both_qc:
        interpretation = "provisional_stability_only"
    else:
        interpretation = "ld_reference_unstable"
    return GeneAssignmentStability(
        total_variation=total_variation,
        jensen_shannon=js,
        top_gene_primary=top_primary,
        top_gene_sensitivity=top_sensitivity,
        top_gene_agreement=top_agreement,
        top3_jaccard=top3_jaccard,
        unassigned_delta=unassigned_delta,
        primary_ld_qc_status=primary_ld_qc_status,
        sensitivity_ld_qc_status=sensitivity_ld_qc_status,
        stability_pass=stability_pass,
        high_confidence_eligible=high_confidence,
        interpretation=interpretation,
    )
