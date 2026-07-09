from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Mapping

from rpfm.contracts.validation import finite_probability
from rpfm.errors import SignalQCError
from rpfm.finemap.alpha import AlphaQCResult

from .credible_sets import CredibleSetMember, build_gene_credible_set
from .distributions import distribution_entropy, temperature_softmax


@dataclass(frozen=True)
class ReasonCodes:
    missing_coverage: bool = False
    coding_splicing: bool = False
    promoter_proximal: bool = False
    low_support: bool = False
    no_candidate_gene: bool = False


@dataclass(frozen=True)
class VariantGeneProbability:
    signal_id: str
    variant_id: str
    gene_id: str
    alpha_qc_renorm: float
    assignability_prob: float
    gene_probability_given_variant: float
    gene_entropy: float
    path_probability: float
    assignment_threshold: float
    high_confidence_call: bool


@dataclass(frozen=True)
class VariantUnassignedProbability:
    signal_id: str
    variant_id: str
    alpha_qc_renorm: float
    assignability_prob: float
    unassigned_probability: float
    reasons: ReasonCodes


@dataclass(frozen=True)
class SignalInference:
    signal_id: str
    retained_alpha_mass: float
    path_rows: tuple[VariantGeneProbability, ...]
    unassigned_rows: tuple[VariantUnassignedProbability, ...]
    gene_probabilities: Mapping[str, float]
    unassigned_probability: float
    cell_support: Mapping[str, Mapping[str, Mapping[str, float]]]
    triplet_scores: tuple[Mapping[str, object], ...]
    credible_set: tuple[CredibleSetMember, ...]
    total_probability: float
    diagnostics: Mapping[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "signal_id": self.signal_id,
            "retained_alpha_mass": self.retained_alpha_mass,
            "path_rows": [asdict(row) for row in self.path_rows],
            "unassigned_rows": [asdict(row) for row in self.unassigned_rows],
            "gene_probabilities": dict(self.gene_probabilities),
            "unassigned_probability": self.unassigned_probability,
            "cell_support": {
                variant: {gene: dict(contexts) for gene, contexts in genes.items()}
                for variant, genes in self.cell_support.items()
            },
            "triplet_scores": [dict(row) for row in self.triplet_scores],
            "credible_set": [asdict(member) for member in self.credible_set],
            "total_probability": self.total_probability,
            "diagnostics": dict(self.diagnostics),
        }


def infer_signal(
    alpha_qc: AlphaQCResult,
    gene_scores: Mapping[str, Mapping[str, float]],
    assignability: Mapping[str, float],
    *,
    temperature: float = 1.0,
    assignment_threshold: float = 0.8,
    credible_set_coverage: float = 0.95,
    reason_codes: Mapping[str, ReasonCodes] | None = None,
    context_scores: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
    mass_tolerance: float = 1e-12,
) -> SignalInference:
    """Compute signal-conditioned variant-gene and UNASSIGNED probabilities."""

    if alpha_qc.excluded:
        raise SignalQCError(
            f"signal {alpha_qc.signal_id} was excluded: {alpha_qc.exclusion_reason}"
        )
    finite_probability(
        assignment_threshold, "assignment_threshold", error_type=SignalQCError
    )
    reasons_by_variant = reason_codes or {}
    support_by_variant = context_scores or {}
    path_rows: list[VariantGeneProbability] = []
    unassigned_rows: list[VariantUnassignedProbability] = []
    gene_totals: dict[str, float] = {}

    for variant in alpha_qc.variants:
        if not variant.qc_pass:
            continue
        if variant.alpha_qc_renorm is None:
            raise SignalQCError("QC-passed variant is missing renormalized alpha")
        if variant.variant_id not in assignability:
            raise SignalQCError(f"missing assignability for {variant.variant_id}")

        scores = dict(gene_scores.get(variant.variant_id, {}))
        no_candidate = not scores
        a_v = finite_probability(
            assignability[variant.variant_id],
            f"a[{variant.variant_id}]",
            error_type=SignalQCError,
        )
        if no_candidate:
            a_v = 0.0
        gene_distribution = temperature_softmax(scores, temperature)
        entropy = distribution_entropy(gene_distribution)
        alpha = variant.alpha_qc_renorm

        for gene_id, r_vg in gene_distribution.items():
            probability = alpha * a_v * r_vg
            gene_totals[gene_id] = gene_totals.get(gene_id, 0.0) + probability
            path_rows.append(
                VariantGeneProbability(
                    signal_id=alpha_qc.signal_id,
                    variant_id=variant.variant_id,
                    gene_id=gene_id,
                    alpha_qc_renorm=alpha,
                    assignability_prob=a_v,
                    gene_probability_given_variant=r_vg,
                    gene_entropy=entropy,
                    path_probability=probability,
                    assignment_threshold=assignment_threshold,
                    high_confidence_call=a_v >= assignment_threshold,
                )
            )

        base_reasons = reasons_by_variant.get(variant.variant_id, ReasonCodes())
        reasons = ReasonCodes(
            missing_coverage=base_reasons.missing_coverage,
            coding_splicing=base_reasons.coding_splicing,
            promoter_proximal=base_reasons.promoter_proximal,
            low_support=base_reasons.low_support or a_v < assignment_threshold,
            no_candidate_gene=base_reasons.no_candidate_gene or no_candidate,
        )
        unassigned_rows.append(
            VariantUnassignedProbability(
                signal_id=alpha_qc.signal_id,
                variant_id=variant.variant_id,
                alpha_qc_renorm=alpha,
                assignability_prob=a_v,
                unassigned_probability=alpha * (1.0 - a_v),
                reasons=reasons,
            )
        )

    unassigned_total = math.fsum(row.unassigned_probability for row in unassigned_rows)
    path_total = math.fsum(row.path_probability for row in path_rows)
    total = path_total + unassigned_total
    if abs(total - 1.0) > mass_tolerance:
        raise SignalQCError(
            f"signal probability mass is {total:.17g}; expected 1 within {mass_tolerance}"
        )

    cell_support: dict[str, dict[str, dict[str, float]]] = {}
    triplet_scores: list[Mapping[str, object]] = []
    path_probability = {(row.variant_id, row.gene_id): row.path_probability for row in path_rows}
    for variant_id, genes in support_by_variant.items():
        for gene_id, contexts in genes.items():
            if (variant_id, gene_id) not in path_probability:
                continue
            checked_contexts: dict[str, float] = {}
            for context_id, support in contexts.items():
                checked_contexts[str(context_id)] = finite_probability(
                    support,
                    f"cell_support[{variant_id},{gene_id},{context_id}]",
                    error_type=SignalQCError,
                )
            support_mass = math.fsum(checked_contexts.values())
            if checked_contexts and abs(support_mass - 1.0) > mass_tolerance:
                raise SignalQCError(
                    f"cell support for {variant_id}/{gene_id} has mass {support_mass}"
                )
            cell_support.setdefault(variant_id, {})[gene_id] = dict(sorted(checked_contexts.items()))
            for context_id, support in sorted(checked_contexts.items()):
                triplet_scores.append(
                    {
                        "variant_id": variant_id,
                        "gene_id": gene_id,
                        "context_id": context_id,
                        "cell_support": support,
                        "exploratory_triplet_score": path_probability[(variant_id, gene_id)] * support,
                    }
                )

    return SignalInference(
        signal_id=alpha_qc.signal_id,
        retained_alpha_mass=alpha_qc.retained_mass,
        path_rows=tuple(path_rows),
        unassigned_rows=tuple(unassigned_rows),
        gene_probabilities=dict(sorted(gene_totals.items())),
        unassigned_probability=unassigned_total,
        cell_support=cell_support,
        triplet_scores=tuple(triplet_scores),
        credible_set=build_gene_credible_set(
            gene_totals, unassigned_total, credible_set_coverage
        ),
        total_probability=total,
        diagnostics={
            "path_probability_total": path_total,
            "unassigned_probability_total": unassigned_total,
            "mass_error": abs(total - 1.0),
            "n_qc_variants": len(unassigned_rows),
            "n_path_rows": len(path_rows),
        },
    )
