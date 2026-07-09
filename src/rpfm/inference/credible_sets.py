from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from rpfm.contracts.validation import finite_probability


@dataclass(frozen=True)
class CredibleSetMember:
    member_id: str
    probability: float
    cumulative_probability: float


def build_gene_credible_set(
    gene_probabilities: Mapping[str, float],
    unassigned_probability: float,
    coverage: float,
) -> tuple[CredibleSetMember, ...]:
    finite_probability(coverage, "credible_set_coverage")
    members = list(gene_probabilities.items()) + [("UNASSIGNED", unassigned_probability)]
    members.sort(key=lambda item: (-item[1], item[0]))
    output: list[CredibleSetMember] = []
    cumulative = 0.0
    for member_id, probability in members:
        if probability <= 0.0:
            continue
        cumulative += probability
        output.append(CredibleSetMember(member_id, probability, cumulative))
        if cumulative >= coverage:
            break
    return tuple(output)

