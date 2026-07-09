from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True)
class CandidateGeneSet:
    variant_id: str
    genes: tuple[str, ...]
    sources_by_gene: Mapping[str, tuple[str, ...]]


def build_candidate_gene_set(
    variant_id: str,
    *,
    contact_genes: Iterable[str] = (),
    pchic_genes: Iterable[str] = (),
    abc_genes: Iterable[str] = (),
    window_genes: Iterable[str] = (),
) -> CandidateGeneSet:
    if not variant_id:
        raise ValueError("variant_id must be non-empty")
    source_sets = {
        "contact": set(contact_genes),
        "pchic": set(pchic_genes),
        "abc": set(abc_genes),
        "window": set(window_genes),
    }
    genes = sorted(set().union(*source_sets.values()))
    sources = {
        gene: tuple(source for source, values in source_sets.items() if gene in values)
        for gene in genes
    }
    return CandidateGeneSet(variant_id, tuple(genes), sources)

