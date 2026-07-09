"""Claim-safe result summaries and evidence grading."""

from .tiers import TraitTier, trait_tier
from .stability import (
    GeneAssignmentStability,
    StabilityThresholds,
    compare_gene_assignments,
)

__all__ = [
    "GeneAssignmentStability",
    "StabilityThresholds",
    "TraitTier",
    "compare_gene_assignments",
    "trait_tier",
]
