from __future__ import annotations

from typing import Mapping

from rpfm.inference.distributions import distribution_entropy, temperature_softmax


def summarize_gene_scores(
    scores: Mapping[str, float], *, temperature: float = 1.0
) -> dict[str, float | int]:
    """Create the summaries consumed by assignability.

    Callers are responsible for generating these scores out of fold during
    training; this function only computes deterministic summaries.
    """

    probabilities = temperature_softmax(scores, temperature)
    ordered_scores = sorted((float(value) for value in scores.values()), reverse=True)
    top_score = ordered_scores[0] if ordered_scores else 0.0
    gap = top_score - ordered_scores[1] if len(ordered_scores) > 1 else top_score
    return {
        "max_gene_score": top_score,
        "top1_top2_gap": gap,
        "entropy": distribution_entropy(probabilities),
        "top_gene_probability": max(probabilities.values(), default=0.0),
        "candidate_count": len(scores),
    }

