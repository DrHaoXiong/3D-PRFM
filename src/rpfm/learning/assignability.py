from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from rpfm.errors import LeakageError


@dataclass(frozen=True)
class GeneRankingSummary:
    row_id: str
    outer_fold: int
    generated_out_of_fold: bool
    max_gene_score: float
    top1_top2_gap: float
    entropy: float
    top_gene_probability: float
    candidate_count: int
    coverage: float
    missingness: float
    label_assignable: int


def validate_assignability_training_rows(rows: Iterable[GeneRankingSummary]) -> None:
    """Reject in-fold gene summaries before fitting assignability."""

    seen: set[str] = set()
    for row in rows:
        if row.row_id in seen:
            raise LeakageError(f"duplicate training row: {row.row_id}")
        seen.add(row.row_id)
        if not row.generated_out_of_fold:
            raise LeakageError(
                f"assignability row {row.row_id} uses in-fold gene-ranking summaries"
            )
        if row.candidate_count < 0:
            raise LeakageError(f"negative candidate count for {row.row_id}")
        if row.label_assignable not in (0, 1):
            raise LeakageError(f"assignability label must be 0/1 for {row.row_id}")

