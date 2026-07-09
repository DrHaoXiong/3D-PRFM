from __future__ import annotations

import hashlib
import random
from typing import Mapping


def grouped_fold_assignment(
    row_to_group: Mapping[str, str], n_folds: int, *, seed: int = 20260620
) -> dict[str, int]:
    """Assign complete groups to deterministic outer folds."""

    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    groups = sorted(set(row_to_group.values()))
    if len(groups) < n_folds:
        raise ValueError("number of distinct groups must be at least n_folds")
    rng = random.Random(seed)
    rng.shuffle(groups)
    group_to_fold = {group: index % n_folds for index, group in enumerate(groups)}
    return {row_id: group_to_fold[group] for row_id, group in row_to_group.items()}


def crossfit_fingerprint(assignments: Mapping[str, int]) -> str:
    payload = "\n".join(f"{row_id}\t{fold}" for row_id, fold in sorted(assignments.items()))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

