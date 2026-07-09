from __future__ import annotations

from rpfm.domain.v4.candidate_universe import build_candidate_universe
from rpfm.domain.v4.config import V4Config
from rpfm.domain.v4.label_registry import build_label_registry
from tests.v4.conftest import synthetic_candidates


def test_candidate_universe_is_reproducible() -> None:
    candidates = synthetic_candidates()
    registry = build_label_registry(V4Config(), candidates)
    first = build_candidate_universe(V4Config(), registry, candidates)
    second = build_candidate_universe(V4Config(), registry, candidates)
    assert first.equals(second)
    assert "distance_window" in first.candidate_source_flags.iloc[0]

