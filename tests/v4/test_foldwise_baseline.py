from __future__ import annotations

from rpfm.domain.v4.baseline_s0 import fit_foldwise_s0
from rpfm.domain.v4.candidate_universe import build_candidate_universe
from rpfm.domain.v4.config import V4Config
from rpfm.domain.v4.label_registry import build_label_registry
from tests.v4.conftest import synthetic_candidates


def test_foldwise_s0_generation() -> None:
    candidates = synthetic_candidates()
    registry = build_label_registry(V4Config(), candidates)
    universe = build_candidate_universe(V4Config(), registry, candidates)
    result = fit_foldwise_s0(V4Config(), registry, universe)
    assert not result.oof_scores.empty
    assert "s0_score" in result.oof_scores.columns
    assert not result.split_registry.empty

