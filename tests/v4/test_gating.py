from __future__ import annotations

from rpfm.domain.v4.candidate_universe import build_candidate_universe
from rpfm.domain.v4.config import V4Config
from rpfm.domain.v4.evidence_sources import build_evidence_feature_matrix
from rpfm.domain.v4.gating import build_stratum_registry, compute_identifiability_gates
from rpfm.domain.v4.label_registry import build_label_registry
from tests.v4.conftest import synthetic_candidates


def test_identifiability_gates_return_expected_keys() -> None:
    config = V4Config(min_primary_positive_count=1, min_primary_nonhit_count=1, min_primary_query_count=1)
    candidates = synthetic_candidates()
    registry = build_label_registry(config, candidates)
    universe = build_candidate_universe(config, registry, candidates)
    evidence = build_evidence_feature_matrix(config, universe)
    strata = build_stratum_registry(config, registry, universe, evidence)
    gates = compute_identifiability_gates(config, registry, universe, evidence, feature_audit=strata.iloc[0:0], stratum_registry=strata)
    assert "denominator_gate" in gates
    assert "abc_overlap_gate" in gates

