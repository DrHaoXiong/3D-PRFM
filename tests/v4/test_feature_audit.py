from __future__ import annotations

from rpfm.domain.v4.baseline_s0 import fit_foldwise_s0
from rpfm.domain.v4.candidate_universe import build_candidate_universe
from rpfm.domain.v4.config import V4Config
from rpfm.domain.v4.evidence_sources import build_evidence_feature_matrix
from rpfm.domain.v4.feature_audit import audit_residual_features
from rpfm.domain.v4.label_registry import build_label_registry
from tests.v4.conftest import synthetic_candidates


def test_feature_audit_marks_artifact_features_not_primary() -> None:
    candidates = synthetic_candidates()
    config = V4Config(n_bootstrap=3, min_feature_nonzero_rate=0.001)
    registry = build_label_registry(config, candidates)
    universe = build_candidate_universe(config, registry, candidates)
    s0 = fit_foldwise_s0(config, registry, universe)
    evidence = build_evidence_feature_matrix(config, universe)
    audit = audit_residual_features(config, registry, evidence, s0.oof_scores)
    artifact = audit.loc[audit.feature_name.eq("coverage_score")]
    assert not artifact.empty
    assert set(artifact.audit_status) == {"ARTIFACT_ONLY"}

