from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from rpfm.domain.selective import (
    DOMAIN_FEATURES,
    apply_domain_gate,
    coverage_gate,
)
from rpfm.domain.external import require_external_validation_freeze, sha256_file
from rpfm.errors import LeakageError
from rpfm.pilot.phase5 import _phase4b_coverage_gate, _training_unit_provenance


def _query_row() -> dict[str, object]:
    row = {feature: 0.0 for feature in DOMAIN_FEATURES}
    row.update(
        {
            "query_id": "q1",
            "chrom": "1",
            "candidate_count": 2,
            "missingness_fraction": 0.0,
            "assay_quality_mean": 1.0,
            "distance_only_fraction": 0.0,
        }
    )
    return row


def test_coverage_gate_is_deterministic_and_bounded():
    frame = pd.DataFrame(
        [
            _query_row(),
            {**_query_row(), "query_id": "q2", "candidate_count": 0},
            {
                **_query_row(),
                "query_id": "q3",
                "missingness_fraction": 0.2,
                "assay_quality_mean": 0.5,
                "distance_only_fraction": 1.0,
            },
        ]
    )
    values = coverage_gate(frame)
    assert values.tolist() == pytest.approx([1.0, 0.0, 0.1])
    assert np.all((values >= 0.0) & (values <= 1.0))


def test_phase5_uses_the_same_frozen_coverage_gate():
    frame = pd.DataFrame(
        {
            "candidate_count": [2, 0],
            "missingness_fraction": [0.1, 0.0],
            "assay_quality_mean": [0.8, 1.0],
            "distance_only_fraction": [0.5, 0.0],
        }
    )
    assert np.array_equal(_phase4b_coverage_gate(frame), coverage_gate(frame))


def test_phase4b_training_unit_provenance_has_auditable_legacy_fallback():
    assert _training_unit_provenance({"training_unit": "explicit_unit"}) == {
        "model_training_unit": "explicit_unit",
        "model_training_unit_source": "artifact",
    }
    assert _training_unit_provenance({}) == {
        "model_training_unit": "experimentally_assayed_element_gene_pair",
        "model_training_unit_source": "phase4b_artifact_contract_default",
    }


def test_domain_gate_uses_frozen_thresholds_and_no_trait_labels():
    frame = pd.DataFrame([_query_row()])
    artifact = {
        "feature_names": list(DOMAIN_FEATURES),
        "medians": [0.0] * len(DOMAIN_FEATURES),
        "scales": [1.0] * len(DOMAIN_FEATURES),
        "q01": [-1.0] * len(DOMAIN_FEATURES),
        "q99": [1.0] * len(DOMAIN_FEATURES),
        "k": 5,
        "distance_reference": [0.0] * 100,
        "reference_query_count": 100,
    }
    reference_values = {feature: 0.0 for feature in DOMAIN_FEATURES}
    reference_values["assay_quality_mean"] = 1.0
    reference = pd.DataFrame(
        [
            {"query_id": f"r{i}", "chrom": "2", **reference_values}
            for i in range(100)
        ]
    )
    result = apply_domain_gate(frame, artifact, reference)
    assert result.loc[0, "domain_status"] == "IN_DOMAIN"
    assert result.loc[0, "a_domain"] == pytest.approx(1.0)
    assert not any("trait" in column.lower() for column in result.columns)


def test_unassayed_candidates_are_masked_not_negative():
    candidates = pd.DataFrame(
        {
            "label_state": ["assayed_hit", "assayed_nonhit", "masked_unassayed"],
            "label": [1.0, 0.0, np.nan],
        }
    )
    training = candidates[candidates.label_state.ne("masked_unassayed")]
    assert training.label.tolist() == [1.0, 0.0]
    assert candidates.loc[candidates.label_state.eq("masked_unassayed"), "label"].isna().all()


def test_component_product_remains_probability():
    components = np.asarray([[0.2, 0.5, 1.0], [1.0, 1.0, 1.0], [0.0, 0.9, 0.8]])
    combined = components.prod(axis=1)
    assert combined.tolist() == pytest.approx([0.1, 1.0, 0.0])
    assert np.all((combined >= 0.0) & (combined <= 1.0))


def test_external_labels_require_immutable_freeze(tmp_path):
    model = tmp_path / "model.json"
    model.write_text("{}\n", encoding="utf-8")
    manifest = tmp_path / "freeze.json"
    with pytest.raises(LeakageError):
        require_external_validation_freeze(manifest, model)
    manifest.write_text(
        json.dumps(
            {
                "freeze_status": "FROZEN_BEFORE_EXTERNAL_VALIDATION",
                "model_sha256": sha256_file(model),
            }
        ),
        encoding="utf-8",
    )
    require_external_validation_freeze(manifest, model)
    model.write_text('{"changed": true}\n', encoding="utf-8")
    with pytest.raises(LeakageError):
        require_external_validation_freeze(manifest, model)
