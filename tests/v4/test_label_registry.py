from __future__ import annotations

import pytest

from rpfm.domain.v4.config import V4Config
from rpfm.domain.v4.label_registry import build_label_registry, validate_label_registry
from tests.v4.conftest import synthetic_candidates


def test_label_registry_keeps_only_assayed_nonhits_as_negatives() -> None:
    registry = build_label_registry(V4Config(), synthetic_candidates())
    validate_label_registry(registry, allow_missing_as_negative=False)
    negatives = registry.loc[registry.label_value.eq(0)]
    assert set(negatives.label_status) == {"assayed_nonhit"}


def test_ambiguous_negative_is_rejected() -> None:
    registry = build_label_registry(V4Config(), synthetic_candidates())
    registry.loc[0, "label_status"] = "masked_unassayed"
    registry.loc[0, "label_value"] = 0
    with pytest.raises(ValueError, match="non-assayed"):
        validate_label_registry(registry, allow_missing_as_negative=False)

