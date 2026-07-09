from __future__ import annotations

import pandas as pd

from rpfm.domain.v4.label_registry import validate_label_registry


def test_no_missing_as_negative() -> None:
    registry = pd.DataFrame(
        {
            "label_status": ["masked_unassayed", "positive", "assayed_nonhit"],
            "label_value": [pd.NA, 1, 0],
            "assayed_status": ["not_assayed", "assayed", "assayed"],
        }
    )
    validate_label_registry(registry, allow_missing_as_negative=False)

