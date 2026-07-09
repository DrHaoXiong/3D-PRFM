from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "workflow" / "scripts" / "run_v2_feasibility_sprint.py"
SPEC = importlib.util.spec_from_file_location("run_v2_feasibility_sprint", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_add_direct_flags_uses_contact_or_abc_support() -> None:
    frame = pd.DataFrame(
        {
            "contact_log1p": [0.0, 0.1, 0.0, 0.0],
            "contact_coverage": [0.0, 0.0, 1.0, 0.0],
            "abc_score": [0.0, 0.0, 0.0, 0.2],
            "contact_supported": [False, False, False, False],
            "abc_supported": [False, False, False, False],
            "pchic_supported": [False, False, False, False],
        }
    )
    observed = module.add_direct_flags(frame).direct_tier.tolist()
    assert observed == [False, True, True, True]


def test_grouped_bootstrap_delta_positive_when_left_ranks_better() -> None:
    frame = pd.DataFrame(
        {
            "query_id": ["q1", "q1", "q2", "q2", "q3", "q3"],
            "label": [1, 0, 1, 0, 1, 0],
            "left": [0.9, 0.1, 0.8, 0.2, 0.7, 0.3],
            "right": [0.1, 0.9, 0.2, 0.8, 0.3, 0.7],
        }
    )
    point, low, high, valid = module.grouped_bootstrap_delta(
        frame,
        left_col="left",
        right_col="right",
        metric="auprc",
        replicates=50,
        random_seed=1,
    )
    assert valid == 50
    assert point > 0
    assert low > 0
    assert high > 0


def test_query_softmax_scores_normalizes_within_query() -> None:
    frame = pd.DataFrame(
        {
            "query_id": ["q1", "q1", "q2"],
            "score": [0.0, np.log(3.0), 4.0],
        }
    )
    probs = module.query_softmax_scores(frame, "score")
    assert np.isclose(probs[:2].sum(), 1.0)
    assert np.isclose(probs[2], 1.0)
    assert probs[1] > probs[0]
