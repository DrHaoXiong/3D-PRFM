from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT = Path(__file__).parents[1] / "workflow" / "scripts" / "run_failure_attribution_report.py"
SPEC = importlib.util.spec_from_file_location("failure_attribution", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_vectorized_gene_scores_use_logsumexp():
    paths = pd.DataFrame(
        {
            "variant_id_grch38": ["v1", "v1", "v1", "v2"],
            "gene_id": ["g1", "g1", "g2", "g1"],
            "log_weighted_score": [0.0, np.log(2.0), -1.0, 4.0],
        }
    )
    scores = MODULE.gene_scores(paths)
    assert scores["v1"]["g1"] == pytest.approx(np.log(3.0))
    assert scores["v1"]["g2"] == pytest.approx(-1.0)
    assert scores["v2"]["g1"] == pytest.approx(4.0)


def test_label_summary_reconstructs_pair_completeness_when_query_field_absent():
    pairs = pd.DataFrame(
        {
            "query_id": ["q1", "q1", "q1"],
            "gene_id": ["g1", "g2", "g3"],
            "label": [1.0, 0.0, np.nan],
            "gene_score": [3.0, 2.0, 1.0],
        }
    )
    summary = MODULE.query_label_summary("test", pairs, 1, 1)
    assert summary["assay_completeness_median"] == pytest.approx(2 / 3)
    assert summary["masked_unassayed_count"] == 1
    assert summary["top2_candidates_assayed_fraction"] == 1.0
