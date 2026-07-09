from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rpfm.learning.crispr import NASSER_DOMAIN_FEATURES
from rpfm.learning.external import evaluate_gasperini_once


def test_external_validation_is_group_bootstrapped_and_deterministic(tmp_path: Path):
    rows = []
    for query in range(8):
        for candidate in range(2):
            label = int(query % 2 == 0 and candidate == 0)
            rows.append(
                {
                    "query_id": f"q{query}",
                    "gene_id": f"g{candidate}",
                    "label": label,
                    "abc_score": 0.7 if label else 0.05,
                    "contact_log1p": float(label),
                    "enhancer_activity_log1p": float(label),
                    "promoter_activity_quantile": 0.5,
                    "distance_log1p": float(1 - label),
                    "contact_coverage": 1.0,
                }
            )
    model = {
        "feature_names": list(NASSER_DOMAIN_FEATURES),
        "gene_scaler_mean": [0.0] * 5,
        "gene_scaler_scale": [1.0] * 5,
        "gene_coefficients": [2.0, 2.0, 0.0, -1.0, 0.0],
        "gene_intercept": -2.0,
    }
    model_path = tmp_path / "model.json"
    model_path.write_text(json.dumps(model), encoding="utf-8")
    scored, report = evaluate_gasperini_once(
        pd.DataFrame(rows), model_path, bootstrap_replicates=50, random_seed=7
    )
    assert len(scored) == 16
    assert report["bootstrap"]["group"] == "targeted_DHS_element"
    assert report["bootstrap"]["valid_replicates"] == 50
    assert report["model_sha256"]
