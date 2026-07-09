from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rpfm.domain.v3_3b import (
    V33BFeasibilityConfig,
    _resolve_config,
    run_v3_3b_intact_hic_residual_feasibility,
)


def _synthetic_v3_1_root(root: Path) -> Path:
    rows = []
    for split in ("training_K562", "heldout_5_cell_types"):
        for query in range(16):
            variant = f"{split}:q{query}"
            for candidate in range(4):
                label = int(candidate == 0)
                distance = 20_000 + candidate * 50_000
                rows.append(
                    {
                        "split": split,
                        "dataset": "synthetic",
                        "cell_type": "K562",
                        "variant_id": variant,
                        "query_id": variant,
                        "element_id": variant,
                        "chrom": "chr1",
                        "gene_id": f"ENSG{candidate}",
                        "gene_symbol": f"G{candidate}",
                        "label": label,
                        "label_status": "positive" if label else "assayed_nonhit",
                        "abs_distance_to_tss": distance,
                        "distance_log1p_abs": np.log1p(distance),
                        "distance_bin": "20-100kb",
                        "is_distal": True,
                        "abc_missing": 1.0,
                        "abc_score": 0.0,
                        "promoter_proximal": 0.0,
                        "baseline_calibrated_score": -0.5 if label else -1.0,
                    }
                )
    frame = pd.DataFrame(rows)
    root.mkdir(parents=True)
    frame.to_parquet(root / "encode_re2g_v3_1_candidates.parquet", index=False)
    model_dir = root / "models" / "contact_context_primary"
    model_dir.mkdir(parents=True)
    frame.loc[frame.split.eq("training_K562")].to_parquet(
        model_dir / "oof_scores.parquet",
        index=False,
    )
    frame.loc[frame.split.eq("heldout_5_cell_types")].to_parquet(
        model_dir / "heldout_scores.parquet",
        index=False,
    )
    return root


def _synthetic_selected_contacts(scores_root: Path, path: Path) -> Path:
    scores = pd.read_parquet(scores_root / "encode_re2g_v3_1_candidates.parquet")
    rows = []
    for row in scores.itertuples(index=False):
        if int(row.label) == 1 or str(row.gene_id).endswith("1"):
            rows.append(
                {
                    "variant_id": row.variant_id,
                    "element_id": row.element_id,
                    "gene_id": row.gene_id,
                    "gene_symbol": row.gene_symbol,
                    "query_id": row.query_id,
                    "context_id": "K562",
                    "label_status": row.label_status,
                    "label": int(row.label),
                    "resource_id": "SYNTHETIC_INTact_HIC",
                    "assay": "intact Hi-C",
                    "target": "untargeted",
                    "assembly": "GRCh38",
                    "attach_policy": "element_anchor_to_gene_promoter_anchor",
                    "loop_count": 1,
                    "loop_score_sum": 8.0 if int(row.label) == 1 else 1.0,
                    "loop_score_max": 8.0 if int(row.label) == 1 else 1.0,
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_parquet(path, index=False)
    return path


def test_resolve_config_applies_quick_preset(tmp_path) -> None:
    config = _resolve_config(
        V33BFeasibilityConfig(
            output_dir=tmp_path / "out",
            audit_mode="quick",
            bootstrap_replicates=999,
            null_replicates=999,
        )
    )

    assert config.bootstrap_replicates == 5
    assert config.null_replicates == 3


def test_v3_3b_writes_outputs_and_preserves_no_contact_baseline(tmp_path) -> None:
    v3_1 = _synthetic_v3_1_root(tmp_path / "v3_1")
    contact_path = _synthetic_selected_contacts(v3_1, tmp_path / "selected_contacts.parquet")
    output = tmp_path / "v3_3b"

    decision = run_v3_3b_intact_hic_residual_feasibility(
        V33BFeasibilityConfig(
            output_dir=output,
            v3_1_root=v3_1,
            selected_contact_pairs=contact_path,
            audit_mode="quick",
            min_primary_positive_count=1,
            min_primary_nonhit_count=1,
            max_log_loss_delta=1.0,
            max_brier_delta=1.0,
            min_practical_delta_auprc=0.0,
        )
    )

    assert decision["decision"] in {
        "GO_V3_3B_FEASIBILITY",
        "PARTIAL_GO_POSITIVE_BUT_NOT_CLAIMABLE",
        "NO_GO_V3_3B",
    }
    assert decision["no_contact_rows_exact_baseline"] is True
    assert (output / "v3_3b_decision.json").exists()
    assert (output / "v3_3b_metric_by_stratum.tsv").exists()
    assert (output / "v3_3b_freeze_manifest.json").exists()

    scored = pd.read_parquet(output / "v3_3b_scored_pairs.parquet")
    no_contact = scored.loc[scored.selected_contact_gate.eq(0.0)]
    assert np.allclose(
        no_contact.baseline_calibrated_score,
        no_contact.v3_3b_final_score,
        atol=0.0,
    )
