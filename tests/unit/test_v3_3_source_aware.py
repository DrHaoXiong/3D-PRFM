from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rpfm.domain.v3_3 import (
    V33SourceAwareConfig,
    _source_group_manifest,
    run_v3_3_source_aware_contact_gating,
)


def _synthetic_v3_1_root(root: Path) -> Path:
    rows = []
    for split in ("training_K562", "heldout_5_cell_types"):
        for query in range(12):
            variant = f"{split}:q{query}"
            for candidate in range(4):
                label = int(candidate == 0)
                distance = 50_000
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
                        "abc_missing": 1.0,
                        "abc_score": 0.0,
                        "promoter_proximal": 0.0,
                        "contact_log1p": 0.0,
                        "pchic_score": 0.0,
                        "hic_score": 0.0,
                        "hichip_score": 0.0,
                        "ccre_gene_link": 0.0,
                        "enhancer_gene_link": 0.0,
                        "enhancer_activity_log1p": 0.0,
                        "promoter_activity_log1p": 0.0,
                        "contact_relative_rank": 0.0,
                        "activity_relative_rank": 0.0,
                        "baseline_calibrated_score": 0.0,
                        "final_score": float(label),
                    }
                )
    frame = pd.DataFrame(rows)
    root.mkdir(parents=True)
    frame.to_parquet(root / "encode_re2g_v3_1_candidates.parquet", index=False)
    model_dir = root / "models" / "contact_context_primary"
    model_dir.mkdir(parents=True)
    frame.loc[frame.split.eq("training_K562")].to_parquet(model_dir / "oof_scores.parquet", index=False)
    frame.loc[frame.split.eq("heldout_5_cell_types")].to_parquet(
        model_dir / "heldout_scores.parquet",
        index=False,
    )
    return root


def _synthetic_contacts(scores_root: Path, path: Path) -> Path:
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
                    "resource_id": "SYNTHETIC_A",
                    "assay": "intact Hi-C",
                    "target": "untargeted",
                    "assembly": "GRCh38",
                    "attach_policy": "element_anchor_to_gene_promoter_anchor",
                    "loop_count": 1,
                    "loop_score_sum": 10.0 if int(row.label) == 1 else 1.0,
                    "loop_score_max": 10.0 if int(row.label) == 1 else 1.0,
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_parquet(path, index=False)
    return path


def test_source_manifest_does_not_make_individual_resources_primary() -> None:
    contacts = pd.DataFrame(
        [
            {
                "resource_id": "R1",
                "assay": "intact Hi-C",
                "target": "untargeted",
            },
            {
                "resource_id": "R2",
                "assay": "intact Hi-C",
                "target": "untargeted",
            },
        ]
    )

    manifest = _source_group_manifest(contacts, V33SourceAwareConfig())

    resource_rows = manifest.loc[manifest.source_gate_level.eq("individual_resource_support")]
    assert not resource_rows.pre_registered_primary_eligible.any()
    assay_rows = manifest.loc[manifest.source_gate_level.eq("assay_target_group")]
    assert assay_rows.pre_registered_primary_eligible.all()


def test_v3_3_selects_assay_target_group_and_writes_selected_pairs(tmp_path) -> None:
    v3_1 = _synthetic_v3_1_root(tmp_path / "v3_1")
    contact_path = _synthetic_contacts(v3_1, tmp_path / "contacts.parquet")
    output = tmp_path / "v3_3"

    decision = run_v3_3_source_aware_contact_gating(
        V33SourceAwareConfig(
            output_dir=output,
            v3_1_root=v3_1,
            primary_contact_pairs=contact_path,
            audit_mode="quick",
            min_source_supported_positives=1,
            min_source_supported_nonhits=1,
            min_source_nonzero_rate=0.01,
            min_conditional_delta_auprc=0.0,
            max_brier_delta=1.0,
            max_log_loss_delta=1.0,
        )
    )

    assert decision["decision"] == "PARTIAL_GO_SOURCE_AWARE_CONTACT_GATE_READY"
    assert decision["selected_primary_source_groups"] == ["assay_target:intact Hi-C|untargeted"]
    selected = pd.read_parquet(output / "v3_3_selected_primary_contact_pairs.parquet")
    assert not selected.empty
    audit = pd.read_csv(output / "v3_3_source_gate_audit.tsv", sep="\t")
    resource = audit.loc[audit.source_gate_level.eq("individual_resource_support")]
    assert set(resource.primary_gate_status) == {"NOT_PRIMARY_ELIGIBLE"}
