from __future__ import annotations

import pandas as pd

from rpfm.domain.encode_re2g import denominator_to_v3_candidates, train_encode_re2g_v3


def _denominator() -> pd.DataFrame:
    rows = []
    for chrom in ("chr1", "chr2", "chr3", "chr4"):
        rows.extend(
            [
                {
                    "split": "training_K562",
                    "dataset": "synthetic",
                    "reference": "synthetic",
                    "cell_type": "K562",
                    "variant_id": f"{chrom}:1000-1500",
                    "element_id": f"{chrom}:1000-1500",
                    "chrom": chrom,
                    "chromStart": 1000,
                    "chromEnd": 1500,
                    "gene_id": f"ENSGPOS{chrom[-1]}",
                    "gene_symbol": f"POS{chrom[-1]}",
                    "chrTSS": chrom,
                    "startTSS": 20_000,
                    "distance_to_tss": 18_750,
                    "abs_distance_to_tss": 18_750,
                    "label": 1,
                    "label_status": "positive",
                    "significant": True,
                    "effect_size": -0.5,
                    "p_value_adjusted": 0.001,
                    "valid_connection": True,
                    "usable_for_training": True,
                    "H3K27ac_peak_overlap": 1,
                    "H3K27ac_RPM": 10.0,
                    "H3K27ac_percentile": 0.9,
                    "DHS_RPM": 8.0,
                    "DHS_percentile": 0.9,
                    "CTCF_peak_overlap": 0,
                    "H3K27me3_peak_overlap": 0,
                    "H3K4me1_peak_overlap": 1,
                    "PowerAtEffectSize10": 1.0,
                    "PowerAtEffectSize15": 1.0,
                    "PowerAtEffectSize20": 1.0,
                    "PowerAtEffectSize25": 1.0,
                    "PowerAtEffectSize50": 1.0,
                    "element_chromatin_category": "H3K27ac high",
                },
                {
                    "split": "training_K562",
                    "dataset": "synthetic",
                    "reference": "synthetic",
                    "cell_type": "K562",
                    "variant_id": f"{chrom}:1000-1500",
                    "element_id": f"{chrom}:1000-1500",
                    "chrom": chrom,
                    "chromStart": 1000,
                    "chromEnd": 1500,
                    "gene_id": f"ENSGNEG{chrom[-1]}",
                    "gene_symbol": f"NEG{chrom[-1]}",
                    "chrTSS": chrom,
                    "startTSS": 5_000,
                    "distance_to_tss": 3_750,
                    "abs_distance_to_tss": 3_750,
                    "label": 0,
                    "label_status": "assayed_nonhit",
                    "significant": False,
                    "effect_size": 0.0,
                    "p_value_adjusted": 0.9,
                    "valid_connection": True,
                    "usable_for_training": True,
                    "H3K27ac_peak_overlap": 0,
                    "H3K27ac_RPM": 0.0,
                    "H3K27ac_percentile": 0.1,
                    "DHS_RPM": 0.1,
                    "DHS_percentile": 0.1,
                    "CTCF_peak_overlap": 0,
                    "H3K27me3_peak_overlap": 0,
                    "H3K4me1_peak_overlap": 0,
                    "PowerAtEffectSize10": 1.0,
                    "PowerAtEffectSize15": 1.0,
                    "PowerAtEffectSize20": 1.0,
                    "PowerAtEffectSize25": 1.0,
                    "PowerAtEffectSize50": 1.0,
                    "element_chromatin_category": "No H3K27ac",
                },
            ]
        )
    return pd.DataFrame(rows)


def test_encode_re2g_candidates_map_labels_and_direct_gate_features() -> None:
    candidates = denominator_to_v3_candidates(_denominator())
    assert candidates.label.sum() == 4
    assert candidates.enhancer_gene_link.sum() == 4
    assert candidates.ABC.isna().all()
    assert {"enhancer_activity_log1p", "coverage_score", "assay_quality"}.issubset(
        candidates.columns
    )


def test_train_encode_re2g_v3_returns_oof_artifact_and_diagnostics() -> None:
    artifact, oof, diagnostics = train_encode_re2g_v3(
        denominator_to_v3_candidates(_denominator()),
        seed=3,
        residual_l2_penalty=0.1,
    )
    assert artifact.model_type == "rpfm_v3_baseline_plus_gated_residual"
    assert diagnostics["fold_count"] == 4
    assert diagnostics["residual_converged"] is True
    no_direct = oof.loc[oof.direct_gate.eq(0.0)]
    assert (no_direct.final_score == no_direct.baseline_score).all()
