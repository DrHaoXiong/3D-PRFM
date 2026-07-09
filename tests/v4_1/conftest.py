from __future__ import annotations

import pandas as pd


def pair_frame() -> pd.DataFrame:
    rows = []
    for q in range(4):
        for g in range(2):
            rows.append(
                {
                    "pair_id": f"q{q}|g{g}",
                    "query_id": f"q{q}",
                    "variant_id": f"v{q}",
                    "element_id": f"chr1:{10000 + q * 1000}-{10100 + q * 1000}",
                    "gene_id": f"g{g}",
                    "gene_symbol": f"G{g}",
                    "dataset_id": "synthetic",
                    "cell_context": "K562",
                    "label_status": "positive" if g == 0 and q < 2 else "assayed_nonhit",
                    "label_value": 1 if g == 0 and q < 2 else 0,
                    "assayed_status": "assayed",
                    "distance_to_tss": 20_000 + g * 10_000,
                    "distance_rank": g + 1,
                    "nearest_tss_flag": g == 0,
                    "promoter_proximal_flag": False,
                    "is_distal": True,
                    "is_promoter_proximal": False,
                    "candidate_gene_count": 2,
                    "abc_available": g == 0,
                    "abc_score": 0.5 if g == 0 else 0.0,
                    "abc_rank": g + 1,
                    "re2g_available": False,
                    "re2g_score": 0.0,
                    "contact_available": g == 0,
                    "variant_effect_available": False,
                    "variant_effect_score": 0.0,
                    "ccre_gene_link": 1.0,
                    "enhancer_gene_link": 1.0,
                    "enhancer_activity_log1p": 1.0,
                    "coverage_score": 1.0,
                    "assay_depth": 1.0,
                    "promoter_degree": 1.0,
                }
            )
    return pd.DataFrame(rows)
