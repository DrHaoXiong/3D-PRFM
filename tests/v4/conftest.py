from __future__ import annotations

import pandas as pd


def synthetic_candidates() -> pd.DataFrame:
    rows = []
    for query in range(12):
        for gene in range(3):
            label = int(gene == 0 and query % 2 == 0)
            rows.append(
                {
                    "split": "training" if query < 8 else "heldout",
                    "dataset": "synthetic",
                    "cell_type": "K562",
                    "variant_id": f"v{query}",
                    "element_id": f"e{query}",
                    "chrom": "chr1" if query < 6 else "chr2",
                    "chromStart": query * 1000,
                    "chromEnd": query * 1000 + 100,
                    "gene_id": f"ENSG{gene}",
                    "gene_symbol": f"G{gene}",
                    "label": label,
                    "label_status": "positive" if label else "assayed_nonhit",
                    "abs_distance_to_tss": 20_000 + gene * 10_000,
                    "distance_to_tss": 20_000 + gene * 10_000,
                    "distance_rank": gene + 1,
                    "nearest_tss": int(gene == 0),
                    "promoter_proximal": 0,
                    "abc_missing": 0,
                    "abc_score": 0.7 if gene == 0 else 0.1,
                    "abc_rank": gene + 1,
                    "contact_log1p": 1.0 if gene == 0 else 0.0,
                    "candidate_count": 3,
                    "ccre_gene_link": 1.0 if gene == 0 else 0.0,
                    "enhancer_gene_link": 1.0 if gene == 0 else 0.0,
                    "enhancer_activity_log1p": 1.0 if gene == 0 else 0.2,
                }
            )
    return pd.DataFrame(rows)

