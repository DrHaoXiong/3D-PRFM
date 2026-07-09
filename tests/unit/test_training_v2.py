import pandas as pd

from rpfm.learning import TrainingConfig, train_element_first


def test_element_first_training_emits_oof_lineage_and_identifiability_status():
    rows = []
    for chrom in range(1, 11):
        for query_index in range(4):
            query = f"q{chrom}_{query_index}"
            assignable = query_index % 2 == 0
            for gene_index in range(2):
                label = int(assignable and gene_index == 0)
                rows.append(
                    {
                        "row_id": f"{query}_g{gene_index}",
                        "query_id": query,
                        "chrom": str(chrom),
                        "batch": f"b{chrom % 2}",
                        "gene_id": f"ENSG{chrom:02d}{gene_index:09d}",
                        "label": label,
                        "assay_completeness": 1.0,
                        "coverage": 1.0,
                        "missingness": 0.0,
                        "assay_quality": 1.0,
                        "contact": 2.0 if label else float(gene_index) * 0.1,
                        "distance": float(gene_index),
                    }
                )
    result = train_element_first(
        pd.DataFrame(rows),
        ["contact", "distance"],
        config=TrainingConfig(
            outer_folds=4,
            min_calibration_class_count=2,
            min_temperature_queries=2,
        ),
    )
    assert result.artifact.training_unit == "experimentally_assayed_element_gene_pair"
    assert result.artifact.development_fold_fingerprint
    assert all(row["generated_out_of_fold"] for row in result.oof_assignability_rows)
    expected = pd.DataFrame(rows).groupby("query_id").label.max().to_dict()
    assert all(
        row["label_assignable"] == expected[row["row_id"]]
        for row in result.oof_assignability_rows
    )
    assert {row["split"] for row in result.split_assignments} == {
        "development",
        "calibration",
    }
    assert result.diagnostics["gasperini_used"] is False
