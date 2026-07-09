import unittest

from rpfm.errors import LeakageError
from rpfm.learning import (
    GeneRankingSummary,
    grouped_fold_assignment,
    summarize_gene_scores,
    validate_assignability_training_rows,
)


class TrainingSafetyTests(unittest.TestCase):
    def test_assignability_rejects_in_fold_summaries(self):
        row = GeneRankingSummary(
            row_id="row1",
            outer_fold=0,
            generated_out_of_fold=False,
            max_gene_score=1.0,
            top1_top2_gap=0.2,
            entropy=0.5,
            top_gene_probability=0.7,
            candidate_count=2,
            coverage=1.0,
            missingness=0.0,
            label_assignable=1,
        )
        with self.assertRaises(LeakageError):
            validate_assignability_training_rows([row])

    def test_groups_never_split_across_folds(self):
        assignments = grouped_fold_assignment(
            {"r1": "g1", "r2": "g1", "r3": "g2", "r4": "g3"}, 2
        )
        self.assertEqual(assignments["r1"], assignments["r2"])

    def test_gene_summaries_have_required_assignability_features(self):
        summary = summarize_gene_scores({"G1": 2.0, "G2": 0.5})
        self.assertEqual(summary["candidate_count"], 2)
        self.assertGreater(summary["top1_top2_gap"], 0.0)
        self.assertGreater(summary["top_gene_probability"], 0.5)


if __name__ == "__main__":
    unittest.main()

