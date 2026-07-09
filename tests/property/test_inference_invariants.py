import math
import unittest

from rpfm.finemap import qc_susie_alpha
from rpfm.inference import ReasonCodes, infer_signal, temperature_softmax


class InferenceInvariantTests(unittest.TestCase):
    def setUp(self):
        self.alpha = qc_susie_alpha(
            "s1",
            {"v1": 0.60, "v2": 0.38, "dropped": 0.02},
            {"v1": True, "v2": True, "dropped": False},
            min_retained_mass=0.95,
        )
        self.scores = {
            "v1": {"G1": 2.0, "G2": 0.5},
            "v2": {"G1": 0.2, "G3": 1.1},
        }
        self.assignability = {"v1": 0.8, "v2": 0.25}

    def test_probability_mass_is_conserved(self):
        result = infer_signal(self.alpha, self.scores, self.assignability)
        self.assertLess(abs(result.total_probability - 1.0), 1e-12)
        self.assertIn("UNASSIGNED", [row.member_id for row in result.credible_set])

    def test_candidate_order_does_not_change_probabilities(self):
        reversed_scores = {
            variant: dict(reversed(list(scores.items()))) for variant, scores in self.scores.items()
        }
        first = infer_signal(self.alpha, self.scores, self.assignability)
        second = infer_signal(self.alpha, reversed_scores, self.assignability)
        first_rows = {(r.variant_id, r.gene_id): r.path_probability for r in first.path_rows}
        second_rows = {(r.variant_id, r.gene_id): r.path_probability for r in second.path_rows}
        self.assertEqual(first_rows.keys(), second_rows.keys())
        for key in first_rows:
            self.assertAlmostEqual(first_rows[key], second_rows[key])

    def test_threshold_changes_calls_not_probabilities(self):
        low = infer_signal(
            self.alpha, self.scores, self.assignability, assignment_threshold=0.2
        )
        high = infer_signal(
            self.alpha, self.scores, self.assignability, assignment_threshold=0.9
        )
        self.assertEqual(
            [row.path_probability for row in low.path_rows],
            [row.path_probability for row in high.path_rows],
        )
        self.assertEqual(low.unassigned_probability, high.unassigned_probability)
        self.assertNotEqual(
            [row.high_confidence_call for row in low.path_rows],
            [row.high_confidence_call for row in high.path_rows],
        )

    def test_no_candidate_forces_unassigned_without_mutating_other_variants(self):
        result = infer_signal(
            self.alpha,
            {"v1": self.scores["v1"]},
            self.assignability,
            reason_codes={"v2": ReasonCodes(missing_coverage=True)},
        )
        v2 = next(row for row in result.unassigned_rows if row.variant_id == "v2")
        self.assertEqual(v2.assignability_prob, 0.0)
        self.assertTrue(v2.reasons.no_candidate_gene)
        self.assertTrue(v2.reasons.missing_coverage)

    def test_temperature_softmax_is_normalized(self):
        result = temperature_softmax({"a": 1000.0, "b": 999.0}, temperature=2.0)
        self.assertTrue(math.isclose(sum(result.values()), 1.0))


if __name__ == "__main__":
    unittest.main()

