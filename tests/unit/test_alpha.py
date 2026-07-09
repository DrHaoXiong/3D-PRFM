import unittest

from rpfm.errors import SignalQCError
from rpfm.finemap import qc_susie_alpha


class AlphaQCTests(unittest.TestCase):
    def test_retained_mass_and_renormalization(self):
        result = qc_susie_alpha(
            "s1",
            {"v1": 0.50, "v2": 0.30, "v3": 0.20},
            {"v1": True, "v2": True, "v3": False},
            min_retained_mass=0.75,
        )
        self.assertFalse(result.excluded)
        self.assertAlmostEqual(result.retained_mass, 0.80)
        values = {row.variant_id: row.alpha_qc_renorm for row in result.variants}
        self.assertAlmostEqual(values["v1"], 0.625)
        self.assertAlmostEqual(values["v2"], 0.375)
        self.assertIsNone(values["v3"])

    def test_low_retained_mass_excludes_signal(self):
        result = qc_susie_alpha(
            "s1",
            {"v1": 0.50, "v2": 0.30, "v3": 0.20},
            {"v1": True, "v2": True, "v3": False},
            min_retained_mass=0.95,
        )
        self.assertTrue(result.excluded)
        self.assertTrue(all(row.alpha_qc_renorm is None for row in result.variants))

    def test_original_alpha_must_sum_to_one(self):
        with self.assertRaises(SignalQCError):
            qc_susie_alpha("s1", {"v1": 0.4}, {"v1": True})


if __name__ == "__main__":
    unittest.main()

