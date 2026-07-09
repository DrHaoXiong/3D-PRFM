import unittest

from rpfm.baselines import audit_baselines


class BaselineAuditTests(unittest.TestCase):
    def test_overlap_comparator_becomes_mandatory_when_available(self):
        rows = audit_baselines({"gene_coordinates", "l2g_scores"}, {"L2G": 0.72})
        l2g = next(row for row in rows if row["name"] == "L2G")
        self.assertEqual(l2g["status"], "mandatory_on_overlap")
        self.assertEqual(l2g["locus_overlap"], 0.72)


if __name__ == "__main__":
    unittest.main()

