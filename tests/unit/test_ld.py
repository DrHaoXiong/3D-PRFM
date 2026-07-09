import unittest

from rpfm.qc import align_alleles_to_ld, audit_ld_matrix


class LDQCTests(unittest.TestCase):
    def test_valid_ld_matrix_passes(self):
        report = audit_ld_matrix(
            [[1.0, 0.2], [0.2, 1.0]],
            gwas_variant_count=100,
            matched_variant_count=98,
            gwas_allele_frequencies=[0.2, 0.4],
            ld_allele_frequencies=[0.21, 0.38],
        )
        self.assertTrue(report.passed)

    def test_non_psd_matrix_fails(self):
        report = audit_ld_matrix([[1.0, 1.2], [1.2, 1.0]])
        self.assertFalse(report.passed)
        self.assertIn("ld_not_psd", report.failures)
        self.assertIn("ld_severely_non_psd", report.failures)

    def test_palindromic_alignment_requires_frequency_separation(self):
        resolved = align_alleles_to_ld("A", "T", 0.2, "T", "A", 0.19)
        self.assertTrue(resolved.passed)
        self.assertEqual(resolved.status, "palindromic_resolved")

        ambiguous = align_alleles_to_ld("A", "T", 0.49, "T", "A", 0.50)
        self.assertFalse(ambiguous.passed)
        self.assertEqual(ambiguous.status, "palindromic_ambiguous")

    def test_frequency_mismatch_is_not_silently_flipped(self):
        result = align_alleles_to_ld("G", "A", 0.8, "A", "G", 0.2)
        self.assertFalse(result.passed)
        self.assertEqual(result.status, "allele_frequency_mismatch")

    def test_z_ld_inconsistency_is_reported(self):
        report = audit_ld_matrix(
            [[1.0, 0.0], [0.0, 1.0]],
            z_scores=[5.5, 0.0],
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.z_ld_outlier_count, 1)
        self.assertIn("z_ld_inconsistency", report.failures)


if __name__ == "__main__":
    unittest.main()
