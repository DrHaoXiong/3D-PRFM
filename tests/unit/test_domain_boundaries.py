import unittest

from rpfm.ingest import (
    is_palindromic,
    normalize_chromosome,
    orient_alleles_to_reference,
    orient_declared_ref_alt,
    reverse_complement,
)
from rpfm.loci import Locus
from rpfm.paths import build_candidate_gene_set
from rpfm.reporting import TraitTier, trait_tier


class DomainBoundaryTests(unittest.TestCase):
    def test_harmonization_primitives(self):
        self.assertEqual(normalize_chromosome("chr1"), "1")
        self.assertTrue(is_palindromic("A", "T"))
        self.assertEqual(reverse_complement("ACG"), "CGT")

    def test_alleles_are_oriented_to_reference_without_changing_effect_semantics(self):
        direct = orient_alleles_to_reference("G", "A", "G", "G")
        self.assertEqual(direct, ("G", "A", "G", "A", False, False))

        reverse = orient_alleles_to_reference("C", "T", "G", "G")
        self.assertEqual(reverse, ("G", "A", "G", "A", False, True))

    def test_reference_mismatch_is_explicit(self):
        self.assertIsNone(orient_alleles_to_reference("AT", "A", "CC", "C"))

    def test_declared_ref_resolves_ambiguous_indel_prefix(self):
        oriented = orient_declared_ref_alt("C", "CA", "CA", "C", "CA")
        self.assertEqual(oriented, ("CA", "C", "C", "CA", True, False))

    def test_locus_preserves_ordered_unique_variants(self):
        locus = Locus("l1", "chr2", 10, 20, ("v2", "v1"))
        self.assertEqual(locus.chrom, "2")
        self.assertEqual(locus.variant_ids, ("v2", "v1"))

    def test_candidate_gene_set_records_sources(self):
        candidates = build_candidate_gene_set(
            "v1", contact_genes=["G1"], abc_genes=["G1", "G2"], window_genes=["G3"]
        )
        self.assertEqual(candidates.genes, ("G1", "G2", "G3"))
        self.assertEqual(candidates.sources_by_gene["G1"], ("contact", "abc"))

    def test_trait_tiers_are_claim_safe(self):
        self.assertEqual(trait_tier("ibd"), TraitTier.TIER_1B)
        self.assertEqual(trait_tier("schizophrenia"), TraitTier.TIER_3)


if __name__ == "__main__":
    unittest.main()
