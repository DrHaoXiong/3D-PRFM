import pandas as pd

from rpfm.paths import canonical_symbol_map, expand_variant_overlaps, to_path_evidence


def test_nasser_overlap_uses_bed_half_open_coordinates() -> None:
    observations = pd.DataFrame(
        [{"chr": "chr1", "start": 100, "end": 101, "TargetGene": "GENE1"}]
    )
    variants = pd.DataFrame(
        [
            {"variant_id_grch38": "1:201:A:G", "b37_chrom": "1", "b37_pos": 101},
            {"variant_id_grch38": "1:202:C:T", "b37_chrom": "1", "b37_pos": 102},
        ]
    )
    result = expand_variant_overlaps(observations, variants)
    assert result.variant_id_grch38.tolist() == ["1:201:A:G"]


def test_ambiguous_gencode_symbols_are_excluded() -> None:
    promoters = pd.DataFrame(
        [
            {
                "gene_id": "ENSG00000000001",
                "hgnc_symbol": "UNIQUE",
                "promoter_id": "p1",
                "chrom": "1",
                "tss": 100,
                "strand": "+",
            },
            {
                "gene_id": "ENSG00000000002",
                "hgnc_symbol": "AMBIG",
                "promoter_id": "p2",
                "chrom": "1",
                "tss": 200,
                "strand": "+",
            },
            {
                "gene_id": "ENSG00000000003",
                "hgnc_symbol": "AMBIG",
                "promoter_id": "p3",
                "chrom": "1",
                "tss": 300,
                "strand": "-",
            },
        ]
    )
    mapping, ambiguous = canonical_symbol_map(promoters)
    assert mapping.hgnc_symbol.tolist() == ["UNIQUE"]
    assert ambiguous == {"AMBIG"}


def test_nasser_evidence_preserves_decomposed_features() -> None:
    matches = pd.DataFrame(
        [
            {
                "source_element_key": "1:100-200",
                "variant_id_grch38": "1:151:A:G",
                "TargetGene": "GENE1",
                "CellType": "cell",
                "isSelfPromoter": False,
                "hic_contact_pl_scaled_adj": 0.25,
                "activity_base": 2.0,
                "TargetGenePromoterActivityQuantile": 0.75,
                "ABC.Score": 0.1,
                "promoter_degree_raw": 4.0,
            }
        ]
    )
    lifted = pd.DataFrame(
        [
            {
                "source_element_key": "1:100-200",
                "element_chrom_grch38": "1",
                "element_start_grch38": 120,
                "element_end_grch38": 220,
                "element_liftover_strand": "+",
            }
        ]
    )
    genes = pd.DataFrame(
        [
            {
                "hgnc_symbol": "GENE1",
                "gene_id": "ENSG00000000001",
                "promoter_id": "p1",
                "chrom": "1",
                "tss": 300,
                "strand": "+",
            }
        ]
    )
    result = to_path_evidence(matches, lifted, genes, source_checksum="abc123")
    row = result.iloc[0]
    assert row.contact_raw == 0.25
    assert row.enhancer_activity_raw == 2.0
    assert row.promoter_activity_raw == 0.75
    assert row.abc_score_baseline == 0.1
    assert row.distance_genomic_signed_bp == -130
    assert row.source_build == "GRCh38"
    assert row.evidence_source == "contact"
