import pandas as pd

from rpfm.paths import (
    JAVIERRE_CONTEXTS,
    expand_context_gene_links,
    extend_symbol_map_with_hgnc,
    to_pchic_path_evidence,
)


def test_javierre_context_threshold_and_bait_gene_expansion() -> None:
    row = {context: 0.0 for context in JAVIERRE_CONTEXTS}
    row.update({"baitName": "GENE1;GENE2", "Mon": 5.0, "Mac0": 4.999})
    result = expand_context_gene_links(pd.DataFrame([row]))
    assert set(result.hgnc_symbol) == {"GENE1", "GENE2"}
    assert set(result.context_id) == {"Mon"}
    assert set(result.pchic_score) == {5.0}


def test_javierre_path_evidence_preserves_contact_and_quality() -> None:
    links = pd.DataFrame(
        [
            {
                "variant_id_grch38": "1:151:A:G",
                "source_element_key": "1:100-200",
                "hgnc_symbol": "GENE1",
                "context_id": "Mon",
                "pchic_score": 7.5,
                "promoter_degree_raw": 4,
                "clusterPostProb": 0.97,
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
                "strand": "-",
            }
        ]
    )
    result = to_pchic_path_evidence(
        links,
        lifted,
        genes,
        source_checksum="checksum",
    )
    row = result.iloc[0]
    assert row.contact_raw == 7.5
    assert row.assay_quality == 0.97
    assert row.distance_genomic_signed_bp == -130
    assert row.distance_strand_signed_bp == 130
    assert row.evidence_source == "pchic"


def test_hgnc_alias_mapping_requires_unique_gene_target() -> None:
    genes = pd.DataFrame(
        [
            {
                "hgnc_symbol": "GENE1",
                "gene_id": "ENSG00000000001",
                "promoter_id": "p1",
                "chrom": "1",
                "tss": 100,
                "strand": "+",
            },
            {
                "hgnc_symbol": "GENE2",
                "gene_id": "ENSG00000000002",
                "promoter_id": "p2",
                "chrom": "1",
                "tss": 200,
                "strand": "-",
            },
        ]
    )
    hgnc = pd.DataFrame(
        [
            {
                "symbol": "GENE1",
                "alias_symbol": "OLD1|SHARED",
                "prev_symbol": pd.NA,
                "ensembl_gene_id": "ENSG00000000001",
                "status": "Approved",
            },
            {
                "symbol": "GENE2",
                "alias_symbol": "SHARED",
                "prev_symbol": "OLD2",
                "ensembl_gene_id": "ENSG00000000002",
                "status": "Approved",
            },
        ]
    )
    result, ambiguous = extend_symbol_map_with_hgnc(genes, hgnc)
    old1 = result.loc[result.hgnc_symbol == "OLD1"].iloc[0]
    assert old1.gene_id == "ENSG00000000001"
    assert old1.canonical_hgnc_symbol == "GENE1"
    assert "SHARED" not in set(result.hgnc_symbol)
    assert ambiguous == {"SHARED"}
