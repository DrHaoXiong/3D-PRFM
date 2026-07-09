import math

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rpfm.contracts import TABLE_CONTRACTS
from rpfm.paths import build_paths, write_path_build


def test_build_paths_preserves_raw_sources_and_unique_aggregates():
    variants = pd.DataFrame({"variant_id_grch38": ["1:100:A:G", "1:500:C:T"]})
    evidence = pd.DataFrame(
        [
            {
                "variant_id_grch38": "1:100:A:G",
                "element_id": "ABC:E1",
                "element_type": "enhancer",
                "gene_id": "ENSG00000000001.5",
                "context_id": "blood",
                "evidence_source": "abc",
                "contact_raw": 3.0,
                "coverage_score": 1.0,
                "assay_quality": 0.8,
                "mapping_confidence": 1.0,
                "source_build": "GRCh38",
                "source_version": "test",
                "source_checksum": "abc",
            },
            {
                "variant_id_grch38": "1:100:A:G",
                "element_id": "ABC:E1",
                "element_type": "enhancer",
                "gene_id": "ENSG00000000001.5",
                "context_id": "blood",
                "evidence_source": "contact",
                "contact_raw": 4.0,
                "coverage_score": 1.0,
                "assay_quality": 0.9,
                "mapping_confidence": 1.0,
                "source_build": "GRCh38",
                "source_version": "test",
                "source_checksum": "contact",
            },
        ]
    )
    promoters = pd.DataFrame(
        {
            "chrom": ["1"],
            "tss": [150],
            "strand": ["-"],
            "gene_id": ["ENSG00000000002.1"],
            "promoter_id": ["GENCODE:P2"],
            "hgnc_symbol": ["GENE2"],
        }
    )
    result = build_paths(variants, [evidence], promoters=promoters, window_bp=1000)
    assert len(result.raw_evidence) == 4
    keys = [
        (row["variant_id_grch38"], row["element_id"], row["gene_id"], row["context_id"])
        for row in result.features
    ]
    assert len(keys) == len(set(keys))
    abc = next(row for row in result.features if row["element_id"] == "ABC:E1")
    assert abc["gene_id"] == "ENSG00000000001"
    assert math.isclose(abc["contact_log1p"], math.log1p(4.0))
    assert abc["evidence_sources"] == ["abc", "contact"]


def test_path_features_parquet_has_stable_column_order_and_distance_types(tmp_path):
    variants = pd.DataFrame({"variant_id_grch38": ["1:100:A:G"]})
    evidence = pd.DataFrame(
        [
            {
                "variant_id_grch38": "1:100:A:G",
                "element_id": "ABC:E1",
                "element_type": "enhancer",
                "gene_id": "ENSG00000000001",
                "context_id": "blood",
                "evidence_source": "abc",
                "distance_genomic_signed_bp": -50,
                "distance_strand_signed_bp": 50,
                "distance_abs_bp": 50,
                "source_build": "GRCh38",
            }
        ]
    )
    result = build_paths(variants, [evidence])
    write_path_build(result, tmp_path)
    raw_schema = pq.read_schema(tmp_path / "path_evidence_raw.parquet")
    assert raw_schema.names == list(TABLE_CONTRACTS["path_evidence_raw"])
    schema = pq.read_schema(tmp_path / "path_features.parquet")
    assert schema.names == list(TABLE_CONTRACTS["path_features"])
    for column in (
        "distance_genomic_signed_bp",
        "distance_strand_signed_bp",
        "distance_abs_bp",
    ):
        assert schema.field(column).type == pa.float64()
