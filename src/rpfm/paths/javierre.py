from __future__ import annotations

import numpy as np
import pandas as pd

from rpfm.errors import SchemaError


JAVIERRE_CONTEXTS = (
    "Mon",
    "Mac0",
    "Mac1",
    "Mac2",
    "Neu",
    "MK",
    "EP",
    "Ery",
    "FoeT",
    "nCD4",
    "tCD4",
    "aCD4",
    "naCD4",
    "nCD8",
    "tCD8",
    "nB",
    "tB",
)

JAVIERRE_COLUMNS = (
    "baitChr",
    "baitStart",
    "baitEnd",
    "baitID",
    "baitName",
    "oeChr",
    "oeStart",
    "oeEnd",
    "oeID",
    "dist",
    *JAVIERRE_CONTEXTS,
    "clusterID",
    "clusterPostProb",
)


def expand_context_gene_links(
    frame: pd.DataFrame,
    *,
    score_threshold: float = 5.0,
) -> pd.DataFrame:
    required = {"baitName", *JAVIERRE_CONTEXTS}
    if missing := required.difference(frame.columns):
        raise SchemaError(f"Javierre table missing columns: {sorted(missing)}")
    values = frame.copy()
    values["pchic_row_id"] = values.index.astype(str)
    long = values.melt(
        id_vars=[column for column in values.columns if column not in JAVIERRE_CONTEXTS],
        value_vars=list(JAVIERRE_CONTEXTS),
        var_name="context_id",
        value_name="pchic_score",
    )
    long["pchic_score"] = pd.to_numeric(long.pchic_score, errors="coerce")
    long = long.loc[long.pchic_score >= score_threshold].copy()
    long["hgnc_symbol"] = long.baitName.fillna("").astype(str).str.split(";")
    long = long.explode("hgnc_symbol", ignore_index=True)
    long["hgnc_symbol"] = long.hgnc_symbol.astype(str).str.strip()
    return long.loc[~long.hgnc_symbol.isin({"", "."})].reset_index(drop=True)


def to_pchic_path_evidence(
    links: pd.DataFrame,
    lifted: pd.DataFrame,
    gene_map: pd.DataFrame,
    *,
    source_checksum: str,
    source_version: str = "Javierre2016_PCHiC_peak_matrix_cutoff5",
) -> pd.DataFrame:
    required = {
        "variant_id_grch38",
        "source_element_key",
        "hgnc_symbol",
        "context_id",
        "pchic_score",
        "promoter_degree_raw",
        "clusterPostProb",
    }
    if missing := required.difference(links.columns):
        raise SchemaError(f"expanded PCHi-C links missing columns: {sorted(missing)}")
    values = links.merge(lifted, on="source_element_key", how="inner", validate="many_to_one")
    values = values.merge(
        gene_map,
        on="hgnc_symbol",
        how="inner",
        validate="many_to_one",
    )
    midpoint = (
        values.element_start_grch38.astype(int) + values.element_end_grch38.astype(int)
    ) // 2
    genomic = midpoint - values.tss.astype(int)
    strand_signed = np.where(values.strand.astype(str) == "+", genomic, -genomic)
    assay_quality = pd.to_numeric(values.clusterPostProb, errors="coerce")
    if assay_quality.isna().any() or ((assay_quality < 0.0) | (assay_quality > 1.0)).any():
        raise SchemaError("clusterPostProb must be finite and within [0,1]")
    output_symbol = (
        values.canonical_hgnc_symbol
        if "canonical_hgnc_symbol" in values
        else values.hgnc_symbol
    )
    return pd.DataFrame(
        {
            "variant_id_grch38": values.variant_id_grch38.astype(str),
            "element_id": (
                "JAVIERRE2016:"
                + values.element_chrom_grch38.astype(str)
                + ":"
                + values.element_start_grch38.astype(str)
                + "-"
                + values.element_end_grch38.astype(str)
            ),
            "element_type": "pchic_other_end",
            "gene_id": values.gene_id.astype(str),
            "hgnc_symbol": output_symbol.astype(str),
            "context_id": values.context_id.astype(str),
            "evidence_source": "pchic",
            "contact_raw": pd.to_numeric(values.pchic_score, errors="raise"),
            "enhancer_activity_raw": np.nan,
            "promoter_activity_raw": np.nan,
            "abc_score_baseline": np.nan,
            "distance_genomic_signed_bp": genomic,
            "distance_strand_signed_bp": strand_signed,
            "distance_abs_bp": np.abs(genomic),
            "promoter_degree_raw": pd.to_numeric(
                values.promoter_degree_raw, errors="raise"
            ),
            "coverage_binary": True,
            "coverage_score": 1.0,
            "assay_quality": assay_quality.astype(float),
            "mapping_confidence": 1.0,
            "source_build": "GRCh38",
            "source_version": source_version,
            "source_checksum": source_checksum,
        }
    )
