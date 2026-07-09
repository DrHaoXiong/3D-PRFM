from __future__ import annotations

from collections import defaultdict

import pandas as pd

from rpfm.errors import SchemaError


def extend_symbol_map_with_hgnc(
    gene_map: pd.DataFrame,
    hgnc: pd.DataFrame,
) -> tuple[pd.DataFrame, set[str]]:
    required_map = {"hgnc_symbol", "gene_id", "promoter_id", "chrom", "tss", "strand"}
    required_hgnc = {
        "symbol",
        "alias_symbol",
        "prev_symbol",
        "ensembl_gene_id",
        "status",
    }
    if missing := required_map.difference(gene_map.columns):
        raise SchemaError(f"gene map missing columns: {sorted(missing)}")
    if missing := required_hgnc.difference(hgnc.columns):
        raise SchemaError(f"HGNC table missing columns: {sorted(missing)}")

    base = gene_map.copy()
    base["gene_id"] = base.gene_id.astype(str).str.split(".").str[0]
    base["canonical_hgnc_symbol"] = base.hgnc_symbol.astype(str)
    base["symbol_mapping_source"] = "gencode_exact"
    exact_symbols = set(base.hgnc_symbol.astype(str))
    by_gene = base.drop_duplicates("gene_id").set_index("gene_id", drop=False)

    candidates: defaultdict[str, set[tuple[str, str]]] = defaultdict(set)
    approved = hgnc.loc[
        hgnc.status.astype(str).eq("Approved") & hgnc.ensembl_gene_id.notna()
    ]
    for row in approved.itertuples(index=False):
        gene_id = str(row.ensembl_gene_id).split(".", 1)[0]
        if gene_id not in by_gene.index:
            continue
        canonical = str(row.symbol)
        for field in (row.alias_symbol, row.prev_symbol):
            if pd.isna(field):
                continue
            for alias in str(field).split("|"):
                value = alias.strip().strip('"')
                if value and value not in exact_symbols:
                    candidates[value].add((gene_id, canonical))

    ambiguous = {alias for alias, values in candidates.items() if len(values) != 1}
    alias_rows: list[dict[str, object]] = []
    for alias, values in sorted(candidates.items()):
        if alias in ambiguous:
            continue
        gene_id, canonical = next(iter(values))
        annotation = by_gene.loc[gene_id]
        alias_rows.append(
            {
                "hgnc_symbol": alias,
                "gene_id": gene_id,
                "promoter_id": annotation.promoter_id,
                "chrom": annotation.chrom,
                "tss": annotation.tss,
                "strand": annotation.strand,
                "canonical_hgnc_symbol": canonical,
                "symbol_mapping_source": "hgnc_unique_alias",
            }
        )
    extended = pd.concat([base, pd.DataFrame(alias_rows)], ignore_index=True)
    if extended.hgnc_symbol.duplicated().any():
        raise SchemaError("extended symbol map contains duplicate lookup symbols")
    return extended, ambiguous
