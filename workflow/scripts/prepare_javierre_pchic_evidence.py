#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rpfm.paths import (
    JAVIERRE_COLUMNS,
    JAVIERRE_CONTEXTS,
    canonical_symbol_map,
    extend_symbol_map_with_hgnc,
    expand_context_gene_links,
    expand_variant_overlaps,
    liftover_intervals,
    to_pchic_path_evidence,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def locus_slug(index: int, locus_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", locus_id)
    return f"locus_{index:03d}.{safe}"


def source_element_key(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["chr"].astype(str).str.removeprefix("chr")
        + ":"
        + frame.start.astype(int).astype(str)
        + "-"
        + frame.end.astype(int).astype(str)
    )


def update_degree_counts(counter: Counter[tuple[str, str]], chunk: pd.DataFrame) -> int:
    links = expand_context_gene_links(
        chunk[["baitName", *JAVIERRE_CONTEXTS]],
        score_threshold=5.0,
    )
    counts = links.groupby(["hgnc_symbol", "context_id"], sort=False).size()
    counter.update({(str(gene), str(context)): int(value) for (gene, context), value in counts.items()})
    return len(links)


def matched_intervals(chunk: pd.DataFrame, variants: pd.DataFrame) -> pd.DataFrame:
    intervals = chunk[["oeChr", "oeStart", "oeEnd"]].drop_duplicates().rename(
        columns={"oeChr": "chr", "oeStart": "start", "oeEnd": "end"}
    )
    overlaps = expand_variant_overlaps(intervals, variants)
    if overlaps.empty:
        return overlaps
    overlaps["source_element_key"] = source_element_key(overlaps)
    return overlaps[["source_element_key", "chr", "start", "end"]].drop_duplicates()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant-manifest", type=Path, required=True)
    parser.add_argument("--pchic", type=Path, required=True)
    parser.add_argument("--promoters", type=Path, required=True)
    parser.add_argument("--hgnc", type=Path, required=True)
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--liftover-binary", default="liftOver")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=50_000)
    args = parser.parse_args()

    manifest = pd.read_parquet(args.variant_manifest)
    required = {"locus_id", "variant_id_grch38", "b37_chrom", "b37_pos"}
    if missing := required.difference(manifest.columns):
        raise RuntimeError(f"variant manifest missing columns: {sorted(missing)}")
    if manifest[list(required)].isna().any().any():
        raise RuntimeError("variant manifest contains missing locus or coordinate fields")
    variant_locus = manifest[["variant_id_grch38", "locus_id"]].drop_duplicates()
    variants = manifest[
        ["variant_id_grch38", "b37_chrom", "b37_pos"]
    ].drop_duplicates()
    variants["b37_chrom"] = variants.b37_chrom.astype(str)
    variants["b37_pos"] = variants.b37_pos.astype(int)

    promoters = pd.read_parquet(args.promoters)
    gene_map, gencode_ambiguous = canonical_symbol_map(promoters)
    hgnc = pd.read_csv(args.hgnc, sep="\t", low_memory=False)
    gene_map, alias_ambiguous = extend_symbol_map_with_hgnc(gene_map, hgnc)
    ambiguous_symbols = gencode_ambiguous | alias_ambiguous
    source_checksum = sha256(args.pchic)

    degree: Counter[tuple[str, str]] = Counter()
    interval_parts: list[pd.DataFrame] = []
    source_rows = 0
    qualifying_links = 0
    reader = pd.read_csv(
        args.pchic,
        sep="\t",
        usecols=list(JAVIERRE_COLUMNS),
        chunksize=args.chunk_size,
        low_memory=False,
    )
    for chunk_index, chunk in enumerate(reader, start=1):
        source_rows += len(chunk)
        qualifying_links += update_degree_counts(degree, chunk)
        matched = matched_intervals(chunk, variants)
        if not matched.empty:
            interval_parts.append(matched)
        print(
            f"pass1 chunk={chunk_index} rows={source_rows} "
            f"matched_elements={sum(len(value) for value in interval_parts)}",
            flush=True,
        )
    intervals = pd.concat(interval_parts, ignore_index=True).drop_duplicates(
        "source_element_key"
    )
    lifted, liftover_qc = liftover_intervals(
        intervals,
        chain_path=args.chain,
        liftover_binary=args.liftover_binary,
    )

    loci = sorted(manifest.locus_id.astype(str).unique())
    slugs = {locus: locus_slug(index, locus) for index, locus in enumerate(loci)}
    evidence_dir = args.output_dir / "evidence_by_locus"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    writers: dict[str, pq.ParquetWriter] = {}
    locus_rows: Counter[str] = Counter()
    overlap_rows = 0
    expanded_links = 0
    liftover_retained_links = 0
    gene_mapped_links = 0
    ambiguous_gene_links = 0
    unmapped_gene_links = 0
    gene_drop_counts: Counter[tuple[str, str]] = Counter()
    evidence_rows = 0
    lifted_keys = set(lifted.source_element_key.astype(str))
    mapped_symbols = set(gene_map.hgnc_symbol.astype(str))
    try:
        reader = pd.read_csv(
            args.pchic,
            sep="\t",
            usecols=list(JAVIERRE_COLUMNS),
            chunksize=args.chunk_size,
            low_memory=False,
        )
        for chunk_index, chunk in enumerate(reader, start=1):
            renamed = chunk.rename(
                columns={"oeChr": "chr", "oeStart": "start", "oeEnd": "end"}
            )
            overlaps = expand_variant_overlaps(renamed, variants)
            if overlaps.empty:
                continue
            overlap_rows += len(overlaps)
            overlaps["source_element_key"] = source_element_key(overlaps)
            links = expand_context_gene_links(overlaps, score_threshold=5.0)
            if links.empty:
                continue
            expanded_links += len(links)
            retained = links.source_element_key.astype(str).isin(lifted_keys)
            liftover_retained_links += int(retained.sum())
            mapped_gene = links.hgnc_symbol.astype(str).isin(mapped_symbols)
            gene_mapped_links += int((retained & mapped_gene).sum())
            ambiguous = links.hgnc_symbol.astype(str).isin(ambiguous_symbols)
            ambiguous_gene_links += int((retained & ambiguous).sum())
            unmapped = retained & ~mapped_gene & ~ambiguous
            unmapped_gene_links += int(unmapped.sum())
            gene_drop_counts.update(
                (str(symbol), "ambiguous" if is_ambiguous else "unmapped")
                for symbol, is_ambiguous in zip(
                    links.loc[retained & ~mapped_gene, "hgnc_symbol"],
                    ambiguous.loc[retained & ~mapped_gene],
                    strict=True,
                )
            )
            links["promoter_degree_raw"] = [
                degree[(str(gene), str(context))]
                for gene, context in zip(links.hgnc_symbol, links.context_id, strict=True)
            ]
            evidence = to_pchic_path_evidence(
                links,
                lifted,
                gene_map,
                source_checksum=source_checksum,
            )
            if evidence.empty:
                continue
            evidence = evidence.merge(
                variant_locus,
                on="variant_id_grch38",
                how="inner",
                validate="many_to_many",
            )
            evidence_rows += len(evidence)
            for locus_id, group in evidence.groupby("locus_id", sort=False):
                values = group.drop(columns="locus_id").reset_index(drop=True)
                table = pa.Table.from_pandas(values, preserve_index=False)
                locus = str(locus_id)
                if locus not in writers:
                    path = evidence_dir / f"{slugs[locus]}.parquet"
                    writers[locus] = pq.ParquetWriter(path, table.schema, compression="zstd")
                writers[locus].write_table(table)
                locus_rows[locus] += len(values)
            print(
                f"pass2 chunk={chunk_index} overlaps={overlap_rows} "
                f"evidence={evidence_rows}",
                flush=True,
            )
    finally:
        for writer in writers.values():
            writer.close()

    partition_manifest = [
        {
            "locus_id": locus,
            "slug": slugs[locus],
            "path": (
                str(evidence_dir / f"{slugs[locus]}.parquet")
                if locus in writers
                else None
            ),
            "evidence_rows": locus_rows[locus],
        }
        for locus in loci
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "partition_manifest.json").write_text(
        json.dumps(partition_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "hgnc_symbol": symbol,
                "drop_category": category,
                "dropped_link_count": count,
            }
            for (symbol, category), count in sorted(
                gene_drop_counts.items(), key=lambda item: (-item[1], item[0])
            )
        ]
    ).to_parquet(args.output_dir / "gene_mapping_drops.parquet", index=False)
    provenance = {
        "schema_version": "2.0.0",
        "resource": "Javierre2016 hematopoietic PCHi-C",
        "source_build": "GRCh37/hg19",
        "target_build": "GRCh38",
        "score_threshold": 5.0,
        "contexts": list(JAVIERRE_CONTEXTS),
        "source_rows": source_rows,
        "qualifying_context_gene_links": qualifying_links,
        "selected_variant_count": variants.variant_id_grch38.nunique(),
        "matched_source_element_count": len(intervals),
        "variant_contact_overlap_rows": overlap_rows,
        "expanded_context_gene_links": expanded_links,
        "liftover_retained_links": liftover_retained_links,
        "liftover_dropped_links": expanded_links - liftover_retained_links,
        "gene_mapped_links": gene_mapped_links,
        "ambiguous_gene_links": ambiguous_gene_links,
        "unmapped_gene_links": unmapped_gene_links,
        "evidence_rows": evidence_rows,
        "locus_count": len(loci),
        "loci_with_evidence": len(writers),
        "ambiguous_lookup_symbols": len(ambiguous_symbols),
        "gencode_ambiguous_symbols": len(gencode_ambiguous),
        "hgnc_ambiguous_aliases": len(alias_ambiguous),
        "unique_hgnc_aliases_added": int(
            gene_map.symbol_mapping_source.eq("hgnc_unique_alias").sum()
        ),
        "liftover": liftover_qc,
        "inputs": {
            "variant_manifest": str(args.variant_manifest),
            "variant_manifest_sha256": sha256(args.variant_manifest),
            "pchic": str(args.pchic),
            "pchic_sha256": source_checksum,
            "promoters": str(args.promoters),
            "promoters_sha256": sha256(args.promoters),
            "hgnc": str(args.hgnc),
            "hgnc_sha256": sha256(args.hgnc),
            "chain": str(args.chain),
            "chain_sha256": sha256(args.chain),
        },
    }
    (args.output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
