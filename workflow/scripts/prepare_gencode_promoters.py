#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import re
from pathlib import Path

import pandas as pd

from rpfm.runtime import sha256_file


ATTRIBUTE = re.compile(r'(\S+) "([^"]*)"')
ALLOWED_GENE_TYPES = {"protein_coding", "lncRNA"}


def attributes(value: str) -> dict[str, str]:
    return {key: item for key, item in ATTRIBUTE.findall(value)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gtf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-version", default="GENCODE_v49")
    args = parser.parse_args()
    checksum = sha256_file(args.gtf)
    transcripts: list[dict[str, object]] = []
    opener = gzip.open if args.gtf.suffix == ".gz" else open
    with opener(args.gtf, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "transcript":
                continue
            meta = attributes(fields[8])
            gene_type = meta.get("gene_type", meta.get("gene_biotype", ""))
            if gene_type not in ALLOWED_GENE_TYPES or "gene_name" not in meta:
                continue
            tags = set(re.findall(r'tag "([^"]+)"', fields[8]))
            start, end = int(fields[3]), int(fields[4])
            strand = fields[6]
            transcripts.append(
                {
                    "chrom": fields[0].removeprefix("chr"),
                    "tss": start if strand == "+" else end,
                    "strand": strand,
                    "gene_id": meta["gene_id"].split(".", 1)[0],
                    "transcript_id": meta["transcript_id"].split(".", 1)[0],
                    "hgnc_symbol": meta["gene_name"],
                    "gene_type": gene_type,
                    "canonical_rank": (
                        0 if "Ensembl_canonical" in tags else 1 if "MANE_Select" in tags else 2
                    ),
                    "transcript_length": end - start + 1,
                }
            )
    frame = pd.DataFrame(transcripts)
    frame = frame.sort_values(
        ["gene_id", "canonical_rank", "transcript_length", "transcript_id"],
        ascending=[True, True, False, True],
    ).drop_duplicates("gene_id", keep="first")
    frame["promoter_id"] = args.source_version + ":" + frame.transcript_id
    frame["source_version"] = args.source_version
    frame["source_checksum"] = checksum
    frame = frame[
        [
            "chrom", "tss", "strand", "gene_id", "transcript_id", "promoter_id",
            "hgnc_symbol", "gene_type", "source_version", "source_checksum",
        ]
    ].sort_values(["chrom", "tss", "gene_id"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False)
    print(f"promoters={len(frame)} genes={frame.gene_id.nunique()} checksum={checksum}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
