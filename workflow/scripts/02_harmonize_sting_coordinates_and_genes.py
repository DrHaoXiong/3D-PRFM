#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from rpfm.domain.sting import (
    DEFAULT_OUTPUT_DIR,
    empty_label_registry,
    harmonize_coordinates_and_genes,
    write_harmonized_outputs,
    write_provenance,
    write_script_log,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Harmonize STING labels to GRCh38 and Ensembl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--label-registry", type=Path)
    parser.add_argument("--gencode-gtf", type=Path)
    parser.add_argument("--hgnc", type=Path)
    parser.add_argument("--chain", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    label_path = args.label_registry or args.output_dir / "label_registry_sting.parquet"
    labels = pd.read_parquet(label_path) if label_path.exists() else empty_label_registry()
    labels, gene_qc, liftover_qc = harmonize_coordinates_and_genes(
        labels,
        gencode_gtf=args.gencode_gtf,
        hgnc_path=args.hgnc,
        chain_path=args.chain,
    )
    write_harmonized_outputs(labels, gene_qc, liftover_qc, args.output_dir)
    write_provenance(
        args.output_dir,
        command=sys.argv,
        inputs={"label_registry": str(label_path)},
    )
    write_script_log(
        args.output_dir,
        "02_harmonize_sting_coordinates_and_genes",
        {"label_rows": len(labels), "gene_qc_rows": len(gene_qc), "liftover_qc_rows": len(liftover_qc)},
    )
    print(json.dumps({"label_rows": len(labels)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
