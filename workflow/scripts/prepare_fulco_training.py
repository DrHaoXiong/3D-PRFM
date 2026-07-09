#!/usr/bin/env python3
from __future__ import annotations

import argparse

from rpfm.learning import (
    FulcoPreparationConfig,
    prepare_fulco_workbook,
    write_fulco_preparation,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare leakage-audited Fulco CRISPRi-FlowFISH training pairs."
    )
    parser.add_argument("--workbook", required=True)
    parser.add_argument("--gencode-gtf", required=True)
    parser.add_argument("--chain", required=True)
    parser.add_argument("--hgnc")
    parser.add_argument("--nasser-k562")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-nonhit-power", type=float, default=0.80)
    parser.add_argument("--min-assay-completeness", type=float, default=0.80)
    args = parser.parse_args()
    config = FulcoPreparationConfig(
        min_nonhit_power=args.min_nonhit_power,
        min_assay_completeness=args.min_assay_completeness,
    )
    result = prepare_fulco_workbook(
        args.workbook,
        gencode_gtf_path=args.gencode_gtf,
        chain_path=args.chain,
        hgnc_path=args.hgnc,
        nasser_k562_path=args.nasser_k562,
        config=config,
    )
    write_fulco_preparation(
        result,
        args.output_dir,
        workbook_path=args.workbook,
        gencode_gtf_path=args.gencode_gtf,
        chain_path=args.chain,
        hgnc_path=args.hgnc,
        nasser_k562_path=args.nasser_k562,
        config=config,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
