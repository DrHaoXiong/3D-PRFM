#!/usr/bin/env python3
from __future__ import annotations

import argparse

from rpfm.learning.external import (
    evaluate_gasperini_once,
    prepare_gasperini_external,
    write_gasperini_validation,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the sealed Gasperini external validation once.")
    parser.add_argument("--deg", required=True)
    parser.add_argument("--positives-workbook", required=True)
    parser.add_argument("--nasser-k562", required=True)
    parser.add_argument("--gencode-gtf", required=True)
    parser.add_argument("--hgnc", required=True)
    parser.add_argument("--chain", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--random-seed", type=int, default=20260620)
    args = parser.parse_args()
    audit, evaluation, diagnostics = prepare_gasperini_external(
        args.deg,
        args.positives_workbook,
        args.nasser_k562,
        gencode_gtf_path=args.gencode_gtf,
        hgnc_path=args.hgnc,
        chain_path=args.chain,
    )
    scored, report = evaluate_gasperini_once(
        evaluation,
        args.model,
        bootstrap_replicates=args.bootstrap_replicates,
        random_seed=args.random_seed,
    )
    write_gasperini_validation(
        audit,
        evaluation,
        scored,
        diagnostics,
        report,
        args.output_dir,
        inputs={
            "deg": args.deg,
            "positive_workbook": args.positives_workbook,
            "nasser_k562": args.nasser_k562,
            "gencode_gtf": args.gencode_gtf,
            "hgnc": args.hgnc,
            "chain": args.chain,
            "frozen_model": args.model,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
