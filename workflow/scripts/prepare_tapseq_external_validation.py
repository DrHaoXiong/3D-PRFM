#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rpfm.domain import (
    prepare_tapseq_external,
    require_external_validation_freeze,
    write_tapseq_preparation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct the complete TAP-seq assayed enhancer-gene universe"
    )
    parser.add_argument("--extracted-supplement", type=Path, required=True)
    parser.add_argument("--chr8-target-gtf", type=Path, required=True)
    parser.add_argument("--chr11-target-gtf", type=Path, required=True)
    parser.add_argument("--nasser-k562", type=Path, required=True)
    parser.add_argument("--gencode-gtf", type=Path, required=True)
    parser.add_argument("--hgnc", type=Path, required=True)
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--perturbation-status-root", type=Path, required=True)
    parser.add_argument("--chr8-vector-targets", type=Path, required=True)
    parser.add_argument("--chr11-vector-targets", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--model-artifact", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_external_validation_freeze(args.freeze_manifest, args.model_artifact)
    universe, evaluation, diagnostics = prepare_tapseq_external(
        args.extracted_supplement,
        args.chr8_target_gtf,
        args.chr11_target_gtf,
        args.nasser_k562,
        gencode_gtf_path=args.gencode_gtf,
        hgnc_path=args.hgnc,
        chain_path=args.chain,
        perturbation_status_root=args.perturbation_status_root,
        chr8_vector_targets_path=args.chr8_vector_targets,
        chr11_vector_targets_path=args.chr11_vector_targets,
    )
    write_tapseq_preparation(universe, evaluation, diagnostics, args.output_dir)
    print(json.dumps(diagnostics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
