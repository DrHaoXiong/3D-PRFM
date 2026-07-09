#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    project = args.project_root.resolve(strict=True)

    import hail as hl
    from hail.linalg import BlockMatrix

    with tempfile.TemporaryDirectory(prefix="rpfm_panukbb_smoke_") as temporary:
        root = Path(temporary)
        matrix_path = root / "pan.ld.bm"
        index_path = root / "pan.variant.ht"
        frequency_path = root / "pan.ldscore.ht"
        request_path = root / "request.tsv.gz"
        output = root / "extract"

        hl.init(
            master="local[2]",
            tmp_dir=str(root / "hail-tmp"),
            local_tmpdir=str(root / "hail-local"),
            log=str(root / "build-hail.log"),
            quiet=True,
        )
        try:
            loci = [hl.Locus("1", position, reference_genome="GRCh37") for position in (100, 200, 300)]
            alleles = [["A", "G"], ["C", "T"], ["G", "A"]]
            index = hl.Table.parallelize(
                [
                    hl.Struct(locus=locus, alleles=pair, idx=index)
                    for index, (locus, pair) in enumerate(zip(loci, alleles, strict=True))
                ],
                key=["locus", "alleles"],
            )
            index = index.annotate_globals(n_samples=100, pop="EUR")
            index.write(str(index_path))
            frequency = hl.Table.parallelize(
                [
                    hl.Struct(locus=locus, alleles=pair, AF=value)
                    for locus, pair, value in zip(loci, alleles, (0.2, 0.4, 0.3), strict=True)
                ],
                key=["locus", "alleles"],
            )
            frequency.write(str(frequency_path))
            full = np.array(
                [[1.0, 0.2, 0.1], [0.2, 1.0, 0.3], [0.1, 0.3, 1.0]],
                dtype=np.float64,
            )
            BlockMatrix.from_numpy(np.triu(full), block_size=2).write(str(matrix_path))
        finally:
            hl.stop()

        request = pd.DataFrame(
            {
                "accession": ["GCST_SMOKE"] * 3,
                "split_locus_id": ["GCST_SMOKE:EUR_LDetect_b37_chr1:1-400"] * 3,
                "request_order": [0, 1, 2],
                "chrom": ["1"] * 3,
                "pos": [100, 200, 300],
                "grch37_ref": ["A", "C", "G"],
                "grch37_alt": ["G", "T", "A"],
                "grch38_chrom": ["1"] * 3,
                "grch38_pos": [110, 210, 310],
                "grch38_ref": ["A", "C", "G"],
                "grch38_alt": ["G", "T", "A"],
                "effect_allele_grch38": ["G", "C", "A"],
                "other_allele_grch38": ["A", "T", "G"],
                "effect_allele_frequency": [0.2, 0.6, 0.3],
                "effect_is_alt": [True, False, True],
                "z": [0.0, 0.0, 0.0],
                "is_palindromic": [False, False, False],
                "normalized_variant_id": ["1:110:A:G", "1:210:C:T", "1:310:G:A"],
            }
        )
        with gzip.open(request_path, "wt", encoding="utf-8") as handle:
            request.to_csv(handle, sep="\t", index=False)

        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(project / "src")
        subprocess.run(
            [
                sys.executable,
                str(project / "workflow" / "scripts" / "extract_panukbb_locus.py"),
                "--request",
                str(request_path),
                "--output-dir",
                str(output),
                "--matrix-uri",
                str(matrix_path),
                "--index-uri",
                str(index_path),
                "--frequency-uri",
                str(frequency_path),
                "--tmp-dir",
                str(root / "extract-hail-tmp"),
                "--hail-log",
                str(root / "extract-hail.log"),
                "--minimum-coverage",
                "1.0",
            ],
            check=True,
            env=environment,
        )
        qc_report = root / "ld.qc.json"
        subprocess.run(
            [
                sys.executable,
                str(project / "workflow" / "scripts" / "qc_panukbb_locus.py"),
                "--request",
                str(request_path),
                "--packed",
                str(output / "ld.packed_upper.float64.npy"),
                "--manifest",
                str(output / "ld.variants.parquet"),
                "--report",
                str(qc_report),
                "--minimum-coverage",
                "1.0",
            ],
            check=True,
            env=environment,
        )
        report = json.loads(qc_report.read_text(encoding="utf-8"))
        if not report["passed"]:
            raise RuntimeError(f"synthetic Pan-UKBB smoke QC failed: {report['failures']}")
        summary = {
            "schema_version": "1.1.0",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "passed": True,
            "coverage": report["coverage"],
            "variants": 3,
            "hail_version": hl.__version__,
            "python_version": sys.version.split()[0],
            "matrix_contract": "packed-upper-triangle float64",
            "checks": [
                "Hail index and AF interval extraction",
                "upper-triangle BlockMatrix reconstruction",
                "strict ordered GRCh38 manifest",
                "packed float64 round trip",
                "coverage, symmetry, PSD, allele-frequency and Z-LD QC",
            ],
        }
        if args.report is not None:
            destination = args.report.resolve(strict=False)
            if destination.exists():
                raise FileExistsError(f"refusing to overwrite smoke report: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
