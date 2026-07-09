#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from rpfm.ld import save_packed_upper
from rpfm.qc import audit_ld_matrix


def run_one(
    request_path: Path,
    panel_root: Path,
    output_dir: Path,
    minimum_coverage: float,
) -> dict[str, object]:
    request = pd.read_csv(request_path, sep="\t")
    chromosomes = request.grch38_chrom.dropna().astype(int).unique()
    if len(chromosomes) != 1:
        raise ValueError(f"request must contain one chromosome, found {chromosomes}")
    chrom = int(chromosomes[0])
    output_dir.mkdir(parents=True, exist_ok=True)
    work = output_dir / "plink_work"
    work.mkdir(parents=True, exist_ok=True)
    extract_path = work / "requested.ids.txt"
    request.normalized_variant_id.to_csv(extract_path, index=False, header=False)
    panel_prefix = panel_root / f"1000G_30x_GRCh38.EUR.chr{chrom}"
    plink_prefix = work / "ld64"
    subprocess.run(
        [
            "plink2",
            "--pfile",
            str(panel_prefix),
            "vzs",
            "--extract",
            str(extract_path),
            "--r-unphased",
            "square",
            "bin",
            "ref-based",
            "--freq",
            "--out",
            str(plink_prefix),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    matrix_path = Path(f"{plink_prefix}.unphased.vcor1.bin")
    vars_path = Path(f"{matrix_path}.vars")
    ids = np.asarray(vars_path.read_text(encoding="utf-8").splitlines(), dtype=object)
    matrix = np.fromfile(matrix_path, dtype=np.float64).reshape(len(ids), len(ids))
    finite_diagonal = np.isfinite(np.diag(matrix))
    zero_variance_ids = ids[~finite_diagonal].tolist()
    matrix = matrix[np.ix_(finite_diagonal, finite_diagonal)]
    ids = ids[finite_diagonal]
    if not np.isfinite(matrix).all():
        raise ValueError("non-finite LD remains after zero-variance exclusion")

    indexed = request.set_index("normalized_variant_id", drop=False)
    matched = indexed.loc[ids].copy().reset_index(drop=True)
    matched.insert(0, "matrix_order", range(len(matched)))
    matched["ld_source"] = "1000G_30x_GRCh38_EUR"
    matched.to_parquet(output_dir / "ld.variants.parquet", index=False)
    missing = sorted(set(request.normalized_variant_id).difference(ids))
    exclusion_rows = [
        {"variant_id": variant_id, "reason": "not_in_1000g_eur_panel"}
        for variant_id in missing
        if variant_id not in zero_variance_ids
    ] + [
        {"variant_id": variant_id, "reason": "zero_variance_in_1000g_eur"}
        for variant_id in zero_variance_ids
    ]
    pd.DataFrame(exclusion_rows).to_parquet(output_dir / "ld.exclusions.parquet", index=False)

    packed_path = output_dir / "ld.packed_upper.float64.npy"
    if packed_path.exists():
        packed_path.unlink()
    save_packed_upper(packed_path, matrix)
    z_alt = matched.z.to_numpy(float) * np.where(
        matched.effect_is_alt.to_numpy(bool), 1.0, -1.0
    )
    gwas_alt_frequency = np.where(
        matched.effect_is_alt.to_numpy(bool),
        matched.effect_allele_frequency.to_numpy(float),
        1.0 - matched.effect_allele_frequency.to_numpy(float),
    )
    frequency = pd.read_csv(f"{plink_prefix}.afreq", sep="\t").set_index("ID")
    ld_alt_frequency = frequency.loc[ids, "ALT_FREQS"].to_numpy(float)
    qc = audit_ld_matrix(
        matrix,
        gwas_variant_count=len(request),
        matched_variant_count=len(matched),
        gwas_allele_frequencies=gwas_alt_frequency,
        ld_allele_frequencies=ld_alt_frequency,
        z_scores=z_alt,
        min_variant_overlap=minimum_coverage,
    )
    report = {
        "schema_version": "1.0.0",
        "source": "1000 Genomes 30x GRCh38 EUR",
        "source_release": "20220422_3202_phased_SNV_INDEL_SV",
        "sample_count": 503,
        "matrix_precision": "float64",
        "matrix_allele": "GRCh38 ALT dosage (equivalent pairwise correlation to REF dosage)",
        "gwas_variant_count": len(request),
        "initial_panel_matches": int(len(ids) + len(zero_variance_ids)),
        "zero_variance_excluded": len(zero_variance_ids),
        "matched_variant_count": len(matched),
        "coverage": len(matched) / len(request),
        "qc": qc.to_dict(),
        "role": "ld_reference_sensitivity",
        "main_analysis_eligible": False,
    }
    (output_dir / "ld.qc.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    for temporary in work.glob("ld64*"):
        temporary.unlink()
    extract_path.unlink(missing_ok=True)
    work.rmdir()
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--request-dir", type=Path, required=True)
    parser.add_argument("--panel-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--minimum-coverage", type=float, default=0.95)
    args = parser.parse_args()
    plan = pd.read_csv(args.plan, sep="\t").sort_values("pilot_order")
    reports: list[dict[str, object]] = []
    for row in plan.itertuples(index=False):
        report = run_one(
            args.request_dir / f"{row.cloud_request_name}.tsv.gz",
            args.panel_root,
            args.output_root / row.cloud_request_name,
            args.minimum_coverage,
        )
        report.update(
            {
                "pilot_order": int(row.pilot_order),
                "accession": row.accession,
                "locus_id": row.split_locus_id,
            }
        )
        reports.append(report)
        print(
            f"[{int(row.pilot_order) + 1:02d}/{len(plan)}] "
            f"coverage={report['coverage']:.6f} passed={report['qc']['passed']} "
            f"failures={report['qc']['failures']}",
            flush=True,
        )
    aggregate = {
        "schema_version": "1.0.0",
        "locus_count": len(reports),
        "raw_qc_pass_count": sum(bool(report["qc"]["passed"]) for report in reports),
        "reports": reports,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "aggregate_ld_qc.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
