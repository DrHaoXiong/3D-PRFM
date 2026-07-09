#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from rpfm.ld import load_packed_upper


def sample_size(harmonized_dir: Path, accession: str) -> int:
    values = pd.read_parquet(
        harmonized_dir / f"{accession}.grch38.parquet", columns=["sample_size"]
    ).sample_size.dropna().unique()
    if len(values) != 1:
        raise ValueError(f"{accession} must have one sample size, found {values}")
    return int(values[0])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--locus-root", type=Path, required=True)
    parser.add_argument("--harmonized-dir", type=Path, required=True)
    parser.add_argument("--r-script", type=Path, required=True)
    parser.add_argument("--L", type=int, default=10)
    args = parser.parse_args()
    plan = pd.read_csv(args.plan, sep="\t").sort_values("pilot_order")
    reports: list[dict[str, object]] = []
    for row in plan.itertuples(index=False):
        locus_dir = args.locus_root / row.cloud_request_name
        ld_qc = json.loads((locus_dir / "ld.qc.json").read_text())
        completed_report = locus_dir / "susie_raw" / "susie_sensitivity_qc.json"
        if completed_report.exists():
            report = json.loads(completed_report.read_text())
            required = {
                "pilot_order",
                "locus_id",
                "susie_converged",
                "credible_set_count",
                "ld_qc_pass",
            }
            if required.issubset(report):
                reports.append(report)
                print(
                    f"[{int(row.pilot_order) + 1:02d}/{len(plan)}] resume-skip "
                    f"converged={report['susie_converged']} "
                    f"cs={report['credible_set_count']}",
                    flush=True,
                )
                continue
        manifest = pd.read_parquet(locus_dir / "ld.variants.parquet")
        matrix = load_packed_upper(
            locus_dir / "ld.packed_upper.float64.npy", len(manifest)
        )
        susie_dir = locus_dir / "susie_raw"
        susie_dir.mkdir(parents=True, exist_ok=True)
        binary = susie_dir / "ld.raw.float64.bin"
        matrix.tofile(binary)
        z_alt = manifest.z.to_numpy(float) * np.where(
            manifest.effect_is_alt.to_numpy(bool), 1.0, -1.0
        )
        pd.DataFrame(
            {"variant_id": manifest.normalized_variant_id, "z": z_alt}
        ).to_csv(susie_dir / "z.tsv", sep="\t", index=False)
        pd.DataFrame({"variant_id": manifest.normalized_variant_id}).to_csv(
            susie_dir / "variants.tsv", sep="\t", index=False
        )
        subprocess.run(
            [
                "Rscript",
                str(args.r_script),
                str(binary),
                str(len(manifest)),
                str(susie_dir / "z.tsv"),
                str(sample_size(args.harmonized_dir, row.accession)),
                str(args.L),
                "0.0",
                str(susie_dir / "variants.tsv"),
                str(susie_dir),
            ],
            check=True,
        )
        binary.unlink(missing_ok=True)
        summary = pd.read_csv(susie_dir / "grid.summary.tsv", sep="\t").iloc[0]
        report = {
            "schema_version": "1.0.0",
            "pilot_order": int(row.pilot_order),
            "accession": row.accession,
            "locus_id": row.split_locus_id,
            "role": "ld_reference_sensitivity",
            "lambda": 0.0,
            "susie_converged": bool(summary.converged),
            "iterations": int(summary.iterations),
            "credible_set_count": int(summary.credible_set_count),
            "minimum_cs_purity": (
                None
                if pd.isna(summary.minimum_cs_purity)
                else float(summary.minimum_cs_purity)
            ),
            "minimum_retained_alpha_mass": float(
                summary.minimum_retained_alpha_mass
            ),
            "ld_qc_pass": bool(ld_qc["qc"]["passed"]),
            "ld_qc_failures": ld_qc["qc"]["failures"],
            "coverage": ld_qc["coverage"],
            "interpretation": "sensitivity_only",
        }
        (susie_dir / "susie_sensitivity_qc.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        reports.append(report)
        print(
            f"[{int(row.pilot_order) + 1:02d}/{len(plan)}] "
            f"converged={report['susie_converged']} cs={report['credible_set_count']} "
            f"ld_qc={report['ld_qc_pass']}",
            flush=True,
        )
    aggregate = {
        "schema_version": "1.0.0",
        "locus_count": len(reports),
        "susie_converged_count": sum(report["susie_converged"] for report in reports),
        "ld_qc_pass_count": sum(report["ld_qc_pass"] for report in reports),
        "reports": reports,
    }
    (args.locus_root / "aggregate_susie_sensitivity_qc.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
