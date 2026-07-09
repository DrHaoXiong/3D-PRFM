#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from rpfm.ld import load_packed_upper, shrinkage_interpretation


FROZEN_GRID = (0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10)


def sensitivity_grid(selected: float) -> tuple[float, ...]:
    if selected <= 0.02:
        maximum = 0.05
    else:
        maximum = 0.10
    return tuple(value for value in FROZEN_GRID if selected <= value <= maximum)


def sample_size(harmonized_dir: Path, accession: str) -> int:
    values = pd.read_parquet(
        harmonized_dir / f"{accession}.grch38.parquet", columns=["sample_size"]
    ).sample_size.dropna().unique()
    if len(values) != 1:
        raise ValueError(f"{accession} must have exactly one sample_size, found {values}")
    return int(values[0])


def summarize(output_dir: Path, selected: float) -> dict[str, object]:
    summary = pd.read_csv(output_dir / "grid.summary.tsv", sep="\t")
    base = pd.read_csv(
        output_dir / f"lambda_{selected:.3f}.pip.tsv", sep="\t"
    ).set_index("variant_id").pip
    top50 = set(base.nlargest(50).index)
    sensitivity: list[dict[str, object]] = []
    for row in summary.to_dict(orient="records"):
        current = pd.read_csv(
            output_dir / f"lambda_{row['lambda']:.3f}.pip.tsv", sep="\t"
        ).set_index("variant_id").pip.loc[base.index]
        current_top50 = set(current.nlargest(50).index)
        sensitivity.append(
            {
                "lambda": float(row["lambda"]),
                "converged": bool(row["converged"]),
                "iterations": int(row["iterations"]),
                "credible_set_count": int(row["credible_set_count"]),
                "minimum_cs_purity": (
                    None
                    if pd.isna(row["minimum_cs_purity"])
                    else float(row["minimum_cs_purity"])
                ),
                "minimum_alpha_row_sum": float(
                    row.get("minimum_alpha_row_sum", row.get("minimum_retained_alpha_mass"))
                ),
                "pip_spearman_vs_selected": float(spearmanr(base, current).statistic),
                "pip_max_abs_difference_vs_selected": float(np.max(np.abs(base - current))),
                "top50_jaccard_vs_selected": len(top50 & current_top50)
                / len(top50 | current_top50),
            }
        )
    selected_row = sensitivity[0]
    gates = {
        "susie_convergence": all(item["converged"] for item in sensitivity),
        "credible_set_purity": (
            selected_row["credible_set_count"] > 0
            and selected_row["minimum_cs_purity"] is not None
            and selected_row["minimum_cs_purity"] >= 0.50
        ),
        "component_alpha_normalization": abs(selected_row["minimum_alpha_row_sum"] - 1.0) <= 1e-6,
        "retained_alpha_mass_postfit_qc": False,
        "lambda_sensitivity_complete": len(sensitivity) == len(sensitivity_grid(selected)),
    }
    return {
        "selected_lambda": selected,
        "interpretation": shrinkage_interpretation(selected, qc_pass=all(gates.values())),
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "lambda_sensitivity_thresholds": "not_preregistered; metrics reported without invented cutoff",
        "retained_alpha_mass_status": "pending_schema_2_contract_export",
        "sensitivity": sensitivity,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--locus-root", type=Path, required=True)
    parser.add_argument("--harmonized-dir", type=Path, required=True)
    parser.add_argument("--r-script", type=Path, required=True)
    parser.add_argument("--L", type=int, default=10)
    args = parser.parse_args()
    plan = pd.read_csv(args.plan, sep="\t").sort_values("pilot_order")
    aggregate: list[dict[str, object]] = []
    for row in plan.itertuples(index=False):
        locus_dir = args.locus_root / row.cloud_request_name
        preliminary = json.loads((locus_dir / "ld.shrinkage_qc.json").read_text())
        selected = preliminary["selected_lambda"]
        if selected is None:
            aggregate.append(
                {
                    "pilot_order": int(row.pilot_order),
                    "locus_id": row.split_locus_id,
                    "all_gates_pass": False,
                    "reason": "no_preliminary_lambda",
                }
            )
            continue
        manifest = pd.read_parquet(locus_dir / "ld.variants.parquet")
        matrix = load_packed_upper(
            locus_dir / "ld.packed_upper.float64.npy", len(manifest)
        )
        susie_dir = locus_dir / "susie_shrinkage"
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
        lambdas = sensitivity_grid(float(selected))
        subprocess.run(
            [
                "Rscript",
                str(args.r_script),
                str(binary),
                str(len(manifest)),
                str(susie_dir / "z.tsv"),
                str(sample_size(args.harmonized_dir, row.accession)),
                str(args.L),
                ",".join(str(value) for value in lambdas),
                str(susie_dir / "variants.tsv"),
                str(susie_dir),
            ],
            check=True,
        )
        binary.unlink(missing_ok=True)
        report = summarize(susie_dir, float(selected))
        report.update(
            {
                "schema_version": "1.0.0",
                "pilot_order": int(row.pilot_order),
                "accession": row.accession,
                "locus_id": row.split_locus_id,
                "L": args.L,
            }
        )
        (susie_dir / "susie_shrinkage_qc.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        aggregate.append(report)
        print(
            f"[{int(row.pilot_order) + 1:02d}/{len(plan)}] lambda={selected} "
            f"gates={report['all_gates_pass']} tier={report['interpretation']}",
            flush=True,
        )
    payload = {
        "schema_version": "1.0.0",
        "locus_count": len(aggregate),
        "all_gates_pass_count": sum(bool(item["all_gates_pass"]) for item in aggregate),
        "reports": aggregate,
    }
    (args.locus_root / "aggregate_susie_shrinkage_qc.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
