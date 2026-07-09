#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def sets_from_table(path: Path) -> dict[str, set[str]]:
    frame = pd.read_csv(path, sep="\t")
    if frame.empty:
        return {}
    return {
        str(signal): set(group.variant_id)
        for signal, group in frame.groupby("signal_id", sort=False)
    }


def signal_overlap(
    primary: dict[str, set[str]], sensitivity: dict[str, set[str]]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for primary_id, primary_set in primary.items():
        best_id: str | None = None
        best_jaccard = 0.0
        best_intersection = 0
        for sensitivity_id, sensitivity_set in sensitivity.items():
            intersection = len(primary_set & sensitivity_set)
            union = len(primary_set | sensitivity_set)
            jaccard = intersection / union if union else 0.0
            if jaccard > best_jaccard:
                best_id = sensitivity_id
                best_jaccard = jaccard
                best_intersection = intersection
        rows.append(
            {
                "primary_signal_id": primary_id,
                "best_1000g_signal_id": best_id,
                "primary_size": len(primary_set),
                "intersection_size": best_intersection,
                "jaccard": best_jaccard,
            }
        )
    return rows


def export_sets(r_script: Path, fit: Path, variants: Path, output: Path) -> None:
    subprocess.run(
        ["Rscript", str(r_script), str(fit), str(variants), str(output)], check=True
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--polyfun-root", type=Path, required=True)
    parser.add_argument("--onekg-root", type=Path, required=True)
    parser.add_argument("--export-r-script", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = pd.read_csv(args.plan, sep="\t").sort_values("pilot_order")
    reports: list[dict[str, object]] = []
    for row in plan.itertuples(index=False):
        polyfun_dir = args.polyfun_root / row.cloud_request_name
        onekg_dir = args.onekg_root / row.cloud_request_name
        polyfun_qc = json.loads(
            (polyfun_dir / "susie_shrinkage/susie_shrinkage_qc.json").read_text()
        )
        onekg_qc = json.loads(
            (onekg_dir / "susie_raw/susie_sensitivity_qc.json").read_text()
        )
        selected = float(polyfun_qc["selected_lambda"])
        polyfun_pip = pd.read_csv(
            polyfun_dir
            / "susie_shrinkage"
            / f"lambda_{selected:.3f}.pip.tsv",
            sep="\t",
        ).set_index("variant_id").pip
        onekg_pip = pd.read_csv(
            onekg_dir / "susie_raw/lambda_0.000.pip.tsv", sep="\t"
        ).set_index("variant_id").pip
        common = polyfun_pip.index.intersection(onekg_pip.index)
        union = polyfun_pip.index.union(onekg_pip.index)
        p_primary = polyfun_pip.loc[common]
        p_sensitivity = onekg_pip.loc[common]
        primary_top50 = set(polyfun_pip.nlargest(50).index)
        sensitivity_top50 = set(onekg_pip.nlargest(50).index)
        primary_cs_path = polyfun_dir / "susie_shrinkage/selected.cs.tsv"
        onekg_cs_path = onekg_dir / "susie_raw/selected.cs.tsv"
        export_sets(
            args.export_r_script,
            polyfun_dir / "susie_shrinkage/selected.fit.rds",
            polyfun_dir / "susie_shrinkage/variants.tsv",
            primary_cs_path,
        )
        export_sets(
            args.export_r_script,
            onekg_dir / "susie_raw/selected.fit.rds",
            onekg_dir / "susie_raw/variants.tsv",
            onekg_cs_path,
        )
        primary_sets = sets_from_table(primary_cs_path)
        sensitivity_sets = sets_from_table(onekg_cs_path)
        overlaps = signal_overlap(primary_sets, sensitivity_sets)
        reports.append(
            {
                "pilot_order": int(row.pilot_order),
                "accession": row.accession,
                "locus_id": row.split_locus_id,
                "polyfun_lambda": selected,
                "polyfun_all_gates_pass": bool(polyfun_qc["all_gates_pass"]),
                "onekg_ld_qc_pass": bool(onekg_qc["ld_qc_pass"]),
                "onekg_susie_converged": bool(onekg_qc["susie_converged"]),
                "variant_union_count": len(union),
                "variant_intersection_count": len(common),
                "variant_overlap_jaccard": len(common) / len(union),
                "pip_spearman": float(spearmanr(p_primary, p_sensitivity).statistic),
                "pip_max_abs_difference": float(
                    np.max(np.abs(p_primary - p_sensitivity))
                ),
                "top_variant_same": bool(
                    polyfun_pip.idxmax() == onekg_pip.idxmax()
                ),
                "top50_jaccard": len(primary_top50 & sensitivity_top50)
                / len(primary_top50 | sensitivity_top50),
                "polyfun_signal_count": len(primary_sets),
                "onekg_signal_count": len(sensitivity_sets),
                "signal_overlap": overlaps,
                "gene_assignment_stability": "pending_rpfm_infer_outputs",
            }
        )
        print(
            f"[{int(row.pilot_order) + 1:02d}/{len(plan)}] "
            f"pip_rho={reports[-1]['pip_spearman']:.4f} "
            f"top_same={reports[-1]['top_variant_same']} "
            f"signals={len(primary_sets)}/{len(sensitivity_sets)}",
            flush=True,
        )
    payload = {
        "schema_version": "1.0.0",
        "comparison": "PolyFun UKBB primary vs 1000G 30x EUR GRCh38 sensitivity",
        "gene_assignment_stability_status": "pending_rpfm_infer_outputs",
        "locus_count": len(reports),
        "reports": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
