#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from rpfm.contracts import write_parquet
from rpfm.finemap import LambdaFit, build_signal_contract, write_signal_contract
from rpfm.runtime import create_run_manifest, write_manifest


def fit(directory: Path, lambda_value: float, converged: bool) -> LambdaFit:
    tag = f"{lambda_value:.3f}"
    alpha = directory / f"lambda_{tag}.alpha.tsv"
    if not alpha.exists() and lambda_value == min(
        float(path.name.split("_")[1].split(".pip")[0])
        for path in directory.glob("lambda_*.pip.tsv")
    ):
        alpha = directory / "selected.alpha.tsv"
    return LambdaFit(
        lambda_value=lambda_value,
        alpha=pd.read_csv(alpha, sep="\t"),
        pip=pd.read_csv(directory / f"lambda_{tag}.pip.tsv", sep="\t"),
        credible_sets=pd.read_csv(directory / f"lambda_{tag}.cs.tsv", sep="\t"),
        converged=converged,
    )


def variant_manifest(path: Path) -> pd.DataFrame:
    values = pd.read_parquet(path).rename(columns={"normalized_variant_id": "variant_id_grch38"})
    result = values[["variant_id_grch38", "chrom", "pos", "ref", "alt"]].copy()
    result["variant_qc_status"] = "PASS"
    result["variant_qc_reason_codes"] = [[] for _ in range(len(result))]
    return result


def tier(selected: float) -> str:
    if selected <= 0.02:
        return "PRIMARY"
    if selected <= 0.05:
        return "PRIMARY_STRONG_SENSITIVITY"
    if selected <= 0.10:
        return "CAUTIOUS"
    return "EXCLUDED"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--locus-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", default="polyfun_ukbb_pilot_20260622_contract_v2")
    args = parser.parse_args()
    plan = pd.read_csv(args.plan, sep="\t").sort_values("pilot_order")
    all_alpha: list[dict[str, object]] = []
    all_qc: list[dict[str, object]] = []
    all_stability: list[dict[str, object]] = []
    all_flat: list[dict[str, object]] = []
    completed = 0
    for row in plan.itertuples(index=False):
        locus_dir = args.locus_root / row.cloud_request_name
        susie_dir = locus_dir / "susie_shrinkage"
        report = json.loads((susie_dir / "susie_shrinkage_qc.json").read_text())
        selected = float(report["selected_lambda"])
        sensitivity = report["sensitivity"]
        lambda_values = [float(item["lambda"]) for item in sensitivity]
        missing = [
            value for value in lambda_values
            if not (susie_dir / f"lambda_{value:.3f}.alpha.tsv").exists()
            or not (susie_dir / f"lambda_{value:.3f}.cs.tsv").exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"{row.split_locus_id} missing schema-2 lambda artifacts: {missing}"
            )
        fits = [fit(susie_dir, value, bool(item["converged"])) for value, item in zip(lambda_values, sensitivity, strict=True)]
        selected_fit = next(item for item in fits if item.lambda_value == selected)
        comparisons = [item for item in fits if item.lambda_value != selected]
        bundle = build_signal_contract(
            run_id=args.run_id,
            ld_reference_id="Broad_PolyFun_UKBB_British",
            analysis_role="primary",
            locus_id=str(row.split_locus_id),
            variants=variant_manifest(locus_dir / "ld.variants.parquet"),
            selected_fit=selected_fit,
            comparisons=comparisons,
            expected_lambdas=[item.lambda_value for item in comparisons],
            ld_qc_status="PASS_PRIMARY",
            shrinkage_tier=tier(selected),
        )
        write_signal_contract(bundle, args.output_root / row.cloud_request_name)
        all_alpha.extend(bundle.signal_alpha)
        all_qc.extend(bundle.signal_qc)
        all_stability.extend(bundle.lambda_stability)
        all_flat.extend(bundle.flat_contract)
        completed += 1
        print(f"[{completed:02d}/{len(plan)}] {row.split_locus_id}", flush=True)
    write_parquet("signal_alpha", all_alpha, args.output_root / "signal_alpha.parquet")
    write_parquet("signal_qc", all_qc, args.output_root / "signal_qc.parquet")
    write_parquet("lambda_stability", all_stability, args.output_root / "lambda_stability.parquet")
    write_parquet(
        "finemap_signal_contract", all_flat,
        args.output_root / "finemap_signal_contract.parquet",
    )
    write_manifest(
        create_run_manifest(
            command=[],
            config={"schema_version": "2.0.0", "run_id": args.run_id, "locus_count": completed},
            input_paths=[args.plan],
        ),
        args.output_root / "provenance.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
