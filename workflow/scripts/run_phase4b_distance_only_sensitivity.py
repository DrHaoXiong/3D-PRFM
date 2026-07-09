#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from rpfm.inference.distributions import temperature_softmax
from rpfm.pilot.phase5 import FrozenModelScorer
from rpfm.reporting import compare_gene_assignments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 4b distance-only path sensitivity")
    parser.add_argument("--path-build-root", type=Path, required=True)
    parser.add_argument("--signal-alpha", type=Path, required=True)
    parser.add_argument("--signal-qc", type=Path, required=True)
    parser.add_argument("--legacy-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _sources(value: object) -> set[str]:
    if isinstance(value, (list, tuple, np.ndarray)):
        return {str(item).upper() for item in value}
    return {str(value).upper()}


def _gene_scores(paths: pd.DataFrame) -> dict[str, dict[str, float]]:
    if paths.empty:
        return {}
    pair = (
        paths.groupby(["variant_id_grch38", "gene_id"], sort=False)
        .log_weighted_score.apply(lambda values: float(logsumexp(values)))
        .reset_index()
    )
    return {
        str(variant): dict(zip(group.gene_id.astype(str), group.log_weighted_score, strict=True))
        for variant, group in pair.groupby("variant_id_grch38", sort=False)
    }


def _signal_distribution(
    rows: pd.DataFrame,
    gene_scores: dict[str, dict[str, float]],
) -> tuple[dict[str, float], float]:
    genes: dict[str, float] = {}
    unresolved = 0.0
    for row in rows.itertuples(index=False):
        variant = str(row.variant_id_grch38)
        alpha = float(row.alpha_retained_norm)
        distribution = temperature_softmax(gene_scores.get(variant, {}), 1.0)
        if not distribution:
            unresolved += alpha
            continue
        for gene, probability in distribution.items():
            genes[gene] = genes.get(gene, 0.0) + alpha * probability
    total = math.fsum(genes.values()) + unresolved
    if abs(total - 1.0) > 1e-12:
        raise ValueError(f"conditional path sensitivity mass is {total}")
    return genes, unresolved


def main() -> int:
    args = parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    scorer = FrozenModelScorer(args.legacy_model)
    alpha = pd.read_parquet(args.signal_alpha)
    passed = pd.read_parquet(args.signal_qc)
    passed = passed[passed.signal_qc_status.eq("PASS")]
    build = json.loads((args.path_build_root / "build_summary.json").read_text(encoding="utf-8"))
    path_index = {
        str(item["locus_id"]): args.path_build_root / str(item["slug"]) / "path_features.parquet"
        for item in build["results"]
    }
    records = []
    for locus_id in sorted(passed.locus_id.unique()):
        locus_alpha = alpha[alpha.locus_id.eq(locus_id)]
        variants = set(locus_alpha.variant_id_grch38.astype(str))
        paths = pd.read_parquet(
            path_index[str(locus_id)],
            columns=[
                "variant_id_grch38",
                "gene_id",
                "evidence_sources",
                "contact_log1p",
                "enhancer_activity_log1p",
                "promoter_activity_log1p",
                "distance_log1p_abs",
                "projection_weight",
            ],
        )
        paths = paths[paths.variant_id_grch38.astype(str).isin(variants)].copy()
        paths["path_logit"] = scorer.path_logits(paths)
        weight = pd.to_numeric(paths.projection_weight, errors="coerce").fillna(0.0)
        paths = paths[weight.gt(0.0)].copy()
        paths["log_weighted_score"] = np.log(weight[weight.gt(0.0)]) + paths.path_logit
        source_sets = paths.evidence_sources.map(_sources)
        paths["supported"] = source_sets.map(
            lambda values: any(
                token in source
                for source in values
                for token in ("CONTACT", "PCHIC", "PCHI-C", "ABC")
            )
        )
        full = _gene_scores(paths)
        supported = _gene_scores(paths[paths.supported])
        for signal_id in passed.loc[passed.locus_id.eq(locus_id), "signal_id"]:
            signal_rows = locus_alpha[
                locus_alpha.signal_id.eq(signal_id)
                & locus_alpha.variant_qc_status.eq("PASS")
            ]
            full_genes, full_unresolved = _signal_distribution(signal_rows, full)
            supported_genes, supported_unresolved = _signal_distribution(signal_rows, supported)
            comparison = compare_gene_assignments(
                full_genes,
                full_unresolved,
                supported_genes,
                supported_unresolved,
                primary_ld_qc_status="PASS_PRIMARY",
                sensitivity_ld_qc_status="PASS_PRIMARY",
            )
            records.append(
                {
                    "accession": str(locus_id).split(":", maxsplit=1)[0],
                    "locus_id": locus_id,
                    "signal_id": signal_id,
                    "full_unresolved_no_candidate": full_unresolved,
                    "supported_only_unresolved_no_candidate": supported_unresolved,
                    "supported_path_fraction": float(paths.supported.mean()),
                    **comparison.to_dict(),
                }
            )
    result = pd.DataFrame(records)
    result.to_parquet(output / "distance_only_sensitivity.parquet", index=False)
    summary = {
        "schema_version": "2.0.0",
        "signal_count": len(result),
        "top_gene_agreement_fraction": float(result.top_gene_agreement.mean()),
        "median_total_variation": float(result.total_variation.median()),
        "median_supported_only_unresolved": float(
            result.supported_only_unresolved_no_candidate.median()
        ),
        "interpretation": "diagnostic_only_path_graph_not_changed",
    }
    (output / "path_complexity_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output.parent / "phase4b_path_complexity_report.md").write_text(
        "# Phase 4b path-complexity diagnostic\n\n"
        f"- Signals: {summary['signal_count']}\n"
        f"- Top-gene agreement, full versus supported-only: {summary['top_gene_agreement_fraction']:.6f}\n"
        f"- Median total variation: {summary['median_total_variation']:.6f}\n"
        f"- Median supported-only unresolved mass: {summary['median_supported_only_unresolved']:.6f}\n"
        "- This diagnostic does not change the production candidate graph.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
