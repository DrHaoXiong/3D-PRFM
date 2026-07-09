from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rpfm.inference.credible_sets import build_gene_credible_set
from rpfm.reporting import compare_gene_assignments

from .selective import coverage_gate


DIAGNOSTIC_MODES = (
    "legacy",
    "conditional_ranking_diagnostic",
    "coverage_only_diagnostic",
    "domain_only_diagnostic",
    "phase4b_combined_diagnostic",
)


def _gate_table(inference_queries: pd.DataFrame) -> pd.DataFrame:
    gates = inference_queries[
        [
            "query_id",
            "accession",
            "locus_id",
            "a_domain",
            "domain_status",
            "distance_only_fraction",
            "candidate_count",
        ]
    ].copy()
    gates["a_coverage"] = coverage_gate(inference_queries)
    # The discrimination component is neutral when Phase 4b is not identifiable.
    gates["a_discrimination"] = 1.0
    gates["a_combined"] = gates.a_coverage * gates.a_discrimination * gates.a_domain
    return gates.rename(columns={"query_id": "variant_id"})


def run_no_training_diagnostics(
    legacy_pilot_root: str | Path,
    inference_queries: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
]:
    root = Path(legacy_pilot_root)
    gates = _gate_table(inference_queries)
    gene_rows: list[dict[str, object]] = []
    unassigned_rows: list[dict[str, object]] = []
    for locus_dir in sorted((root / "loci").glob("locus_*")):
        paths = pd.read_parquet(locus_dir / "variant_gene.parquet")
        paths = paths[paths.analysis_role.eq("primary")].copy()
        unassigned = pd.read_parquet(locus_dir / "unassigned.parquet")
        unassigned = unassigned[unassigned.analysis_role.eq("primary")].copy()
        if paths.empty:
            continue
        paths = paths.merge(
            gates[["variant_id", "a_coverage", "a_domain", "a_combined"]],
            on="variant_id",
            how="left",
            validate="many_to_one",
        )
        unassigned = unassigned.merge(
            gates[["variant_id", "a_coverage", "a_domain", "a_combined"]],
            on="variant_id",
            how="left",
            validate="many_to_one",
        )
        mode_gate = {
            "legacy": paths.assignability_prob,
            "conditional_ranking_diagnostic": pd.Series(1.0, index=paths.index),
            "coverage_only_diagnostic": paths.a_coverage,
            "domain_only_diagnostic": paths.a_domain,
            "phase4b_combined_diagnostic": paths.a_combined,
        }
        unassigned_gate = {
            "legacy": unassigned.assignability_prob,
            "conditional_ranking_diagnostic": pd.Series(1.0, index=unassigned.index),
            "coverage_only_diagnostic": unassigned.a_coverage,
            "domain_only_diagnostic": unassigned.a_domain,
            "phase4b_combined_diagnostic": unassigned.a_combined,
        }
        base = paths.alpha_qc_renorm * paths.gene_probability_given_variant
        for mode in DIAGNOSTIC_MODES:
            values = paths.assign(mode_probability=base * mode_gate[mode])
            grouped = (
                values.groupby(
                    ["accession", "trait", "locus_id", "signal_id", "gene_id"],
                    sort=False,
                ).mode_probability.sum()
            )
            gene_rows.extend(
                {
                    "accession": accession,
                    "trait": trait,
                    "locus_id": locus_id,
                    "signal_id": signal_id,
                    "gene_id": gene_id,
                    "mode": mode,
                    "probability": float(probability),
                }
                for (accession, trait, locus_id, signal_id, gene_id), probability in grouped.items()
            )
            u = unassigned.assign(
                mode_probability=unassigned.alpha_qc_renorm
                * (1.0 - unassigned_gate[mode])
            )
            grouped_u = (
                u.groupby(["accession", "trait", "locus_id", "signal_id"], sort=False)
                .mode_probability.sum()
            )
            unassigned_rows.extend(
                {
                    "accession": accession,
                    "trait": trait,
                    "locus_id": locus_id,
                    "signal_id": signal_id,
                    "mode": mode,
                    "unassigned_probability": float(probability),
                }
                for (accession, trait, locus_id, signal_id), probability in grouped_u.items()
            )
    genes = pd.DataFrame(gene_rows)
    unassigned = pd.DataFrame(unassigned_rows)
    mass = genes.groupby(["signal_id", "mode"]).probability.sum().rename("assigned")
    mass = mass.to_frame().join(
        unassigned.set_index(["signal_id", "mode"]).unassigned_probability
    )
    mass["mass_error"] = (mass.assigned + mass.unassigned_probability - 1.0).abs()
    if mass.mass_error.max() > 1e-12:
        raise ValueError(f"diagnostic mass error is {mass.mass_error.max()}")

    credible_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    for signal_id, signal_genes in genes.groupby("signal_id", sort=True):
        distributions: dict[str, tuple[dict[str, float], float]] = {}
        for mode, group in signal_genes.groupby("mode", sort=False):
            gene_map = dict(zip(group.gene_id.astype(str), group.probability.astype(float), strict=True))
            u = float(
                unassigned.loc[
                    unassigned.signal_id.eq(signal_id) & unassigned["mode"].eq(mode),
                    "unassigned_probability",
                ].iloc[0]
            )
            distributions[str(mode)] = (gene_map, u)
            for member in build_gene_credible_set(gene_map, u, 0.95):
                credible_rows.append(
                    {
                        "signal_id": signal_id,
                        "mode": mode,
                        "member_id": member.member_id,
                        "probability": member.probability,
                        "cumulative_probability": member.cumulative_probability,
                    }
                )
        legacy_genes, legacy_u = distributions["legacy"]
        for mode in DIAGNOSTIC_MODES[1:]:
            mode_genes, mode_u = distributions[mode]
            comparison = compare_gene_assignments(
                legacy_genes,
                legacy_u,
                mode_genes,
                mode_u,
                primary_ld_qc_status="PASS_PRIMARY",
                sensitivity_ld_qc_status="PASS_PRIMARY",
            )
            comparison_rows.append(
                {
                    "signal_id": signal_id,
                    "reference_mode": "legacy",
                    "comparison_mode": mode,
                    **comparison.to_dict(),
                }
            )
    credible = pd.DataFrame(credible_rows)
    comparisons = pd.DataFrame(comparison_rows)
    summary = {
        "schema_version": "2.0.0",
        "signal_count": int(genes.signal_id.nunique()),
        "mass_error_max": float(mass.mass_error.max()),
        "assigned_mass_by_mode": {
            str(mode): {
                "median": float(group.assigned.median()),
                "q10": float(group.assigned.quantile(0.1)),
                "q90": float(group.assigned.quantile(0.9)),
            }
            for mode, group in mass.reset_index().groupby("mode", sort=True)
        },
        "interpretation": "diagnostic_only_no_performance_claim_without_curated_labels",
    }
    return genes, unassigned, credible, comparisons, summary


def path_complexity_summary(
    inference_queries: pd.DataFrame,
) -> pd.DataFrame:
    variant = inference_queries[
        [
            "query_id",
            "accession",
            "locus_id",
            "distance_only_fraction",
            "candidate_count",
            "path_count_per_variant",
            "entropy",
            "a_domain",
        ]
    ].copy()
    variant["distance_only_stratum"] = pd.cut(
        variant.distance_only_fraction,
        bins=[-np.inf, 0.25, 0.50, 0.75, np.inf],
        labels=["LE_0.25", "0.25_0.50", "0.50_0.75", "GT_0.75"],
    ).astype(str)
    rows = []
    for (accession, stratum), group in variant.groupby(
        ["accession", "distance_only_stratum"], observed=True, sort=True
    ):
        rows.append(
            {
                "accession": accession,
                "distance_only_stratum": stratum,
                "variant_count": len(group),
                "candidate_count_median": float(group.candidate_count.median()),
                "path_count_median": float(group.path_count_per_variant.median()),
                "gene_entropy_median": float(group.entropy.median()),
                "domain_support_median": float(group.a_domain.median()),
            }
        )
    return pd.DataFrame(rows)


def write_no_training_diagnostics(
    genes: pd.DataFrame,
    unassigned: pd.DataFrame,
    credible: pd.DataFrame,
    comparisons: pd.DataFrame,
    summary: dict[str, object],
    path_complexity: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    genes.to_parquet(root / "signal_gene_probabilities_diagnostics.parquet", index=False)
    unassigned.to_parquet(root / "unassigned_diagnostics.parquet", index=False)
    credible.to_parquet(root / "gene_credible_sets_diagnostics.parquet", index=False)
    comparisons.to_parquet(root / "mode_comparisons.parquet", index=False)
    path_complexity.to_parquet(root / "path_complexity_summary.parquet", index=False)
    (root / "diagnostic_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
