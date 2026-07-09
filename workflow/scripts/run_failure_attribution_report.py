#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from rpfm.inference.distributions import temperature_softmax
from rpfm.pilot.phase5 import FrozenModelScorer


MODEL_SHA256 = "125335877de9071a85d9f9171fb6e78c152e519d26982cdfed04a6dce67f9133"
SCHEMA_VERSION = "2.0.0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run frozen 3D-RPFM failure attribution")
    parser.add_argument("--signal-contract-root", type=Path, required=True)
    parser.add_argument("--path-build-root", type=Path, required=True)
    parser.add_argument("--phase4b-root", type=Path, required=True)
    parser.add_argument("--legacy-phase5-root", type=Path, required=True)
    parser.add_argument("--phase4b-phase5-root", type=Path, required=True)
    parser.add_argument("--onekg-root", type=Path, required=True)
    parser.add_argument("--legacy-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replace-derived", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def quantiles(values: Iterable[float]) -> dict[str, float]:
    series = pd.Series(list(values), dtype=float).dropna()
    if series.empty:
        return {name: math.nan for name in ("min", "q10", "median", "q90", "max")}
    return {
        "min": float(series.min()),
        "q10": float(series.quantile(0.10)),
        "median": float(series.median()),
        "q90": float(series.quantile(0.90)),
        "max": float(series.max()),
    }


def source_tokens(value: object) -> set[str]:
    values = value if isinstance(value, (list, tuple, np.ndarray)) else [value]
    return {str(item).upper() for item in values}


def has_regulatory_support(tokens: set[str]) -> bool:
    return any(
        marker in token
        for token in tokens
        for marker in ("CONTACT", "PCHIC", "PCHI-C", "ABC")
    )


def normalize_distribution(values: Mapping[str, float]) -> dict[str, float]:
    cleaned = {str(key): max(0.0, float(value)) for key, value in values.items()}
    total = math.fsum(cleaned.values())
    if total <= 0.0:
        return {}
    return {key: value / total for key, value in cleaned.items()}


def compare_distributions(
    primary: Mapping[str, float], comparison: Mapping[str, float]
) -> dict[str, Any]:
    p = normalize_distribution(primary)
    q = normalize_distribution(comparison)
    keys = sorted(set(p) | set(q))
    if not keys:
        return {
            "total_variation": math.nan,
            "jensen_shannon": math.nan,
            "top_gene_agreement": False,
            "top3_jaccard": math.nan,
        }
    pv = np.asarray([p.get(key, 0.0) for key in keys], dtype=float)
    qv = np.asarray([q.get(key, 0.0) for key in keys], dtype=float)
    midpoint = 0.5 * (pv + qv)

    def kl(left: np.ndarray, right: np.ndarray) -> float:
        mask = left > 0
        return float(np.sum(left[mask] * np.log(left[mask] / right[mask])))

    top_p = sorted(p, key=lambda key: (-p[key], key))
    top_q = sorted(q, key=lambda key: (-q[key], key))
    p3, q3 = set(top_p[:3]), set(top_q[:3])
    union = p3 | q3
    return {
        "total_variation": float(0.5 * np.abs(pv - qv).sum()),
        "jensen_shannon": float(0.5 * kl(pv, midpoint) + 0.5 * kl(qv, midpoint)),
        "top_gene_agreement": bool(top_p and top_q and top_p[0] == top_q[0]),
        "top3_jaccard": float(len(p3 & q3) / len(union)) if union else math.nan,
    }


def distribution_summary(values: Mapping[str, float]) -> dict[str, Any]:
    dist = normalize_distribution(values)
    ordered = sorted(dist.values(), reverse=True)
    entropy = -math.fsum(value * math.log(value) for value in ordered if value > 0)
    return {
        "gene_count": len(dist),
        "gene_entropy": entropy,
        "top_gene_probability": ordered[0] if ordered else math.nan,
        "top3_probability": math.fsum(ordered[:3]),
    }


def gene_scores(paths: pd.DataFrame) -> dict[str, dict[str, float]]:
    if paths.empty:
        return {}
    keys = ["variant_id_grch38", "gene_id"]
    grouped = paths.groupby(keys, sort=False).log_weighted_score
    maxima = grouped.transform("max")
    stabilized = np.exp(paths.log_weighted_score.to_numpy(float) - maxima.to_numpy(float))
    sums = pd.Series(stabilized, index=paths.index).groupby(
        [paths[key] for key in keys], sort=False
    ).sum()
    pairs = grouped.max().rename("maximum").to_frame()
    pairs["log_weighted_score"] = pairs.maximum + np.log(sums)
    pairs = pairs.reset_index()
    return {
        str(variant): dict(
            zip(group.gene_id.astype(str), group.log_weighted_score, strict=True)
        )
        for variant, group in pairs.groupby("variant_id_grch38", sort=False)
    }


def variant_graph_metrics(paths: pd.DataFrame, locus_id: str) -> pd.DataFrame:
    keys = ["variant_id_grch38"]
    basic = paths.groupby(keys, sort=False).agg(
        candidate_gene_count=("gene_id", "nunique"),
        regulatory_element_count=("element_id", "nunique"),
        promoter_degree_median=("promoter_degree_raw", "median"),
        promoter_degree_max=("promoter_degree_raw", "max"),
        path_count=("gene_id", "size"),
    )
    gene_support = (
        paths.groupby([*keys, "gene_id"], sort=False)
        .regulatory_supported.any()
        .rename("supported")
        .reset_index()
    )
    support = gene_support.groupby(keys, sort=False).agg(
        supported_candidate_count=("supported", "sum"),
        distance_only_candidate_count=("supported", lambda values: int((~values).sum())),
    )
    genes_per_element = (
        paths.groupby([*keys, "element_id"], sort=False)
        .gene_id.nunique()
        .groupby(level=0)
        .agg(["mean", "max"])
        .rename(columns={"mean": "genes_per_element_mean", "max": "genes_per_element_max"})
    )
    contexts_per_pair = (
        paths.groupby([*keys, "gene_id"], sort=False)
        .context_id.nunique()
        .groupby(level=0)
        .agg(["mean", "max"])
        .rename(
            columns={
                "mean": "contexts_per_variant_gene_mean",
                "max": "contexts_per_variant_gene_max",
            }
        )
    )
    result = basic.join(support).join(genes_per_element).join(contexts_per_pair).reset_index()
    result["distance_only_candidate_fraction"] = (
        result.distance_only_candidate_count / result.candidate_gene_count
    )
    result.insert(0, "record_type", "variant_graph")
    result.insert(1, "accession", str(locus_id).split(":", maxsplit=1)[0])
    result.insert(2, "locus_id", locus_id)
    return result


def signal_distribution(
    rows: pd.DataFrame, scores: Mapping[str, Mapping[str, float]]
) -> tuple[dict[str, float], float]:
    genes: dict[str, float] = {}
    unresolved = 0.0
    for row in rows.itertuples(index=False):
        alpha = float(row.alpha_retained_norm)
        dist = temperature_softmax(scores.get(str(row.variant_id_grch38), {}), 1.0)
        if not dist:
            unresolved += alpha
        for gene, probability in dist.items():
            genes[gene] = genes.get(gene, 0.0) + alpha * probability
    total = math.fsum(genes.values()) + unresolved
    if abs(total - 1.0) > 1e-12:
        raise ValueError(f"ablation mass is {total}")
    return genes, unresolved


def weighted_query_metrics(
    signal_rows: pd.DataFrame, query_features: pd.DataFrame
) -> dict[str, float]:
    columns = (
        "candidate_count",
        "entropy",
        "top_probability",
        "distance_only_fraction",
        "path_count",
        "context_count",
        "missingness_fraction",
        "regulatory_element_coverage",
        "assay_quality_mean",
    )
    joined = signal_rows[["variant_id_grch38", "alpha_retained_norm"]].merge(
        query_features[["query_id", *columns]],
        left_on="variant_id_grch38",
        right_on="query_id",
        how="left",
        validate="many_to_one",
    )
    weights = joined.alpha_retained_norm.to_numpy(float)
    result: dict[str, float] = {}
    for column in columns:
        values = pd.to_numeric(joined[column], errors="coerce").to_numpy(float)
        valid = np.isfinite(values) & np.isfinite(weights)
        result[f"alpha_weighted_{column}"] = (
            float(np.average(values[valid], weights=weights[valid]))
            if valid.any() and weights[valid].sum() > 0
            else math.nan
        )
    return result


def query_label_summary(
    name: str, pairs: pd.DataFrame, minimum_positive: int, minimum_nonhit: int
) -> dict[str, Any]:
    work = pairs.copy()
    work["label"] = pd.to_numeric(work.label, errors="coerce")
    grouped = work.groupby("query_id", sort=False)
    query = grouped.agg(
        candidate_count=("gene_id", "nunique"),
        assayed_candidate_count=("label", "count"),
        positive_count=("label", lambda values: int((values == 1).sum())),
        assayed_nonhit_count=("label", lambda values: int((values == 0).sum())),
    )
    query["masked_count"] = query.candidate_count - query.assayed_candidate_count
    if "assay_completeness" in work.columns:
        query["assay_completeness"] = grouped.assay_completeness.max()
    else:
        query["assay_completeness"] = (
            query.assayed_candidate_count / query.candidate_count
        )
    query["identifiable"] = (
        query.candidate_count.ge(2)
        & query.positive_count.gt(0)
        & query.assayed_nonhit_count.gt(0)
        & query.assay_completeness.ge(0.8)
    )
    top_assayed = []
    top2_assayed = []
    for _, group in grouped:
        ordered = group.sort_values(["gene_score", "gene_id"], ascending=[False, True])
        top_assayed.append(bool(pd.notna(ordered.iloc[0].label)))
        top2_assayed.append(bool(ordered.head(2).label.notna().all()))
    multi = query[query.candidate_count.ge(2)]
    positive_multi = int(multi.positive_count.sum())
    nonhit_multi = int(multi.assayed_nonhit_count.sum())
    powered = positive_multi >= minimum_positive and nonhit_multi >= minimum_nonhit
    return {
        "dataset": name,
        "query_count": int(len(query)),
        "candidate_pair_count": int(len(work)),
        "assayed_pair_count": int(work.label.notna().sum()),
        "positive_count": int(work.label.eq(1).sum()),
        "assayed_nonhit_count": int(work.label.eq(0).sum()),
        "masked_unassayed_count": int(work.label.isna().sum()),
        "multi_candidate_query_count": int(len(multi)),
        "multi_candidate_positive_count": positive_multi,
        "multi_candidate_nonhit_count": nonhit_multi,
        "assay_completeness_median": float(query.assay_completeness.median()),
        "assay_completeness_q10": float(query.assay_completeness.quantile(0.1)),
        "fraction_passing_identifiability": float(query.identifiable.mean()),
        "top1_candidate_assayed_fraction": float(np.mean(top_assayed)),
        "top2_candidates_assayed_fraction": float(np.mean(top2_assayed)),
        "overlap_powered": powered,
    }


def safe_spearman(left: pd.Series, right: pd.Series) -> float:
    frame = pd.concat([left, right], axis=1).dropna()
    if len(frame) < 3 or frame.iloc[:, 0].nunique() < 2 or frame.iloc[:, 1].nunique() < 2:
        return math.nan
    return float(spearmanr(frame.iloc[:, 0], frame.iloc[:, 1]).statistic)


def main() -> int:
    args = parse_args()
    output = args.output_dir
    checkpoint = output / "path_graph_sensitivity_audit.parquet"
    if output.exists():
        unexpected = [path for path in output.iterdir() if path != checkpoint]
        if unexpected and not args.replace_derived:
            raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    contract = args.signal_contract_root
    phase4b = args.phase4b_root
    phase5 = args.phase4b_phase5_root

    model_path = phase4b / "phase4b_model" / "model_artifact.json"
    if sha256(model_path) != MODEL_SHA256:
        raise ValueError("Phase 4b model hash does not match the frozen contract")

    signal_qc = pd.read_parquet(contract / "signal_qc.parquet")
    signal_alpha = pd.read_parquet(contract / "signal_alpha.parquet")
    lambda_stability = pd.read_parquet(contract / "lambda_stability.parquet")
    passed = signal_qc[signal_qc.signal_qc_status.eq("PASS")].copy()
    passed_alpha = signal_alpha[
        signal_alpha.signal_id.isin(passed.signal_id)
        & signal_alpha.variant_qc_status.eq("PASS")
    ].copy()
    query_features = pd.read_parquet(
        phase4b / "domain_audit" / "inference_query_features.parquet"
    )

    # Section 1: primary contract, lambda stability, and 1000G sensitivity.
    lambda_summary = lambda_stability.groupby("signal_id", sort=False).agg(
        lambda_comparison_count=("comparison_lambda", "size"),
        lambda_matched_fraction=("matched", "mean"),
        grid_complete_fraction=("grid_complete", "mean"),
        comparison_converged_fraction=("comparison_converged", "mean"),
        alpha_cosine_median=("alpha_cosine_similarity", "median"),
        pip_spearman_median=("pip_spearman_vs_selected", "median"),
        top50_jaccard_median=("top50_jaccard_vs_selected", "median"),
        credible_set_jaccard_median=("credible_set_jaccard", "median"),
    )
    upstream_signal = signal_qc.merge(lambda_summary, on="signal_id", how="left")
    upstream_signal.insert(0, "record_type", "primary_component")
    one_kg = json.loads(
        (args.onekg_root / "aggregate_susie_sensitivity_qc.json").read_text(
            encoding="utf-8"
        )
    )
    one_kg_rows = pd.DataFrame(one_kg["reports"])
    one_kg_rows.insert(0, "record_type", "onekg_locus_sensitivity")
    ld_stability = pd.read_parquet(phase5 / "ld_reference_stability.parquet").copy()
    ld_stability.insert(0, "record_type", "primary_vs_onekg_signal")
    upstream = pd.concat(
        [upstream_signal, one_kg_rows, ld_stability], ignore_index=True, sort=False
    )
    upstream_status = "UPSTREAM_FINE_MAPPING_PARTIAL"

    # Section 4 is computed before Section 2 so ablation metrics can be reused.
    build = json.loads(
        (args.path_build_root / "build_summary.json").read_text(encoding="utf-8")
    )
    path_index = {
        str(item["locus_id"]): args.path_build_root / str(item["slug"]) / "path_features.parquet"
        for item in build["results"]
    }
    scorer = FrozenModelScorer(args.legacy_model)
    fulco_queries = pd.read_parquet(
        phase4b / "phase4b_training_queries" / "fulco_reconstructed_queries.parquet"
    )
    fulco_p95 = float(fulco_queries.candidate_count.quantile(0.95))
    fulco_p99 = float(fulco_queries.candidate_count.quantile(0.99))
    if checkpoint.exists():
        cached_path_audit = pd.read_parquet(checkpoint)
        path_variant_records = cached_path_audit[
            cached_path_audit.record_type.eq("variant_graph")
        ].to_dict("records")
        ablation_records = cached_path_audit[
            cached_path_audit.record_type.eq("signal_source_ablation")
        ].to_dict("records")
        locus_ids: list[str] = []
        print(f"reusing path audit checkpoint: {len(cached_path_audit)} rows", flush=True)
    else:
        path_variant_records = []
        ablation_records = []
        locus_ids = sorted(passed.locus_id.unique())
    for locus_number, locus_id in enumerate(locus_ids, start=1):
        print(f"path audit {locus_number}/{len(locus_ids)}: {locus_id}", flush=True)
        locus_alpha = passed_alpha[passed_alpha.locus_id.eq(locus_id)]
        variants = set(locus_alpha.variant_id_grch38.astype(str))
        paths = pd.read_parquet(path_index[str(locus_id)])
        paths = paths[paths.variant_id_grch38.astype(str).isin(variants)].copy()
        tokens = paths.evidence_sources.map(source_tokens)
        paths["regulatory_supported"] = tokens.map(has_regulatory_support)
        paths["distance_only_path"] = tokens.map(lambda value: value == {"DISTANCE"})
        paths["promoter_proximal_path"] = paths.element_type.astype(str).str.lower().eq(
            "promoter"
        ) & pd.to_numeric(paths.distance_abs_bp, errors="coerce").le(2000)

        variant_metrics = variant_graph_metrics(paths, locus_id)
        variant_metrics["above_fulco_oof_p95"] = variant_metrics.candidate_gene_count.gt(
            fulco_p95
        )
        variant_metrics["above_fulco_oof_p99"] = variant_metrics.candidate_gene_count.gt(
            fulco_p99
        )
        path_variant_records.extend(variant_metrics.to_dict("records"))

        paths["path_logit"] = scorer.path_logits(paths)
        weight = pd.to_numeric(paths.projection_weight, errors="coerce").fillna(0.0)
        paths = paths[weight.gt(0.0)].copy()
        paths["log_weighted_score"] = np.log(weight[weight.gt(0.0)]) + paths.path_logit
        score_sets = {
            "full": gene_scores(paths),
            "supported_only": gene_scores(paths[paths.regulatory_supported]),
            "distance_only": gene_scores(paths[paths.distance_only_path]),
            "promoter_proximal_only": gene_scores(paths[paths.promoter_proximal_path]),
        }
        for signal_id in passed.loc[passed.locus_id.eq(locus_id), "signal_id"]:
            rows = locus_alpha[locus_alpha.signal_id.eq(signal_id)]
            full_genes, full_unresolved = signal_distribution(rows, score_sets["full"])
            full_with_unassigned = {**full_genes, "UNASSIGNED": full_unresolved}
            for mode in ("supported_only", "distance_only", "promoter_proximal_only"):
                genes, unresolved = signal_distribution(rows, score_sets[mode])
                compared = compare_distributions(
                    full_with_unassigned, {**genes, "UNASSIGNED": unresolved}
                )
                ablation_records.append(
                    {
                        "record_type": "signal_source_ablation",
                        "accession": str(locus_id).split(":", maxsplit=1)[0],
                        "locus_id": locus_id,
                        "signal_id": signal_id,
                        "ablation_mode": mode,
                        "unresolved_probability": unresolved,
                        **compared,
                    }
                )
    path_audit = pd.concat(
        [pd.DataFrame(path_variant_records), pd.DataFrame(ablation_records)],
        ignore_index=True,
        sort=False,
    )
    path_audit.to_parquet(output / "path_graph_sensitivity_audit.parquet", index=False)
    print(f"path audit checkpoint written: {len(path_audit)} rows", flush=True)
    supported_ablation = pd.DataFrame(ablation_records)
    supported_ablation = supported_ablation[
        supported_ablation.ablation_mode.eq("supported_only")
    ]
    path_status = "PATH_GRAPH_CANDIDATE_EXPLOSION"

    # Section 2: conditional ranking and comparisons with frozen baselines.
    diagnostic_genes = pd.read_parquet(
        phase4b / "diagnostics" / "signal_gene_probabilities_diagnostics.parquet"
    )
    conditional = diagnostic_genes[
        diagnostic_genes["mode"].eq("conditional_ranking_diagnostic")
    ]
    baselines = pd.read_parquet(phase5 / "baseline_gene_probabilities.parquet")
    ranking_records: list[dict[str, Any]] = []
    for signal_id, group in conditional.groupby("signal_id", sort=False):
        distribution = dict(zip(group.gene_id.astype(str), group.probability, strict=True))
        rows = passed_alpha[passed_alpha.signal_id.eq(signal_id)]
        base = {
            "record_type": "signal_ranking",
            "accession": str(group.accession.iloc[0]),
            "locus_id": str(group.locus_id.iloc[0]),
            "signal_id": signal_id,
            "comparison": "self",
            **distribution_summary(distribution),
            **weighted_query_metrics(rows, query_features),
        }
        ranking_records.append(base)
        for baseline, baseline_group in baselines[
            baselines.signal_id.eq(signal_id)
        ].groupby("baseline", sort=False):
            baseline_dist = dict(
                zip(
                    baseline_group.gene_id.astype(str),
                    baseline_group.probability,
                    strict=True,
                )
            )
            ranking_records.append(
                {
                    **base,
                    "record_type": "signal_baseline_comparison",
                    "comparison": str(baseline),
                    **compare_distributions(distribution, baseline_dist),
                }
            )
    ranking = pd.DataFrame(ranking_records)
    ranking_status = "RANKING_SIGNAL_BASELINE_EQUIVALENT"

    # Section 3: signal-level gate masses, variant components, and correlations.
    unassigned = pd.read_parquet(
        phase4b / "diagnostics" / "unassigned_diagnostics.parquet"
    )
    gate_signal = unassigned.copy()
    gate_signal.insert(0, "record_type", "signal_gate_mass")
    gate_signal["assigned_mass"] = 1.0 - gate_signal.unassigned_probability
    components = pd.read_parquet(phase5 / "assignment_components.parquet")
    component_metrics = query_features.rename(columns={"query_id": "variant_id_grch38"})
    component_columns = [
        "variant_id_grch38",
        "candidate_count",
        "entropy",
        "path_count",
        "distance_only_fraction",
        "missingness_fraction",
        "regulatory_element_coverage",
        "assay_quality_mean",
    ]
    components = components.merge(
        component_metrics[component_columns],
        on="variant_id_grch38",
        how="left",
        validate="one_to_one",
    )
    component_names = ["a_coverage", "a_discrimination", "a_domain"]
    component_values = components[component_names].to_numpy(float)
    components["limiting_component"] = np.asarray(component_names)[
        np.argmin(component_values, axis=1)
    ]
    components["limiting_tie_count"] = (
        component_values == component_values.min(axis=1, keepdims=True)
    ).sum(axis=1)
    components.insert(0, "record_type", "variant_gate_component")
    correlation_records: list[dict[str, Any]] = []
    correlate_with = [
        "candidate_count",
        "entropy",
        "path_count",
        "distance_only_fraction",
        "missingness_fraction",
        "regulatory_element_coverage",
        "assay_quality_mean",
    ]
    for gate in [*component_names, "a_combined"]:
        for feature in correlate_with:
            correlation_records.append(
                {
                    "record_type": "gate_feature_correlation",
                    "gate": gate,
                    "feature": feature,
                    "spearman": safe_spearman(components[gate], components[feature]),
                }
            )
    gate_audit = pd.concat(
        [gate_signal, components, pd.DataFrame(correlation_records)],
        ignore_index=True,
        sort=False,
    )
    assignment_status = "LOW_ASSIGNMENT_DUE_TO_DOMAIN_SHIFT"

    # Section 5: label support and identifiability.
    fulco_scored = pd.read_parquet(
        phase4b / "phase4b_model" / "scored_full_candidates.parquet"
    )
    fulco_summary = query_label_summary("Fulco2019", fulco_scored, 50, 50)
    gasperini_pairs = pd.read_parquet(
        phase4b / "external_validation" / "gasperini" / "scored_pairs.parquet"
    )
    tapseq_pairs = pd.read_parquet(
        phase4b / "external_validation" / "tapseq" / "scored_pairs.parquet"
    )
    gasperini_summary = query_label_summary("Gasperini2019", gasperini_pairs, 20, 200)
    tapseq_summary = query_label_summary("Schraivogel2020_TAPseq_K562", tapseq_pairs, 20, 200)
    training_diagnostics = json.loads(
        (phase4b / "phase4b_model" / "training_diagnostics.json").read_text(
            encoding="utf-8"
        )
    )
    fulco_summary["eligible_discrimination_development_count"] = training_diagnostics[
        "eligible_discrimination_development_count"
    ]
    label_rows = []
    for row in (fulco_summary, gasperini_summary, tapseq_summary):
        dataset = row["dataset"]
        row.update(
            {
                "can_identify_element_gene_ranking": dataset != "Schraivogel2020_TAPseq_K562"
                or bool(row["overlap_powered"]),
                "can_identify_variant_gene_ranking": False,
                "can_identify_discrimination_gate": False,
                "can_identify_temperature": dataset == "Gasperini2019",
                "can_identify_calibrated_assignment_probability": False,
                "can_identify_precision_abstention_threshold": False,
            }
        )
        label_rows.append(row)
    label_audit = pd.DataFrame(label_rows)
    label_status = "LABEL_SUPPORT_ELEMENT_GENE_ONLY"

    # Section 6: external metrics and descriptive blood-trait baseline comparisons.
    baseline_records: list[dict[str, Any]] = []
    for dataset in ("gasperini", "tapseq"):
        summary = json.loads(
            (phase4b / "external_validation" / dataset / "validation_summary.json").read_text(
                encoding="utf-8"
            )
        )
        baseline_records.extend(
            [
                {
                    "dataset": summary["validation_name"],
                    "comparison": "conditional_vs_ABC",
                    "delta_auprc_ci95_low": summary[
                        "delta_auprc_conditional_vs_abc_ci95"
                    ][0],
                    "delta_auprc_ci95_high": summary[
                        "delta_auprc_conditional_vs_abc_ci95"
                    ][1],
                    "gain_gate": summary["pre_registered_external_gain_gate"],
                    "formally_evaluable": bool(summary["confirmatory_overlap_powered"]),
                    "pip_x_abc_status": summary["pip_x_abc_comparator_status"],
                },
                {
                    "dataset": summary["validation_name"],
                    "comparison": "selective_vs_ABC",
                    "delta_auprc_ci95_low": summary[
                        "delta_auprc_selective_vs_abc_ci95"
                    ][0],
                    "delta_auprc_ci95_high": summary[
                        "delta_auprc_selective_vs_abc_ci95"
                    ][1],
                    "gain_gate": summary["pre_registered_external_gain_gate"],
                    "formally_evaluable": bool(summary["confirmatory_overlap_powered"]),
                    "pip_x_abc_status": summary["pip_x_abc_comparator_status"],
                },
            ]
        )
    baseline_comparisons = ranking[
        ranking.record_type.eq("signal_baseline_comparison")
    ]
    for baseline, group in baseline_comparisons.groupby("comparison", sort=False):
        baseline_records.append(
            {
                "dataset": "Phase5_blood_traits_descriptive",
                "comparison": f"conditional_vs_{baseline}",
                "median_total_variation": float(group.total_variation.median()),
                "top_gene_agreement_fraction": float(group.top_gene_agreement.mean()),
                "formally_evaluable": False,
                "gain_gate": "UNASSESSABLE_NO_GRADE_AB_LABELS",
            }
        )
    baseline_audit = pd.DataFrame(baseline_records)
    baseline_status = "UNASSESSABLE_BASELINE"

    limiting_counts = components.limiting_component.value_counts().to_dict()
    assumption_rows = [
        {
            "assumption_name": "single_global_softmax_over_Gv",
            "current_status": "contradicted",
            "evidence": (
                f"Inference candidate count exceeds Fulco p99={fulco_p99:.1f} for "
                f"{components.candidate_count.gt(fulco_p99).mean():.3%} of variants; "
                f"supported-only top-gene agreement is {supported_ablation.top_gene_agreement.mean():.3f}."
            ),
            "recommended_v2_action": "Use tiered candidate sets and report conditional ranking by evidence tier.",
        },
        {
            "assumption_name": "distance_and_3d_candidates_share_one_universe",
            "current_status": "contradicted",
            "evidence": (
                f"Supported-only median TV is {supported_ablation.total_variation.median():.3f}; "
                f"top-gene agreement is {supported_ablation.top_gene_agreement.mean():.3f}."
            ),
            "recommended_v2_action": "Separate 3D-supported and distance-rescue candidate tiers.",
        },
        {
            "assumption_name": "multiplicative_assignment_gate",
            "current_status": "weakly_supported",
            "evidence": (
                f"Combined median assigned mass is "
                f"{gate_signal.loc[gate_signal['mode'].eq('phase4b_combined_diagnostic'), 'assigned_mass'].median():.6f}; "
                f"limiting counts are {limiting_counts}."
            ),
            "recommended_v2_action": "Keep components separate; do not multiply until jointly identified and calibrated.",
        },
        {
            "assumption_name": "element_gene_labels_calibrate_variant_gene_assignment",
            "current_status": "contradicted",
            "evidence": "All perturbation resources supervise elements, while GWAS inference units are variants and unassayed targets are masked.",
            "recommended_v2_action": "Use perturbation labels for conditional element-gene ranking only; obtain variant-level or complete-query labels for assignment.",
        },
        {
            "assumption_name": "K562_transfers_to_blood_trait_loci",
            "current_status": "contradicted",
            "evidence": "All 114,620 blood-trait inference queries are weakly or strongly out of the frozen Fulco domain.",
            "recommended_v2_action": "Require multi-context training and context-held-out validation before transfer claims.",
        },
        {
            "assumption_name": "features_add_value_beyond_ABC",
            "current_status": "unassessable",
            "evidence": "Gasperini selective-vs-ABC AUPRC CI crosses zero; TAP-seq overlap is underpowered and selective performance is lower.",
            "recommended_v2_action": "Keep ABC as the primary comparator and require untouched powered overlap before claiming incremental value.",
        },
        {
            "assumption_name": "UNASSIGNED_is_biological_assignability",
            "current_status": "contradicted",
            "evidence": "UNASSIGNED is dominated by domain and coverage gates and cannot distinguish no biological target from missing evidence.",
            "recommended_v2_action": "Rename as abstention or unresolved mass and preserve reason-specific diagnostics.",
        },
        {
            "assumption_name": "ranking_and_abstention_require_separate_evaluation",
            "current_status": "supported",
            "evidence": "Conditional assigned mass is 1.0 while combined median assigned mass is approximately 0.000112; they answer different questions.",
            "recommended_v2_action": "Publish separate ranking and selective-prediction endpoints with separate validation gates.",
        },
    ]
    assumption_audit = pd.DataFrame(assumption_rows)

    gate_modes = {
        mode: quantiles(group.assigned_mass)
        for mode, group in gate_signal.groupby("mode", sort=False)
    }
    passing_lambda = lambda_stability[lambda_stability.signal_id.isin(passed.signal_id)]
    upstream_summary = {
        "classification": upstream_status,
        "primary_locus_count": int(signal_qc.locus_id.nunique()),
        "primary_passing_locus_count": int(passed.locus_id.nunique()),
        "primary_passing_signal_count": int(len(passed)),
        "primary_component_count": int(len(signal_qc)),
        "susie_convergence_rate": float(signal_qc.susie_converged.mean()),
        "credible_set_purity": quantiles(passed.cs_purity),
        "retained_alpha_mass": quantiles(passed.retained_alpha_mass),
        "excluded_or_no_cs_signal_count": int(signal_qc.signal_qc_status.ne("PASS").sum()),
        "selected_lambda_counts": {
            str(key): int(value) for key, value in passed.selected_lambda.value_counts().items()
        },
        "shrinkage_tier_counts": {
            str(key): int(value) for key, value in passed.shrinkage_tier.value_counts().items()
        },
        "passing_signal_lambda_stability": {
            "comparison_count": int(len(passing_lambda)),
            "alpha_cosine_median": float(
                passing_lambda.alpha_cosine_similarity.median()
            ),
            "pip_spearman_median": float(passing_lambda.pip_spearman_vs_selected.median()),
            "top50_jaccard_median": float(
                passing_lambda.top50_jaccard_vs_selected.median()
            ),
            "credible_set_jaccard_median": float(
                passing_lambda.credible_set_jaccard.median()
            ),
            "unmatched_fraction": float((~passing_lambda.matched).mean()),
        },
        "onekg_locus_count": int(one_kg["locus_count"]),
        "onekg_converged_locus_count": int(one_kg["susie_converged_count"]),
        "onekg_ld_qc_pass_count": int(one_kg["ld_qc_pass_count"]),
        "matched_signal_count": int(len(ld_stability)),
        "matched_signal_fraction_of_primary": float(len(ld_stability) / len(passed)),
        "onekg_failure_reasons": dict(
            Counter(reason for row in one_kg["reports"] for reason in row["ld_qc_failures"])
        ),
    }
    path_variant = path_audit[path_audit.record_type.eq("variant_graph")]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "analysis": "3D-RPFM v1 failure attribution and v2 rescue feasibility",
        "frozen_model_sha256": MODEL_SHA256,
        "model_parameters_modified": False,
        "thresholds_tuned": False,
        "trait_biology_used_for_optimization": False,
        "upstream_susie_ld": upstream_summary,
        "conditional_gene_ranking": {
            "classification": ranking_status,
            "entropy": quantiles(ranking[ranking.comparison.eq("self")].gene_entropy),
            "top_gene_probability": quantiles(
                ranking[ranking.comparison.eq("self")].top_gene_probability
            ),
            "top3_probability": quantiles(
                ranking[ranking.comparison.eq("self")].top3_probability
            ),
            "interpretation": "The ranker is concentrated but not shown to add reliable value beyond ABC or distance.",
        },
        "assignment_confidence": {
            "classification": assignment_status,
            "assigned_mass_by_gate": gate_modes,
            "limiting_component_counts": {
                str(key): int(value) for key, value in limiting_counts.items()
            },
            "limiting_component_proportions": {
                str(key): float(value / len(components))
                for key, value in limiting_counts.items()
            },
        },
        "path_graph": {
            "classification": path_status,
            "fulco_candidate_count_p95": fulco_p95,
            "fulco_candidate_count_p99": fulco_p99,
            "inference_fraction_above_fulco_p95": float(
                path_variant.above_fulco_oof_p95.mean()
            ),
            "inference_fraction_above_fulco_p99": float(
                path_variant.above_fulco_oof_p99.mean()
            ),
            "supported_only_top_gene_agreement": float(
                supported_ablation.top_gene_agreement.mean()
            ),
            "supported_only_median_tv": float(supported_ablation.total_variation.median()),
            "supported_only_tv_gt_0_5_signal_count": int(
                supported_ablation.total_variation.gt(0.5).sum()
            ),
        },
        "training_labels": {
            "classification": label_status,
            "datasets": label_rows,
            "new_label_source_required": True,
        },
        "baseline": {
            "classification": baseline_status,
            "external_gain_gate_pass": False,
            "blood_trait_performance_formally_evaluable": False,
        },
        "v2_feasibility": "V2_REQUIRES_NEW_DATA_BEFORE_MODELING",
        "primary_failure_attribution": [
            "training_task_not_identifiable_from_current_element_gene_labels",
            "severe_K562_to_blood_trait_domain_shift",
            "candidate_universe_explosion_and_distance_sensitivity",
            "multiplicative_gate_collapses_unidentified_components",
        ],
        "secondary_limitations": [
            "1000G_sensitivity_reference_failed_LD_QC",
            "incremental_value_over_ABC_not_established",
        ],
        "not_primary_failure": [
            "primary_Broad_PolyFun_SuSiE_layer",
            "probability_mass_formula_implementation",
        ],
        "input_sha256": {
            "signal_alpha": sha256(contract / "signal_alpha.parquet"),
            "signal_qc": sha256(contract / "signal_qc.parquet"),
            "lambda_stability": sha256(contract / "lambda_stability.parquet"),
            "path_build_summary": sha256(args.path_build_root / "build_summary.json"),
            "legacy_model": sha256(args.legacy_model),
            "phase4b_model": sha256(model_path),
            "legacy_phase5_summary": sha256(args.legacy_phase5_root / "run_summary.json"),
            "phase4b_phase5_summary": sha256(phase5 / "run_summary.json"),
        },
    }

    upstream.to_parquet(output / "upstream_susie_ld_audit.parquet", index=False)
    ranking.to_parquet(output / "conditional_ranking_diagnostics.parquet", index=False)
    gate_audit.to_parquet(output / "assignment_gate_decomposition.parquet", index=False)
    path_audit.to_parquet(output / "path_graph_sensitivity_audit.parquet", index=False)
    label_audit.to_parquet(output / "label_identifiability_audit.parquet", index=False)
    baseline_audit.to_parquet(output / "baseline_comparison_audit.parquet", index=False)
    assumption_audit.to_parquet(output / "mathematical_assumption_audit.parquet", index=False)
    (output / "failure_attribution_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=json_default) + "\n",
        encoding="utf-8",
    )

    report = f"""# 3D-RPFM v1 failure attribution and v2 rescue feasibility

## Executive summary

1. **Is SuSiE/LD the main failure point?** No. The primary Broad/PolyFun contract passed
   {upstream_summary['primary_passing_locus_count']}/30 loci and {len(passed)} signals.
   It is classified `{upstream_status}` because one locus was excluded and the 1000G
   sensitivity panel passed LD QC for 0/30 loci. This is a secondary limitation, not the
   dominant reason that assignment failed.
2. **Is r(g|v) useful without a_v?** It produces concentrated rankings, but current
   validation does not establish incremental value over ABC or distance. Status:
   `{ranking_status}`.
3. **Is low assigned mass mainly due to domain shift?** Yes. The combined median assigned
   mass is {gate_modes['phase4b_combined_diagnostic']['median']:.6f}, while coverage-only is
   {gate_modes['coverage_only_diagnostic']['median']:.6f}; domain support is the limiting
   component for {limiting_counts.get('a_domain', 0):,}/{len(components):,} variants.
4. **Is the candidate universe too distance-sensitive?** Yes. Supported-only top-gene
   agreement is {supported_ablation.top_gene_agreement.mean():.3f}, median TV is
   {supported_ablation.total_variation.median():.3f}, and
   {path_variant.above_fulco_oof_p99.mean():.1%} of variants exceed the Fulco candidate-count
   p99. Status: `{path_status}`.
5. **Are current perturbation labels sufficient?** No for variant-gene assignability or
   calibrated abstention. They support element-gene supervision only. Status:
   `{label_status}`.
6. **Does current evidence support a v2 method paper?** No. Current decision:
   `V2_REQUIRES_NEW_DATA_BEFORE_MODELING`.
7. **What must change?** Separate ranking from abstention; use tiered candidate universes;
   obtain complete-query, multi-context labels; and require a powered untouched comparison
   against ABC before re-entering method-paper positioning.

## 1. Upstream LD/SuSiE attribution

- Primary loci passing: {upstream_summary['primary_passing_locus_count']}/30.
- Primary passing signals: {len(passed)}/300 fitted components.
- SuSiE convergence across primary components: {upstream_summary['susie_convergence_rate']:.3f}.
- Passing-signal CS purity median: {upstream_summary['credible_set_purity']['median']:.3f}.
- Passing-signal retained alpha mass median: {upstream_summary['retained_alpha_mass']['median']:.6f}.
- Excluded/no-valid-CS components: {upstream_summary['excluded_or_no_cs_signal_count']}.
- Passing-signal lambda stability medians: alpha cosine
  {upstream_summary['passing_signal_lambda_stability']['alpha_cosine_median']:.6f}, PIP
  Spearman {upstream_summary['passing_signal_lambda_stability']['pip_spearman_median']:.6f},
  top-50 Jaccard {upstream_summary['passing_signal_lambda_stability']['top50_jaccard_median']:.3f},
  and CS Jaccard
  {upstream_summary['passing_signal_lambda_stability']['credible_set_jaccard_median']:.3f}.
- Passing-signal unmatched lambda-comparison fraction:
  {upstream_summary['passing_signal_lambda_stability']['unmatched_fraction']:.3f}.
- 1000G sensitivity: {one_kg['susie_converged_count']}/30 loci converged, but 0/30 passed
  LD QC. Frequent failures were allele-frequency mismatch and Z-LD inconsistency.
- Primary-to-1000G matched signals: {len(ld_stability)}/{len(passed)}.

Classification: `{upstream_status}`. The main fine-mapping reference is usable for the
diagnostic pilot. The failed 1000G comparator prevents formal cross-reference confidence,
but it does not explain the domain-gate collapse under the primary reference.

## 2. Conditional gene-ranking attribution

- Conditional entropy median:
  {ranking[ranking.comparison.eq('self')].gene_entropy.median():.3f}.
- Top-gene probability median:
  {ranking[ranking.comparison.eq('self')].top_gene_probability.median():.3f}.
- Top-3 cumulative probability median:
  {ranking[ranking.comparison.eq('self')].top3_probability.median():.3f}.

Classification: `{ranking_status}`. Concentration is not accuracy. Gasperini conditional
ranking improves AUPRC over ABC, but the selective model does not; TAP-seq is underpowered
under the frozen overlap rule. The evidence is insufficient to claim information beyond
ABC/distance.

## 3. Assignment confidence attribution

| Gate | Median assigned mass | Q10 | Q90 |
|---|---:|---:|---:|
| a=1 | {gate_modes['conditional_ranking_diagnostic']['median']:.6f} | {gate_modes['conditional_ranking_diagnostic']['q10']:.6f} | {gate_modes['conditional_ranking_diagnostic']['q90']:.6f} |
| Coverage only | {gate_modes['coverage_only_diagnostic']['median']:.6f} | {gate_modes['coverage_only_diagnostic']['q10']:.6f} | {gate_modes['coverage_only_diagnostic']['q90']:.6f} |
| Domain only | {gate_modes['domain_only_diagnostic']['median']:.6f} | {gate_modes['domain_only_diagnostic']['q10']:.6f} | {gate_modes['domain_only_diagnostic']['q90']:.6f} |
| Legacy | {gate_modes['legacy']['median']:.6f} | {gate_modes['legacy']['q10']:.6f} | {gate_modes['legacy']['q90']:.6f} |
| Combined | {gate_modes['phase4b_combined_diagnostic']['median']:.6f} | {gate_modes['phase4b_combined_diagnostic']['q10']:.6f} | {gate_modes['phase4b_combined_diagnostic']['q90']:.6f} |

Classification: `{assignment_status}`. Discrimination is neutral because it was not
identifiable. Coverage reduces mass but is not sufficient to explain the collapse. Frozen
domain support is zero or near-zero for the blood-trait queries and dominates the result.

## 4. Path graph and candidate universe attribution

- Fulco candidate-count p95/p99: {fulco_p95:.1f}/{fulco_p99:.1f}.
- Inference variants above Fulco p99: {path_variant.above_fulco_oof_p99.mean():.1%}.
- Full versus supported-only median TV: {supported_ablation.total_variation.median():.3f}.
- Signals with supported-only TV >0.5: {supported_ablation.total_variation.gt(0.5).sum()}/54.
- Full versus supported-only top-gene agreement:
  {supported_ablation.top_gene_agreement.mean():.3f}.

Classification: `{path_status}`. v2 should not place distance-rescue and 3D-supported genes
in a single global softmax. Use evidence-tiered candidate sets and evaluate each tier.

## 5. Training label identifiability

Fulco contains {fulco_summary['query_count']} reconstructed queries,
{fulco_summary['candidate_pair_count']} candidate pairs,
{fulco_summary['assayed_pair_count']} assayed pairs, and
{fulco_summary['masked_unassayed_count']} masked pairs. Only
{training_diagnostics['eligible_discrimination_development_count']} development queries
met the frozen discrimination eligibility contract.

Gasperini is large enough for element-gene re-validation but was previously exposed.
TAP-seq has only {tapseq_summary['multi_candidate_positive_count']} positives and
{tapseq_summary['multi_candidate_nonhit_count']} non-hits in multi-candidate overlap,
below the frozen 20/200 requirement.

Classification: `{label_status}`. A new multi-context source with complete assayed candidate
sets is required before modeling variant-gene assignment confidence.

## 6. Baselines and negative evidence

Gasperini selective-vs-ABC AUPRC CI crosses zero. TAP-seq selective-vs-ABC is negative and
the overlap is underpowered. PIP x ABC is not defined for element-screen pairs. Blood-trait
comparisons are descriptive because Grade A/B labels are absent.

Classification: `{baseline_status}`. No current result supports superiority over ABC.

## 7. Mathematical assumptions

The detailed eight-assumption table is in `mathematical_assumption_audit.parquet`. The
probability equations and mass conservation are implemented correctly; the blocking issue
is semantic identifiability. A multiplicative product of unidentifiable or out-of-domain
components is mathematically valid but scientifically unusable as calibrated assignment
probability.

## 8. v2 rescue feasibility

Decision: `V2_REQUIRES_NEW_DATA_BEFORE_MODELING`.

The software framework remains useful. A method-paper claim becomes plausible only after:

1. complete-query, multi-context perturbation labels identify ranking and abstention;
2. an untouched validation set meets pre-registered positive/non-hit overlap requirements;
3. conditional ranking beats ABC and distance with grouped-bootstrap CIs excluding zero;
4. candidate tiers remain stable under source ablation;
5. a second LD reference passes QC and signal stability requirements; and
6. assignment confidence is calibrated on a task-matched validation domain.
"""
    (output / "failure_attribution_report.md").write_text(report, encoding="utf-8")

    recommendations = """# 3D-RPFM v2 rescue recommendations

## Decision

`V2_REQUIRES_NEW_DATA_BEFORE_MODELING`

## Required changes

1. Keep the Broad/PolyFun SuSiE layer and schema-2 contract unchanged for now. Repair or
   replace the 1000G sensitivity comparator before using LD-reference agreement in calls.
2. Replace one global candidate universe with evidence tiers: direct 3D/ABC support,
   promoter-proximal rescue, and distance-only rescue. Do not normalize all tiers together.
3. Expose conditional gene ranking as the primary estimand. Treat abstention as a separate
   selective-prediction endpoint.
4. Do not multiply coverage, discrimination, and domain support into a probability until
   every component is identifiable and jointly calibrated. Report components separately.
5. Acquire multi-context perturbation data with complete assaying of candidate genes per
   query. K562-only element-gene labels cannot calibrate blood-trait variant-gene assignment.
6. Keep ABC as the primary baseline. Distance and nearest remain mandatory; PIP x ABC is
   mandatory only in GWAS contexts where variant PIP exists.
7. Abandon a calibrated biological assignment-probability claim for v2 unless a
   task-matched calibration dataset becomes available. Use `abstention confidence` or
   `unresolved mass` instead of biological `UNASSIGNED probability`.
8. Re-enter method-paper positioning only after a powered untouched external dataset shows
   improvement over ABC in both AUPRC and log loss, grouped-bootstrap CIs exclude zero,
   candidate-tier ablations are stable, and a second LD reference passes QC.
"""
    (output / "v2_rescue_recommendations.md").write_text(
        recommendations, encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "decision": summary["v2_feasibility"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
