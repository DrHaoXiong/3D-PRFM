from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

from rpfm.contracts import SCHEMA_VERSION
from rpfm.errors import SchemaError

from .crispr import (
    NASSER_DOMAIN_FEATURES,
    _liftover_factory,
    _map_nasser_genes,
    _project_elements_to_nasser,
    gencode_gene_map,
    hgnc_previous_symbol_map,
)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_gasperini_external(
    deg_path: str | Path,
    positive_workbook_path: str | Path,
    nasser_k562_path: str | Path,
    *,
    gencode_gtf_path: str | Path,
    hgnc_path: str | Path,
    chain_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    deg = pd.read_csv(
        deg_path,
        sep="\t",
        dtype={"target_site.start": str, "target_site.stop": str},
        low_memory=False,
    )
    required = {
        "gRNA_group", "quality_rank_grna", "target_site.chr", "target_site.start",
        "target_site.stop", "target_gene.start", "ENSG", "site_type", "outlier_gene",
    }
    if missing := required.difference(deg.columns):
        raise SchemaError(f"Gasperini DEG table missing columns: {sorted(missing)}")
    values = deg.loc[
        deg.site_type.eq("DHS")
        & deg.quality_rank_grna.eq("top_two")
        & deg.outlier_gene.astype(str).str.lower().eq("false")
    ].copy()
    values["source_site_id"] = (
        values.gRNA_group.astype(str).str.lower().str.replace("_top_two", "", regex=False)
    )
    positives = pd.read_excel(
        positive_workbook_path, sheet_name="B_AtScale_664_enhancergenepairs"
    )
    positive_keys = set(
        zip(
            positives.Target_Site.astype(str).str.lower(),
            positives.ENSG.astype(str).str.split(".", n=1).str[0],
            strict=True,
        )
    )
    values["gene_id"] = values.ENSG.astype(str).str.split(".", n=1).str[0]
    values["label"] = [
        int(key in positive_keys)
        for key in zip(values.source_site_id, values.gene_id, strict=True)
    ]
    values["chr"] = values["target_site.chr"].astype(str)
    values["start"] = pd.to_numeric(values["target_site.start"], errors="coerce")
    values["end"] = pd.to_numeric(values["target_site.stop"], errors="coerce")
    values["Element name"] = values.source_site_id
    if values[["start", "end"]].isna().any(axis=None):
        raise SchemaError("Gasperini DHS coordinates contain non-numeric values")
    values[["start", "end"]] = values[["start", "end"]].astype(int)

    symbol_map, symbol_conflicts = gencode_gene_map(gencode_gtf_path)
    valid_gene_ids = set(symbol_map.values()).union(
        gene_id for gene_ids in symbol_conflicts.values() for gene_id in gene_ids
    )
    alias_map, _ = hgnc_previous_symbol_map(hgnc_path, valid_gene_ids=valid_gene_ids)
    nasser = pd.read_csv(nasser_k562_path, sep="\t")
    nasser = _map_nasser_genes(nasser, symbol_map, alias_map)
    projection, projection_counts = _project_elements_to_nasser(values, nasser)
    values = values.merge(
        projection,
        on=["chr", "start", "end", "Element name"],
        how="left",
        validate="many_to_one",
    )
    pair_evidence = nasser.loc[
        nasser.gene_id.notna(), ["name", "gene_id", "hic_contact", "ABC.Score"]
    ].copy()
    pair_evidence["hic_contact"] = pd.to_numeric(pair_evidence.hic_contact, errors="coerce")
    pair_evidence["ABC.Score"] = pd.to_numeric(pair_evidence["ABC.Score"], errors="coerce")
    pair_evidence = pair_evidence.groupby(["name", "gene_id"], as_index=False).agg(
        nasser_contact_raw=("hic_contact", lambda series: series.sum(min_count=1)),
        abc_score=("ABC.Score", lambda series: series.sum(min_count=1)),
        nasser_tss_count=("ABC.Score", "size"),
    ).rename(columns={"name": "nasser_element_id"})
    values = values.merge(
        pair_evidence,
        on=["nasser_element_id", "gene_id"],
        how="left",
        validate="many_to_one",
    )
    promoter = nasser.loc[
        nasser.gene_id.notna(), ["gene_id", "TargetGenePromoterActivityQuantile"]
    ].copy()
    promoter["TargetGenePromoterActivityQuantile"] = pd.to_numeric(
        promoter.TargetGenePromoterActivityQuantile, errors="coerce"
    )
    promoter_map = promoter.dropna().groupby("gene_id").TargetGenePromoterActivityQuantile.max()
    values["promoter_activity_quantile"] = values.gene_id.map(promoter_map)
    contact = pd.to_numeric(values.nasser_contact_raw, errors="coerce")
    values["contact_coverage"] = np.isfinite(contact).astype(float)
    values["contact_log1p"] = np.log1p(contact.fillna(0.0).clip(lower=0.0))
    activity = pd.to_numeric(values.nasser_element_activity, errors="coerce")
    values["enhancer_activity_log1p"] = np.log1p(activity.clip(lower=0.0))
    midpoint = (values.start + values.end) / 2.0
    target_tss = pd.to_numeric(values["target_gene.start"], errors="coerce")
    values["distance_log1p"] = np.log1p((midpoint - target_tss).abs())
    values["abc_score"] = pd.to_numeric(values.abc_score, errors="coerce").fillna(0.0)
    values["regulatory_feature_match"] = values.nasser_projection_status.eq(
        "unique_best_overlap"
    ) & values.promoter_activity_quantile.notna()
    matrix = values.loc[:, list(NASSER_DOMAIN_FEATURES)].apply(pd.to_numeric, errors="coerce")
    values["feature_complete"] = np.isfinite(matrix.to_numpy(float)).all(axis=1)
    values["coverage"] = np.isfinite(matrix.to_numpy(float)).mean(axis=1)
    values["missingness"] = 1.0 - values.coverage
    values["assay_quality"] = 1.0
    values["assay_completeness"] = 1.0
    values["batch"] = "Gasperini2019_at_scale_top_two"
    values["context_id"] = "K562"

    converter = _liftover_factory(chain_path)
    intervals = values.loc[:, ["chr", "start", "end"]].drop_duplicates()
    lifted = {
        (str(row.chr), int(row.start), int(row.end)): converter(
            str(row.chr), int(row.start), int(row.end)
        )
        for row in intervals.itertuples(index=False)
    }
    mapped = [
        lifted[(str(chrom), int(start), int(end))]
        for chrom, start, end in values[["chr", "start", "end"]].itertuples(index=False)
    ]
    values["liftover_pass"] = [entry is not None for entry in mapped]
    values["chrom_grch38"] = [entry[0] if entry else pd.NA for entry in mapped]
    values["start_grch38"] = pd.Series(
        [entry[1] if entry else pd.NA for entry in mapped], dtype="Int64"
    )
    values["end_grch38"] = pd.Series(
        [entry[2] if entry else pd.NA for entry in mapped], dtype="Int64"
    )
    values["query_id"] = [
        (
            f"{chrom}:{int(start)}-{int(end)}:{site}"
            if passed
            else f"UNMAPPED:{site}"
        )
        for chrom, start, end, site, passed in values[
            ["chrom_grch38", "start_grch38", "end_grch38", "source_site_id", "liftover_pass"]
        ].itertuples(index=False, name=None)
    ]
    values["row_id"] = values.query_id + "|" + values.gene_id
    eligible = values.regulatory_feature_match & values.feature_complete & values.liftover_pass
    evaluation_columns = [
        "row_id", "query_id", "gene_id", "label", "batch", "context_id",
        "assay_completeness", "coverage", "missingness", "assay_quality", "abc_score",
        *NASSER_DOMAIN_FEATURES,
    ]
    evaluation = values.loc[eligible, evaluation_columns].copy()
    evaluation = evaluation.sort_values(["query_id", "gene_id"], kind="stable").reset_index(
        drop=True
    )
    diagnostics = {
        "schema_version": SCHEMA_VERSION,
        "source": "Gasperini2019_at_scale",
        "role": "sealed_external_validation",
        "label_rule": "official Supplementary Table S2B 664 enhancer-gene pairs",
        "negative_rule": "assayed top_two DHS pair absent from official positive list",
        "input_deg_row_count": int(len(deg)),
        "assayed_top_two_dhs_pair_count": int(len(values)),
        "official_positive_pair_count": int(values.label.sum()),
        "evaluation_pair_count": int(len(evaluation)),
        "evaluation_positive_pair_count": int(evaluation.label.sum()),
        "evaluation_query_count": int(evaluation.query_id.nunique()),
        "evaluation_coverage_fraction": float(len(evaluation) / len(values)),
        "nasser_projection_status_counts": projection_counts,
        "main_features": list(NASSER_DOMAIN_FEATURES),
        "gasperini_used_for_training": False,
    }
    return values, evaluation, diagnostics


def _linear_score(frame: pd.DataFrame, artifact: dict[str, object]) -> np.ndarray:
    features = [str(value) for value in artifact["feature_names"]]
    x = frame.loc[:, features].to_numpy(float)
    mean = np.asarray(artifact["gene_scaler_mean"], dtype=float)
    scale = np.asarray(artifact["gene_scaler_scale"], dtype=float)
    coefficients = np.asarray(artifact["gene_coefficients"], dtype=float)
    return ((x - mean) / scale) @ coefficients + float(artifact["gene_intercept"])


def _sigmoid(values: np.ndarray) -> np.ndarray:
    result = np.empty_like(values, dtype=float)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
    return {
        "auprc": float(average_precision_score(labels, clipped)),
        "log_loss": float(log_loss(labels, clipped, labels=[0, 1])),
    }


def evaluate_gasperini_once(
    evaluation: pd.DataFrame,
    model_path: str | Path,
    *,
    bootstrap_replicates: int = 1000,
    random_seed: int = 20260620,
) -> tuple[pd.DataFrame, dict[str, object]]:
    artifact = json.loads(Path(model_path).read_text(encoding="utf-8"))
    if tuple(artifact["feature_names"]) != NASSER_DOMAIN_FEATURES:
        raise SchemaError("model feature domain does not match Gasperini Nasser-domain features")
    result = evaluation.copy()
    result["model_score"] = _linear_score(result, artifact)
    result["model_probability"] = _sigmoid(result.model_score.to_numpy(float))
    result["abc_probability"] = np.clip(result.abc_score.to_numpy(float), 1e-12, 1 - 1e-12)
    labels = result.label.to_numpy(int)
    model_metrics = _metrics(labels, result.model_probability.to_numpy(float))
    abc_metrics = _metrics(labels, result.abc_probability.to_numpy(float))
    groups = result.query_id.astype(str).unique()
    indices = {group: np.flatnonzero(result.query_id.astype(str).to_numpy() == group) for group in groups}
    rng = np.random.default_rng(random_seed)
    deltas: list[tuple[float, float]] = []
    for _ in range(bootstrap_replicates):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        selected = np.concatenate([indices[group] for group in sampled])
        sampled_labels = labels[selected]
        if sampled_labels.min() == sampled_labels.max():
            continue
        model = _metrics(sampled_labels, result.model_probability.to_numpy(float)[selected])
        abc = _metrics(sampled_labels, result.abc_probability.to_numpy(float)[selected])
        deltas.append((model["auprc"] - abc["auprc"], model["log_loss"] - abc["log_loss"]))
    if not deltas:
        raise SchemaError("grouped bootstrap produced no valid replicates")
    delta = np.asarray(deltas, dtype=float)
    auprc_ci = np.quantile(delta[:, 0], [0.025, 0.975]).tolist()
    logloss_ci = np.quantile(delta[:, 1], [0.025, 0.975]).tolist()
    hard_gate = bool(auprc_ci[0] > 0.0 and logloss_ci[1] < 0.0)
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "validation": "Gasperini2019_sealed_external",
        "model_sha256": _sha256(model_path),
        "pair_count": int(len(result)),
        "positive_pair_count": int(labels.sum()),
        "query_count": int(len(groups)),
        "model": model_metrics,
        "abc": abc_metrics,
        "delta_model_minus_abc": {
            "auprc": model_metrics["auprc"] - abc_metrics["auprc"],
            "log_loss": model_metrics["log_loss"] - abc_metrics["log_loss"],
            "auprc_group_bootstrap_95ci": auprc_ci,
            "log_loss_group_bootstrap_95ci": logloss_ci,
        },
        "bootstrap": {
            "group": "targeted_DHS_element",
            "requested_replicates": bootstrap_replicates,
            "valid_replicates": len(deltas),
            "random_seed": random_seed,
        },
        "preregistered_gain_gate_pass": hard_gate,
        "claim_status": "performance_gain_supported" if hard_gate else "performance_gain_not_supported",
    }
    return result, report


def write_gasperini_validation(
    audit: pd.DataFrame,
    evaluation: pd.DataFrame,
    scored: pd.DataFrame,
    diagnostics: dict[str, object],
    report: dict[str, object],
    output_dir: str | Path,
    *,
    inputs: dict[str, str | Path],
) -> None:
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"sealed Gasperini output already exists: {root}")
    root.mkdir(parents=True, exist_ok=True)
    audit.to_parquet(root / "gasperini_pair_audit.parquet", index=False)
    evaluation.to_parquet(root / "gasperini_evaluation_pairs.parquet", index=False)
    scored.to_parquet(root / "gasperini_scored_pairs.parquet", index=False)
    (root / "preparation_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (root / "external_validation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "sealed_run": True,
        "inputs": {
            name: {"path": str(path), "sha256": _sha256(path)} for name, path in inputs.items()
        },
    }
    (root / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
