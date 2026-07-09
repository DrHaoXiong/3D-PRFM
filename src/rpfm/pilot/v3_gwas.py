from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rpfm.inference import V3ResidualModelArtifact, score_v3_candidates
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


DEFAULT_OUTPUT_DIR = Path("/mnt/d/3D_RPFM/storage/processed/v3_gwas_integration_pilot_20260628")
DEFAULT_SIGNAL_ALPHA = Path(
    "/mnt/d/3D_RPFM/storage/processed/finemap/polyfun_ukbb_schema2/pilot_20260623/signal_alpha.parquet"
)
DEFAULT_SIGNAL_QC = Path(
    "/mnt/d/3D_RPFM/storage/processed/finemap/polyfun_ukbb_schema2/pilot_20260623/signal_qc.parquet"
)
DEFAULT_PATH_BUILD_ROOT = Path(
    "/mnt/d/3D_RPFM/storage/processed/path_build/full_30loci_20260623"
)
DEFAULT_V3_MODEL = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_encode_re2g_residual_20260628/"
    "v3_encode_re2g_model_artifact.json"
)


@dataclass(frozen=True)
class V3GwasInputs:
    signal_alpha: Path = DEFAULT_SIGNAL_ALPHA
    signal_qc: Path = DEFAULT_SIGNAL_QC
    path_build_root: Path = DEFAULT_PATH_BUILD_ROOT
    model: Path = DEFAULT_V3_MODEL
    output_dir: Path = DEFAULT_OUTPUT_DIR
    max_signals: int | None = None


def now_utc() -> str:
    return datetime.now(UTC).isoformat()


def _source_text(value: object) -> str:
    if isinstance(value, (list, tuple, np.ndarray)):
        return ";".join(str(item).lower() for item in value)
    return str(value).lower()


def _source_has(value: object, token: str) -> bool:
    return token.lower() in _source_text(value)


def aggregate_path_candidates(path_file: str | Path) -> pd.DataFrame:
    columns = [
        "variant_id_grch38",
        "gene_id",
        "hgnc_symbol",
        "evidence_sources",
        "contact_log1p",
        "enhancer_activity_log1p",
        "promoter_activity_log1p",
        "abc_score_baseline",
        "distance_abs_bp",
        "promoter_degree_percentile",
        "coverage_score",
        "assay_quality",
        "mapping_confidence",
    ]
    raw = pd.read_parquet(path_file, columns=columns)
    if raw.empty:
        return pd.DataFrame()
    numeric_columns = [
        "contact_log1p",
        "enhancer_activity_log1p",
        "promoter_activity_log1p",
        "abc_score_baseline",
        "distance_abs_bp",
        "promoter_degree_percentile",
        "coverage_score",
        "assay_quality",
        "mapping_confidence",
    ]
    for column in numeric_columns:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw["has_contact"] = raw.evidence_sources.map(lambda value: _source_has(value, "contact"))
    raw["has_pchic"] = raw.evidence_sources.map(lambda value: _source_has(value, "pchic"))
    raw["has_distance"] = raw.evidence_sources.map(lambda value: _source_has(value, "distance"))
    grouped = (
        raw.groupby(["variant_id_grch38", "gene_id"], sort=False)
        .agg(
            hgnc_symbol=("hgnc_symbol", "first"),
            abs_distance_to_tss=("distance_abs_bp", "min"),
            ABC=("abc_score_baseline", "max"),
            contact_log1p=("contact_log1p", "max"),
            pchic_score=("has_pchic", "max"),
            enhancer_activity_log1p=("enhancer_activity_log1p", "max"),
            promoter_activity_log1p=("promoter_activity_log1p", "max"),
            promoter_degree_percentile=("promoter_degree_percentile", "max"),
            coverage_score=("coverage_score", "max"),
            assay_quality=("assay_quality", "max"),
            mapping_confidence=("mapping_confidence", "max"),
            has_contact=("has_contact", "max"),
            has_pchic=("has_pchic", "max"),
            has_distance=("has_distance", "max"),
        )
        .reset_index()
    )
    grouped["variant_id"] = grouped.pop("variant_id_grch38").astype(str)
    grouped["gene_id"] = grouped.gene_id.astype(str)
    grouped["candidate_rank_by_distance"] = grouped.groupby("variant_id", sort=False)[
        "abs_distance_to_tss"
    ].rank(method="first", ascending=True)
    grouped["promoter_overlap"] = pd.to_numeric(
        grouped.abs_distance_to_tss, errors="coerce"
    ).le(2_000)
    grouped["contact_log1p"] = pd.to_numeric(grouped.contact_log1p, errors="coerce").fillna(0.0)
    grouped["pchic_score"] = grouped.pchic_score.astype(float)
    grouped["ccre_gene_link"] = 0.0
    grouped["enhancer_gene_link"] = (
        grouped.has_contact.astype(bool) | grouped.has_pchic.astype(bool)
    ).astype(float)
    grouped["evidence_agreement"] = (
        grouped.has_contact.astype(float) + grouped.has_pchic.astype(float)
    ) / 2.0
    grouped["context_compatibility"] = 1.0
    grouped["evidence_conflict"] = 0.0
    return grouped


def _softmax_by_variant(frame: pd.DataFrame, score_col: str, output_col: str) -> pd.DataFrame:
    values = frame.copy()
    values[output_col] = np.nan
    for _, index in values.groupby("variant_id", sort=False).groups.items():
        idx = list(index)
        raw = pd.to_numeric(values.loc[idx, score_col], errors="coerce").to_numpy(float)
        finite = np.isfinite(raw)
        if not finite.any():
            continue
        shifted = raw[finite] - np.max(raw[finite])
        weights = np.exp(shifted)
        weights = weights / weights.sum()
        block = np.zeros(len(idx), dtype=float)
        block[finite] = weights
        values.loc[idx, output_col] = block
    return values


def _distribution_metrics(left: dict[str, float], right: dict[str, float]) -> tuple[float, float]:
    keys = sorted(set(left) | set(right))
    if not keys:
        return 0.0, 0.0
    p = np.asarray([left.get(key, 0.0) for key in keys], dtype=float)
    q = np.asarray([right.get(key, 0.0) for key in keys], dtype=float)
    total_p = p.sum()
    total_q = q.sum()
    if total_p > 0:
        p = p / total_p
    if total_q > 0:
        q = q / total_q
    tv = 0.5 * float(np.abs(p - q).sum())
    midpoint = 0.5 * (p + q)
    js = 0.0
    for distribution in (p, q):
        active = distribution > 0.0
        if active.any():
            js += 0.5 * float(
                np.sum(distribution[active] * np.log2(distribution[active] / midpoint[active]))
            )
    if js < 0.0 and abs(js) < 1e-12:
        js = 0.0
    return tv, js


def _signal_rows(
    signal_id: str,
    signal_alpha: pd.DataFrame,
    scored: pd.DataFrame,
    signal_meta: pd.Series,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    alpha = signal_alpha.set_index("variant_id_grch38")["alpha_retained_norm"].astype(float)
    rows = scored.loc[scored.variant_id.isin(alpha.index)].copy()
    covered_alpha_mass = float(alpha.loc[alpha.index.isin(rows.variant_id)].sum())
    missing_alpha_mass = max(0.0, 1.0 - covered_alpha_mass)
    if rows.empty:
        return [], {
            "signal_id": signal_id,
            "locus_id": signal_meta.locus_id,
            "covered_alpha_mass": 0.0,
            "unassigned_mass_candidate_missing": 1.0,
            "top_gene_baseline": None,
            "top_gene_final": None,
            "top_gene_changed": False,
            "tv_distance_baseline_final": 0.0,
            "js_divergence_baseline_final": 0.0,
            "direct_supported_alpha_mass": 0.0,
            "status": "NO_CANDIDATE_PATHS",
        }
    rows["alpha_retained_norm"] = rows.variant_id.map(alpha).fillna(0.0)
    rows["baseline_probability_mass"] = rows.alpha_retained_norm * rows.baseline_r_given_variant
    rows["final_probability_mass"] = rows.alpha_retained_norm * rows.r_given_variant
    baseline_gene = (
        rows.groupby("gene_id", sort=False).baseline_probability_mass.sum().to_dict()
    )
    final_gene = rows.groupby("gene_id", sort=False).final_probability_mass.sum().to_dict()
    tv, js = _distribution_metrics(baseline_gene, final_gene)
    top_baseline = max(baseline_gene, key=baseline_gene.get) if baseline_gene else None
    top_final = max(final_gene, key=final_gene.get) if final_gene else None
    direct_variants = set(rows.loc[rows.direct_gate.gt(0.0), "variant_id"].astype(str))
    direct_mass = float(alpha.loc[alpha.index.isin(direct_variants)].sum())
    gene_rows = []
    for gene in sorted(set(baseline_gene) | set(final_gene)):
        gene_rows.append(
            {
                "signal_id": signal_id,
                "locus_id": signal_meta.locus_id,
                "gene_id": gene,
                "baseline_probability": float(baseline_gene.get(gene, 0.0)),
                "final_probability": float(final_gene.get(gene, 0.0)),
                "delta_probability": float(final_gene.get(gene, 0.0) - baseline_gene.get(gene, 0.0)),
            }
        )
    summary = {
        "signal_id": signal_id,
        "locus_id": signal_meta.locus_id,
        "component_index": int(signal_meta.component_index),
        "cs_id": signal_meta.cs_id,
        "cs_purity": float(signal_meta.cs_purity) if pd.notna(signal_meta.cs_purity) else math.nan,
        "retained_alpha_mass": float(signal_meta.retained_alpha_mass),
        "covered_alpha_mass": covered_alpha_mass,
        "unassigned_mass_candidate_missing": missing_alpha_mass,
        "direct_supported_alpha_mass": direct_mass,
        "top_gene_baseline": top_baseline,
        "top_gene_final": top_final,
        "top_gene_changed": bool(top_baseline != top_final),
        "tv_distance_baseline_final": tv,
        "js_divergence_baseline_final": js,
        "mean_abs_score_shift": float(
            np.average(
                np.abs(rows.final_score - rows.baseline_score),
                weights=np.maximum(rows.alpha_retained_norm, 1e-300),
            )
        ),
        "max_abs_score_shift": float(np.abs(rows.final_score - rows.baseline_score).max()),
        "status": "DIAGNOSTIC_ONLY_NOT_PERFORMANCE_EVALUATION",
    }
    return gene_rows, summary


def run_v3_gwas_integration_pilot(config: V3GwasInputs, command: list[str] | None = None) -> dict[str, Any]:
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model = V3ResidualModelArtifact.from_json(config.model)
    signal_qc = pd.read_parquet(config.signal_qc)
    pass_qc = signal_qc.loc[signal_qc.signal_qc_status.astype(str).eq("PASS")].copy()
    if config.max_signals is not None:
        pass_qc = pass_qc.head(config.max_signals)
    pass_signals = set(pass_qc.signal_id.astype(str))
    signal_alpha = pd.read_parquet(config.signal_alpha)
    signal_alpha = signal_alpha.loc[
        signal_alpha.signal_id.astype(str).isin(pass_signals)
        & signal_alpha.variant_qc_status.astype(str).eq("PASS")
        & pd.to_numeric(signal_alpha.alpha_retained_norm, errors="coerce").gt(0.0)
    ].copy()
    alpha_variants = set(signal_alpha.variant_id_grch38.astype(str))

    pair_outputs: list[pd.DataFrame] = []
    gene_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    candidate_pair_count = 0
    for path_file in sorted(Path(config.path_build_root).glob("locus_*/path_features.parquet")):
        candidates = aggregate_path_candidates(path_file)
        if candidates.empty:
            continue
        candidates = candidates.loc[candidates.variant_id.isin(alpha_variants)].copy()
        if candidates.empty:
            continue
        scored = score_v3_candidates(candidates, model)
        scored = _softmax_by_variant(scored, "baseline_score", "baseline_r_given_variant")
        scored["path_locus_dir"] = path_file.parent.name
        candidate_pair_count += len(scored)
        pair_outputs.append(scored)
        variants = set(scored.variant_id.astype(str))
        signal_subset = signal_alpha.loc[signal_alpha.variant_id_grch38.astype(str).isin(variants)]
        for signal_id, rows in signal_subset.groupby("signal_id", sort=False):
            meta = pass_qc.loc[pass_qc.signal_id.astype(str).eq(str(signal_id))]
            if meta.empty:
                continue
            genes, summary = _signal_rows(str(signal_id), rows, scored, meta.iloc[0])
            gene_rows.extend(genes)
            summaries.append(summary)

    if pair_outputs:
        pair_scores = pd.concat(pair_outputs, ignore_index=True)
    else:
        pair_scores = pd.DataFrame()
    signal_gene = pd.DataFrame(gene_rows)
    signal_summary = pd.DataFrame(summaries).drop_duplicates("signal_id")
    pair_scores.to_parquet(output / "v3_gwas_pair_score_decomposition.parquet", index=False)
    signal_gene.to_parquet(output / "v3_gwas_signal_gene_distribution.parquet", index=False)
    signal_summary.to_parquet(output / "v3_gwas_signal_summary.parquet", index=False)

    if signal_summary.empty:
        decision = {
            "overall_decision": "NO_GO",
            "status": "NO_EVALUABLE_SIGNALS",
            "main_failure_reasons": ["no signal had overlapping v3 candidate paths"],
        }
    else:
        decision = {
            "overall_decision": "DIAGNOSTIC_PASS",
            "status": "GWAS_LAYER_INTEGRATION_DIAGNOSTIC_ONLY",
            "claim_boundary": {
                "no_performance_claim": True,
                "not_a_calibrated_gwas_posterior": True,
                "encode_re2g_residual_used_as_element_gene_module": True,
            },
            "counts": {
                "pass_signals_requested": int(len(pass_qc)),
                "signals_evaluated": int(signal_summary.signal_id.nunique()),
                "candidate_pairs_scored": int(candidate_pair_count),
                "top_gene_changed_signals": int(signal_summary.top_gene_changed.sum()),
            },
            "diagnostics": {
                "median_tv_distance": float(signal_summary.tv_distance_baseline_final.median()),
                "median_js_divergence": float(signal_summary.js_divergence_baseline_final.median()),
                "median_direct_supported_alpha_mass": float(signal_summary.direct_supported_alpha_mass.median()),
                "median_covered_alpha_mass": float(signal_summary.covered_alpha_mass.median()),
            },
            "main_failure_reasons": [],
        }
    (output / "v3_gwas_integration_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report = f"""# 3D-RPFM v3 GWAS integration pilot

Decision: `{decision["overall_decision"]}`

This is a diagnostic integration of the frozen ENCODE-rE2G residual artifact
back into the 3D-RPFM SuSiE/path graph layer. It does not claim real GWAS target
assignment performance.

## Decision

```json
{json.dumps(decision, indent=2, sort_keys=True)}
```

## Signal summary preview

```text
{signal_summary.head(20).to_string(index=False) if not signal_summary.empty else "No evaluated signals."}
```
"""
    (output / "v3_gwas_integration_report.md").write_text(report, encoding="utf-8")
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": "3.0.0",
                "analysis": "v3_gwas_integration_pilot",
                "path_build_root": str(config.path_build_root),
                "max_signals": config.max_signals,
                "claim_boundary": "diagnostic_only_no_performance_claim",
            },
            input_paths=[config.signal_alpha, config.signal_qc, config.model],
            random_seed=20260628,
        ),
        output / "provenance.json",
    )
    script = Path(__file__).resolve().parents[3] / "workflow" / "scripts" / "run_v3_gwas_integration_pilot.py"
    if script.exists():
        scripts = output / "scripts"
        scripts.mkdir(exist_ok=True)
        shutil.copy2(script, scripts / script.name)
    freeze_path = output / "v3_gwas_integration_freeze_manifest.json"
    freeze = {
        "schema_version": "3.0.0",
        "freeze_id": "v3_gwas_integration_pilot_20260628",
        "created_at_utc": now_utc(),
        "files": [
            {
                "relative_path": path.relative_to(output).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in sorted(output.rglob("*"))
            if path.is_file() and path != freeze_path
        ],
    }
    freeze_path.write_text(
        json.dumps(freeze, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return decision
