from __future__ import annotations

import json
import shutil
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rpfm.benchmark.v3 import _bootstrap_delta, _metric_table, decide_v3_gate
from rpfm.inference import LinearScoreModel, V3ResidualModelArtifact
from rpfm.inference.residual import (
    BASELINE_FEATURES,
    RESIDUAL_FEATURES,
    score_v3_candidates,
)
from rpfm.learning import OffsetLogisticRegression
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_encode_re2g_residual_20260628"
)
CRISPR_COMPARISON_BASE = (
    "https://raw.githubusercontent.com/EngreitzLab/CRISPR_comparison/main"
)
RESOURCES = (
    {
        "resource_id": "crispr_comparison_readme",
        "split": "documentation",
        "url": f"{CRISPR_COMPARISON_BASE}/resources/crispr_data/README.md",
        "filename": "CRISPR_comparison_crispr_data_README.md",
        "manual_only": False,
    },
    {
        "resource_id": "encode_re2g_training_k562",
        "split": "training_K562",
        "url": (
            f"{CRISPR_COMPARISON_BASE}/resources/crispr_data/"
            "EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz"
        ),
        "filename": "EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz",
        "manual_only": False,
    },
    {
        "resource_id": "encode_re2g_heldout_5_cell_types",
        "split": "heldout_5_cell_types",
        "url": (
            f"{CRISPR_COMPARISON_BASE}/resources/crispr_data/"
            "EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz"
        ),
        "filename": "EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz",
        "manual_only": False,
    },
    {
        "resource_id": "encode_re2g_cross_validated_predictions_synapse",
        "split": "optional_predictions",
        "url": "https://www.synapse.org/#!Synapse:syn53018671",
        "filename": "",
        "manual_only": True,
    },
)


@dataclass(frozen=True)
class EncodeR2GPaths:
    output_dir: Path
    downloads: Path
    logs: Path
    scripts: Path


def now_utc() -> str:
    return datetime.now(UTC).isoformat()


def ensure_layout(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> EncodeR2GPaths:
    root = Path(output_dir)
    paths = EncodeR2GPaths(
        output_dir=root,
        downloads=root / "downloads",
        logs=root / "logs",
        scripts=root / "scripts",
    )
    for path in (paths.output_dir, paths.downloads, paths.logs, paths.scripts):
        path.mkdir(parents=True, exist_ok=True)
    return paths


def download_encode_re2g_resources(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> pd.DataFrame:
    paths = ensure_layout(output_dir)
    rows: list[dict[str, Any]] = []
    for resource in RESOURCES:
        destination = paths.downloads / str(resource["filename"]) if resource["filename"] else None
        if resource["manual_only"]:
            rows.append(
                {
                    **resource,
                    "local_path": "",
                    "download_status": "manual_only_not_downloaded",
                    "bytes": 0,
                    "sha256": "",
                    "downloaded_at_utc": "",
                }
            )
            continue
        assert destination is not None
        if not destination.exists():
            with urllib.request.urlopen(str(resource["url"]), timeout=120) as response:
                data = response.read()
            destination.write_bytes(data)
        rows.append(
            {
                **resource,
                "local_path": str(destination),
                "download_status": "downloaded",
                "bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
                "downloaded_at_utc": now_utc(),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(paths.output_dir / "resource_manifest.tsv", sep="\t", index=False)
    return manifest


def _as_bool(value: object) -> bool:
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "t"}


def _read_resource(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", compression="gzip", low_memory=False)


def _element_id(frame: pd.DataFrame) -> pd.Series:
    return (
        frame.chrom.astype(str)
        + ":"
        + frame.chromStart.astype(str)
        + "-"
        + frame.chromEnd.astype(str)
    )


def parse_label_denominator(
    manifest: pd.DataFrame,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    paths = ensure_layout(output_dir)
    frames: list[pd.DataFrame] = []
    for row in manifest.itertuples(index=False):
        if getattr(row, "split") not in {"training_K562", "heldout_5_cell_types"}:
            continue
        raw = _read_resource(getattr(row, "local_path"))
        valid = raw.ValidConnection.map(_as_bool)
        regulated = raw.Regulated.map(_as_bool)
        significant = raw.Significant.map(_as_bool)
        abs_distance = pd.to_numeric(raw.distanceToTSS, errors="coerce").abs()
        label = regulated.astype(int)
        element_id = _element_id(raw)
        parsed = pd.DataFrame(
            {
                "split": getattr(row, "split"),
                "dataset": raw.Dataset.astype(str),
                "reference": raw.Reference.astype(str),
                "cell_type": raw.CellType.astype(str),
                "variant_id": element_id,
                "element_id": element_id,
                "chrom": raw.chrom.astype(str),
                "chromStart": pd.to_numeric(raw.chromStart, errors="coerce").astype("Int64"),
                "chromEnd": pd.to_numeric(raw.chromEnd, errors="coerce").astype("Int64"),
                "gene_id": raw.measuredGeneEnsemblId.astype(str).str.split(".").str[0],
                "gene_symbol": raw.measuredGeneSymbol.astype(str),
                "chrTSS": raw.chrTSS.astype(str),
                "startTSS": pd.to_numeric(raw.startTSS, errors="coerce").astype("Int64"),
                "distance_to_tss": pd.to_numeric(raw.distanceToTSS, errors="coerce"),
                "abs_distance_to_tss": abs_distance,
                "label": label,
                "label_status": np.where(label.eq(1), "positive", "assayed_nonhit"),
                "significant": significant,
                "effect_size": pd.to_numeric(raw.EffectSize, errors="coerce"),
                "p_value_adjusted": pd.to_numeric(raw.pValueAdjusted, errors="coerce"),
                "valid_connection": valid,
                "usable_for_training": valid,
                "H3K27ac_peak_overlap": pd.to_numeric(raw.H3K27ac_peak_overlap, errors="coerce").fillna(0.0),
                "H3K27ac_RPM": pd.to_numeric(raw["H3K27ac.RPM"], errors="coerce").fillna(0.0),
                "H3K27ac_percentile": pd.to_numeric(raw["H3K27ac.percentile"], errors="coerce").fillna(0.0),
                "DHS_RPM": pd.to_numeric(raw["DHS.RPM"], errors="coerce").fillna(0.0),
                "DHS_percentile": pd.to_numeric(raw["DHS.percentile"], errors="coerce").fillna(0.0),
                "CTCF_peak_overlap": pd.to_numeric(raw.CTCF_peak_overlap, errors="coerce").fillna(0.0),
                "H3K27me3_peak_overlap": pd.to_numeric(raw.H3K27me3_peak_overlap, errors="coerce").fillna(0.0),
                "H3K4me1_peak_overlap": pd.to_numeric(raw.H3K4me1_peak_overlap, errors="coerce").fillna(0.0),
                "PowerAtEffectSize10": pd.to_numeric(raw.PowerAtEffectSize10, errors="coerce").fillna(0.0),
                "PowerAtEffectSize15": pd.to_numeric(raw.PowerAtEffectSize15, errors="coerce").fillna(0.0),
                "PowerAtEffectSize20": pd.to_numeric(raw.PowerAtEffectSize20, errors="coerce").fillna(0.0),
                "PowerAtEffectSize25": pd.to_numeric(raw.PowerAtEffectSize25, errors="coerce").fillna(0.0),
                "PowerAtEffectSize50": pd.to_numeric(raw.PowerAtEffectSize50, errors="coerce").fillna(0.0),
                "element_chromatin_category": raw.elementChromatinCategory.astype(str),
            }
        )
        frames.append(parsed)
    if not frames:
        raise FileNotFoundError("No ENCODE-rE2G CRISPR denominator resources were downloaded")
    denominator = pd.concat(frames, ignore_index=True)
    denominator.to_parquet(paths.output_dir / "encode_re2g_label_denominator.parquet", index=False)
    denominator.to_csv(paths.output_dir / "encode_re2g_label_denominator.tsv", sep="\t", index=False)
    return denominator


def denominator_to_v3_candidates(denominator: pd.DataFrame) -> pd.DataFrame:
    values = denominator.loc[denominator.usable_for_training.fillna(False)].copy()
    values["ABC"] = np.nan
    values["promoter_overlap"] = values.abs_distance_to_tss.le(2_000)
    values["candidate_rank_by_distance"] = (
        values.groupby("variant_id", sort=False).abs_distance_to_tss.rank(
            method="first", ascending=True
        )
    )
    values["enhancer_activity_log1p"] = np.log1p(values.H3K27ac_RPM.clip(lower=0.0))
    values["promoter_activity_log1p"] = 0.0
    values["ccre_gene_link"] = values.H3K27ac_peak_overlap.gt(0).astype(float)
    values["enhancer_gene_link"] = (
        values.H3K27ac_peak_overlap.gt(0) | values.DHS_percentile.gt(0.5)
    ).astype(float)
    values["contact_log1p"] = 0.0
    values["coverage_score"] = values[
        [
            "PowerAtEffectSize10",
            "PowerAtEffectSize15",
            "PowerAtEffectSize20",
            "PowerAtEffectSize25",
            "PowerAtEffectSize50",
        ]
    ].max(axis=1)
    values["assay_quality"] = values.coverage_score.clip(0.0, 1.0)
    values["mapping_confidence"] = 1.0
    values["context_compatibility"] = 1.0
    values["evidence_conflict"] = (
        values.CTCF_peak_overlap.gt(0) | values.H3K27me3_peak_overlap.gt(0)
    ).astype(float)
    values["evidence_agreement"] = (
        values.H3K27ac_peak_overlap.gt(0).astype(float)
        + values.H3K4me1_peak_overlap.gt(0).astype(float)
        + values.DHS_percentile.gt(0.5).astype(float)
    ) / 3.0
    values["promoter_degree_percentile"] = (
        values.groupby("gene_id", sort=False).variant_id.transform("nunique").rank(pct=True)
    )
    return values


def _fit_logistic(features: pd.DataFrame, labels: pd.Series, seed: int) -> Pipeline:
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logistic",
                LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=seed),
            ),
        ]
    )
    model.fit(features, labels.astype(int))
    return model


def _linear_from_pipeline(model: Pipeline, feature_names: tuple[str, ...]) -> LinearScoreModel:
    scaler = model.named_steps["scaler"]
    logistic = model.named_steps["logistic"]
    return LinearScoreModel(
        feature_names=feature_names,
        coefficients=tuple(float(value) for value in logistic.coef_[0]),
        intercept=float(logistic.intercept_[0]),
        scaler_mean=tuple(float(value) for value in scaler.mean_),
        scaler_scale=tuple(float(value) for value in scaler.scale_),
    )


def _standardize(frame: pd.DataFrame, feature_names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = frame.loc[:, feature_names].astype(float).to_numpy()
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    return (matrix - mean) / scale, mean, scale


def _score_from_components(
    frame: pd.DataFrame,
    baseline_model: Pipeline,
    residual_model: OffsetLogisticRegression,
    residual_mean: np.ndarray,
    residual_scale: np.ndarray,
    *,
    baseline_features: tuple[str, ...],
    residual_features: tuple[str, ...],
) -> pd.DataFrame:
    scored = frame.copy()
    baseline_score = baseline_model.decision_function(scored.loc[:, baseline_features])
    residual_matrix = scored.loc[:, residual_features].astype(float).to_numpy()
    residual_matrix = (residual_matrix - residual_mean) / residual_scale
    gate = scored.direct_gate.astype(float).to_numpy()
    final_score = residual_model.decision_function(
        residual_matrix,
        offset=baseline_score,
        gate=gate,
    )
    scored["baseline_score"] = baseline_score
    scored["residual_delta"] = residual_model.intercept_ + residual_matrix @ residual_model.coef_
    scored["final_score"] = final_score
    scored.loc[scored.direct_gate.eq(0.0), "final_score"] = scored.loc[
        scored.direct_gate.eq(0.0), "baseline_score"
    ]
    return scored


def _prepare_training_frame(candidates: pd.DataFrame) -> pd.DataFrame:
    # score_v3_candidates already creates the complete feature contract and gate;
    # use it with the zero-residual artifact, then retrain models on those columns.
    scored = score_v3_candidates(candidates, V3ResidualModelArtifact.default())
    scored["label"] = scored.label.astype(int)
    return scored


def train_encode_re2g_v3(
    candidates: pd.DataFrame,
    *,
    seed: int = 20260628,
    residual_l2_penalty: float = 1.0,
) -> tuple[V3ResidualModelArtifact, pd.DataFrame, dict[str, Any]]:
    prepared = _prepare_training_frame(candidates)
    train = prepared.loc[prepared.split.eq("training_K562")].copy()
    if train.label.nunique() < 2:
        raise ValueError("training_K562 split must contain positives and negatives")
    baseline_features = tuple(name for name in BASELINE_FEATURES if name in train.columns)
    residual_features = tuple(name for name in RESIDUAL_FEATURES if name in train.columns)
    chromosomes = sorted(train.chrom.astype(str).unique())
    oof_frames: list[pd.DataFrame] = []
    for fold, chrom in enumerate(chromosomes):
        fit = train.loc[~train.chrom.astype(str).eq(chrom)].copy()
        valid = train.loc[train.chrom.astype(str).eq(chrom)].copy()
        if fit.label.nunique() < 2 or valid.label.nunique() < 2:
            continue
        baseline = _fit_logistic(fit.loc[:, baseline_features], fit.label, seed + fold)
        offset = baseline.decision_function(fit.loc[:, baseline_features])
        residual_x, mean, scale = _standardize(fit, residual_features)
        residual = OffsetLogisticRegression(
            l2_penalty=residual_l2_penalty,
            max_iter=1000,
        ).fit(
            residual_x,
            fit.label.to_numpy(int),
            offset=offset,
            gate=fit.direct_gate.to_numpy(float),
        )
        valid_scored = _score_from_components(
            valid,
            baseline,
            residual,
            mean,
            scale,
            baseline_features=baseline_features,
            residual_features=residual_features,
        )
        valid_scored["outer_fold_chromosome"] = chrom
        oof_frames.append(valid_scored)
    if not oof_frames:
        raise ValueError("no valid chromosome-held-out folds were available")
    oof = pd.concat(oof_frames, ignore_index=True)

    final_baseline = _fit_logistic(train.loc[:, baseline_features], train.label, seed)
    final_offset = final_baseline.decision_function(train.loc[:, baseline_features])
    residual_x, residual_mean, residual_scale = _standardize(train, residual_features)
    final_residual = OffsetLogisticRegression(
        l2_penalty=residual_l2_penalty,
        max_iter=1000,
    ).fit(
        residual_x,
        train.label.to_numpy(int),
        offset=final_offset,
        gate=train.direct_gate.to_numpy(float),
    )
    artifact = V3ResidualModelArtifact(
        baseline_model=_linear_from_pipeline(final_baseline, baseline_features),
        residual_model=LinearScoreModel(
            feature_names=residual_features,
            coefficients=tuple(float(value) for value in final_residual.coef_),
            intercept=float(final_residual.intercept_),
            scaler_mean=tuple(float(value) for value in residual_mean),
            scaler_scale=tuple(float(value) for value in residual_scale),
        ),
        residual_l2_penalty=residual_l2_penalty,
        softmax_temperature=1.0,
        training_split_fingerprints={
            "split": "training_K562_chromosome_held_out",
            "chromosomes": ",".join(chromosomes),
        },
        calibration_provenance={
            "calibration_status": "not_calibrated_residual_feasibility",
            "external_heldout_status": "heldout_5_cell_types_not_used_for_tuning",
        },
        no_leakage_statement=(
            "Baseline and residual models are fitted inside chromosome-held-out folds for OOF "
            "development metrics; the final artifact is fitted on all K562 training rows and "
            "evaluated on heldout_5_cell_types without tuning."
        ),
        benchmark_eligibility_flags={
            "training_resource": "EPCrisprBenchmark_combined_data.training_K562.GRCh38",
            "external_resource": "EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38",
            "task": "element_gene_residual_development_not_final_gwas_finemapping",
        },
    )
    diagnostics = {
        "training_rows": int(len(train)),
        "training_positive_rows": int(train.label.sum()),
        "oof_rows": int(len(oof)),
        "oof_positive_rows": int(oof.label.sum()),
        "fold_count": int(oof.outer_fold_chromosome.nunique()),
        "residual_converged": bool(final_residual.converged_),
        "direct_supported_pair_fraction_training": float(train.direct_gate.gt(0).mean()),
    }
    return artifact, oof, diagnostics


def _score_external(candidates: pd.DataFrame, artifact: V3ResidualModelArtifact) -> pd.DataFrame:
    heldout = candidates.loc[candidates.split.eq("heldout_5_cell_types")].copy()
    if heldout.empty:
        return heldout
    scored = score_v3_candidates(heldout, artifact)
    scored["label"] = scored.label.astype(int)
    scored["split"] = "heldout_5_cell_types"
    return scored


def _combined_metrics(oof: pd.DataFrame, heldout: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    oof = oof.copy()
    oof["split"] = "training_K562_oof"
    frames = [oof]
    if not heldout.empty:
        frames.append(heldout)
    all_metrics = []
    all_bootstrap = []
    decisions = {}
    for split, frame in pd.concat(frames, ignore_index=True).groupby("split", sort=False):
        metrics = _metric_table(frame)
        metrics.insert(0, "split", split)
        bootstrap = pd.concat(
            [
                _bootstrap_delta(frame, subset="all", replicates=500, seed=20260628),
                _bootstrap_delta(frame, subset="direct_supported", replicates=500, seed=20260629),
            ],
            ignore_index=True,
        )
        if not bootstrap.empty:
            bootstrap.insert(0, "split", split)
        decision = decide_v3_gate(frame, metrics.drop(columns=["split"]), bootstrap.drop(columns=["split"], errors="ignore"))
        decisions[str(split)] = decision
        all_metrics.append(metrics)
        all_bootstrap.append(bootstrap)
    combined_metrics = pd.concat(all_metrics, ignore_index=True)
    combined_bootstrap = pd.concat(all_bootstrap, ignore_index=True) if all_bootstrap else pd.DataFrame()
    primary = decisions.get("heldout_5_cell_types") or decisions.get("training_K562_oof")
    assert primary is not None
    primary = dict(primary)
    primary["split_decisions"] = decisions
    if "heldout_5_cell_types" not in decisions:
        primary["main_failure_reasons"] = list(primary.get("main_failure_reasons", [])) + [
            "external_heldout_5_cell_types_unavailable"
        ]
        primary["overall_decision"] = "PARTIAL_GO" if primary["overall_decision"] == "GO" else primary["overall_decision"]
    return combined_metrics, combined_bootstrap, primary


def freeze_output_manifest(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir)
    required = [
        "resource_manifest.tsv",
        "encode_re2g_label_denominator.parquet",
        "encode_re2g_training_candidates.parquet",
        "encode_re2g_heldout_candidates.parquet",
        "v3_encode_re2g_model_artifact.json",
        "v3_encode_re2g_oof_scores.parquet",
        "v3_encode_re2g_heldout_scores.parquet",
        "v3_encode_re2g_metric_by_method.parquet",
        "v3_encode_re2g_grouped_bootstrap.parquet",
        "v3_encode_re2g_gate_decision.json",
        "v3_encode_re2g_report.md",
        "provenance.json",
    ]
    files = []
    for name in required:
        path = root / name
        if path.exists():
            files.append({"relative_path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    payload = {
        "schema_version": "3.0.0",
        "created_at_utc": now_utc(),
        "freeze_id": "v3_encode_re2g_residual_20260628",
        "files": files,
        "policy": {
            "benchmark_role": "element_gene_residual_development_not_final_gwas_finemapping",
            "heldout_5_cell_types_not_used_for_tuning": True,
            "synapse_predictions": "manual_optional_not_required",
        },
    }
    (root / "v3_encode_re2g_freeze_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def write_report(
    output_dir: str | Path,
    diagnostics: dict[str, Any],
    metrics: pd.DataFrame,
    bootstrap: pd.DataFrame,
    decision: dict[str, Any],
) -> None:
    root = Path(output_dir)
    text = f"""# 3D-RPFM v3 ENCODE-rE2G residual benchmark scaffold

Decision: `{decision["overall_decision"]}`

## Scope

This scaffold uses the ENCODE/CRISPR-comparison element-gene denominator to
train and evaluate the v3 offset residual module. It is not the final GWAS
fine-mapping task.

## Diagnostics

```json
{json.dumps(diagnostics, indent=2, sort_keys=True)}
```

## Metrics

```text
{metrics.to_string(index=False)}
```

## Bootstrap

```text
{bootstrap.to_string(index=False) if len(bootstrap) else "No bootstrap rows."}
```

## Gate decision

```json
{json.dumps(decision, indent=2, sort_keys=True)}
```
"""
    (root / "v3_encode_re2g_report.md").write_text(text, encoding="utf-8")


def copy_script_snapshot(output_dir: str | Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    script = repo_root / "workflow" / "scripts" / "run_v3_encode_re2g_residual_scaffold.py"
    if script.exists():
        shutil.copy2(script, ensure_layout(output_dir).scripts / script.name)


def run_encode_re2g_residual_scaffold(
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seed: int = 20260628,
    residual_l2_penalty: float = 1.0,
    command: list[str] | None = None,
) -> dict[str, Any]:
    paths = ensure_layout(output_dir)
    (paths.output_dir / "README.md").write_text(
        "# 3D-RPFM v3 ENCODE-rE2G residual scaffold\n\n"
        "This run freezes the ENCODE/CRISPR-comparison label denominator, trains a "
        "baseline-plus-gated-residual offset model on K562, and evaluates heldout "
        "cell types without tuning.\n",
        encoding="utf-8",
    )
    manifest = download_encode_re2g_resources(paths.output_dir)
    denominator = parse_label_denominator(manifest, paths.output_dir)
    candidates = denominator_to_v3_candidates(denominator)
    training = candidates.loc[candidates.split.eq("training_K562")].copy()
    heldout_candidates = candidates.loc[candidates.split.eq("heldout_5_cell_types")].copy()
    training.to_parquet(paths.output_dir / "encode_re2g_training_candidates.parquet", index=False)
    heldout_candidates.to_parquet(paths.output_dir / "encode_re2g_heldout_candidates.parquet", index=False)
    artifact, oof, diagnostics = train_encode_re2g_v3(
        candidates,
        seed=seed,
        residual_l2_penalty=residual_l2_penalty,
    )
    heldout = _score_external(candidates, artifact)
    artifact.write_json(paths.output_dir / "v3_encode_re2g_model_artifact.json")
    oof.to_parquet(paths.output_dir / "v3_encode_re2g_oof_scores.parquet", index=False)
    heldout.to_parquet(paths.output_dir / "v3_encode_re2g_heldout_scores.parquet", index=False)
    metrics, bootstrap, decision = _combined_metrics(oof, heldout)
    metrics.to_parquet(paths.output_dir / "v3_encode_re2g_metric_by_method.parquet", index=False)
    bootstrap.to_parquet(paths.output_dir / "v3_encode_re2g_grouped_bootstrap.parquet", index=False)
    (paths.output_dir / "v3_encode_re2g_gate_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(paths.output_dir, diagnostics, metrics, bootstrap, decision)
    copy_script_snapshot(paths.output_dir)
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": "3.0.0",
                "seed": seed,
                "residual_l2_penalty": residual_l2_penalty,
                "benchmark_role": "ENCODE_rE2G_element_gene_residual_development",
            },
            input_paths=[
                paths.output_dir / "resource_manifest.tsv",
                paths.output_dir / "encode_re2g_label_denominator.parquet",
            ],
            random_seed=seed,
        ),
        paths.output_dir / "provenance.json",
    )
    freeze_output_manifest(paths.output_dir)
    return decision
