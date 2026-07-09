from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

from rpfm.inference import V3ResidualModelArtifact, score_v3_candidates
from rpfm.runtime import create_run_manifest, write_manifest


def _safe_auprc(labels: pd.Series, scores: pd.Series) -> float:
    valid = scores.notna() & np.isfinite(pd.to_numeric(scores, errors="coerce"))
    y = labels.loc[valid].astype(int).to_numpy()
    x = pd.to_numeric(scores.loc[valid], errors="coerce").to_numpy(float)
    if y.size == 0 or np.unique(y).size < 2:
        return math.nan
    return float(average_precision_score(y, x))


def _query_softmax(frame: pd.DataFrame, score_col: str) -> pd.Series:
    probabilities = pd.Series(np.nan, index=frame.index, dtype=float)
    scores = pd.to_numeric(frame[score_col], errors="coerce")
    for _, index in frame.groupby("variant_id", sort=False).groups.items():
        idx = list(index)
        raw = scores.loc[idx].to_numpy(float)
        finite = np.isfinite(raw)
        if not finite.any():
            continue
        shifted = raw[finite] - np.max(raw[finite])
        weights = np.exp(shifted)
        weights = weights / weights.sum()
        block = np.zeros(len(idx), dtype=float)
        block[finite] = weights
        probabilities.loc[idx] = block
    return probabilities


def _safe_log_loss(labels: pd.Series, probabilities: pd.Series) -> float:
    valid = probabilities.notna() & np.isfinite(pd.to_numeric(probabilities, errors="coerce"))
    y = labels.loc[valid].astype(int).to_numpy()
    p = pd.to_numeric(probabilities.loc[valid], errors="coerce").to_numpy(float)
    if y.size == 0 or np.unique(y).size < 2:
        return math.nan
    return float(log_loss(y, np.clip(p, 1e-12, 1.0 - 1e-12), labels=[0, 1]))


def _topk_proxy(frame: pd.DataFrame, score_col: str, k: int) -> float:
    positive_queries = frame.groupby("variant_id", sort=False).label.max()
    positive_queries = positive_queries.loc[positive_queries.eq(1)].index
    if len(positive_queries) == 0:
        return math.nan
    hits = 0
    evaluated = 0
    for _, group in frame.loc[frame.variant_id.isin(positive_queries)].groupby(
        "variant_id", sort=False
    ):
        scored = group.loc[pd.to_numeric(group[score_col], errors="coerce").notna()]
        if scored.empty:
            continue
        evaluated += 1
        hits += int(scored.sort_values(score_col, ascending=False).head(k).label.max() == 1)
    return hits / evaluated if evaluated else math.nan


def _metric_table(scored: pd.DataFrame) -> pd.DataFrame:
    values = scored.copy()
    if "label" not in values.columns:
        if "label_status" in values.columns:
            values["label"] = values.label_status.astype(str).eq("positive").astype(int)
        else:
            raise ValueError("v3 benchmark input requires label or label_status")
    values["baseline_probability"] = _query_softmax(values, "baseline_score")
    values["final_probability"] = _query_softmax(values, "final_score")
    rows: list[dict[str, Any]] = []
    for subset_name, subset in (
        ("all", values),
        ("direct_supported", values.loc[values.direct_gate.gt(0.0)]),
    ):
        if subset.empty:
            continue
        for method, score_col, prob_col in (
            ("baseline", "baseline_score", "baseline_probability"),
            ("baseline_plus_gated_residual", "final_score", "final_probability"),
        ):
            rows.append(
                {
                    "subset": subset_name,
                    "method": method,
                    "pair_count": int(len(subset)),
                    "query_count": int(subset.variant_id.nunique()),
                    "positive_pair_count": int(subset.label.sum()),
                    "auprc": _safe_auprc(subset.label, subset[score_col]),
                    "log_loss": _safe_log_loss(subset.label, subset[prob_col]),
                    "top1_recall_proxy": _topk_proxy(subset, score_col, 1),
                    "top3_recall_proxy": _topk_proxy(subset, score_col, 3),
                }
            )
    return pd.DataFrame(rows)


def _bootstrap_delta(
    scored: pd.DataFrame,
    *,
    subset: str,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    values = scored.loc[scored.direct_gate.gt(0.0)].copy() if subset == "direct_supported" else scored.copy()
    if values.empty:
        return pd.DataFrame()
    valid = values.loc[
        pd.to_numeric(values.baseline_score, errors="coerce").notna()
        & pd.to_numeric(values.final_score, errors="coerce").notna()
    ].copy()
    if valid.empty:
        return pd.DataFrame()
    labels = valid.label.astype(int)
    point = _safe_auprc(labels, valid.final_score) - _safe_auprc(labels, valid.baseline_score)
    groups = valid.variant_id.astype(str).unique()
    group_indices = {
        group: np.flatnonzero(valid.variant_id.astype(str).to_numpy() == group)
        for group in groups
    }
    rng = np.random.default_rng(seed)
    y = valid.label.astype(int).to_numpy()
    baseline = valid.baseline_score.to_numpy(float)
    final = valid.final_score.to_numpy(float)
    deltas: list[float] = []
    for _ in range(replicates):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        index = np.concatenate([group_indices[group] for group in sampled])
        sampled_labels = pd.Series(y[index])
        if sampled_labels.nunique() < 2:
            continue
        delta = _safe_auprc(sampled_labels, pd.Series(final[index])) - _safe_auprc(
            sampled_labels, pd.Series(baseline[index])
        )
        if np.isfinite(delta):
            deltas.append(float(delta))
    if deltas:
        low, high = np.quantile(np.asarray(deltas), [0.025, 0.975])
    else:
        low = math.nan
        high = math.nan
    return pd.DataFrame(
        [
            {
                "subset": subset,
                "comparison": "baseline_plus_gated_residual_vs_baseline",
                "point_delta_auprc": point,
                "ci95_low": float(low) if np.isfinite(low) else math.nan,
                "ci95_high": float(high) if np.isfinite(high) else math.nan,
                "valid_bootstrap_replicates": len(deltas),
                "query_count": int(valid.variant_id.nunique()),
                "pair_count": int(len(valid)),
            }
        ]
    )


def decide_v3_gate(
    scored: pd.DataFrame,
    metrics: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> dict[str, Any]:
    no_direct = scored.direct_gate.eq(0.0)
    no_direct_exact = bool(
        np.allclose(
            scored.loc[no_direct, "baseline_score"],
            scored.loc[no_direct, "final_score"],
            atol=0.0,
        )
    )
    direct_fraction = float(scored.direct_gate.gt(0.0).mean()) if len(scored) else 0.0
    all_rows = metrics.loc[metrics.subset.eq("all")]
    base = all_rows.loc[all_rows.method.eq("baseline"), "auprc"]
    final = all_rows.loc[all_rows.method.eq("baseline_plus_gated_residual"), "auprc"]
    global_noninferior = bool(len(base) and len(final) and final.iloc[0] >= base.iloc[0] - 1e-12)
    direct_boot = bootstrap.loc[bootstrap.subset.eq("direct_supported")]
    direct_ci_pass = bool(
        len(direct_boot)
        and direct_boot.ci95_low.notna().all()
        and direct_boot.ci95_low.gt(0.0).all()
    )
    all_boot = bootstrap.loc[bootstrap.subset.eq("all")]
    all_ci_pass = bool(
        len(all_boot)
        and all_boot.ci95_low.notna().all()
        and all_boot.ci95_low.gt(0.0).all()
    )
    if no_direct_exact and global_noninferior and (direct_ci_pass or all_ci_pass):
        decision = "GO"
    elif no_direct_exact and global_noninferior and direct_fraction > 0.0:
        decision = "PARTIAL_GO"
    else:
        decision = "NO_GO"
    reasons: list[str] = []
    if not no_direct_exact:
        reasons.append("no_direct_candidates_changed_by_residual_path")
    if not global_noninferior:
        reasons.append("global_performance_not_noninferior_to_baseline")
    if not (direct_ci_pass or all_ci_pass):
        reasons.append("grouped_bootstrap_ci_does_not_exclude_zero")
    if direct_fraction == 0.0:
        reasons.append("direct_supported_coverage_is_zero")
    return {
        "schema_version": "3.0.0",
        "overall_decision": decision,
        "decision_scope": "v3_pre_registered_residual_feasibility",
        "criteria": {
            "no_direct_exact_baseline": no_direct_exact,
            "global_noninferior_to_baseline": global_noninferior,
            "direct_or_global_ci_pass": direct_ci_pass or all_ci_pass,
            "direct_supported_pair_fraction": direct_fraction,
        },
        "main_failure_reasons": reasons,
        "claim_boundary": {
            "no_paper_performance_claim_without_external_heldout": True,
            "residual_is_incremental_over_frozen_baseline": True,
            "not_a_calibrated_triplet_posterior": True,
        },
    }


def write_v3_report(
    metrics: pd.DataFrame,
    bootstrap: pd.DataFrame,
    decision: dict[str, Any],
    output_dir: str | Path,
) -> None:
    root = Path(output_dir)
    metric_text = metrics.to_string(index=False) if len(metrics) else "No metrics."
    bootstrap_text = bootstrap.to_string(index=False) if len(bootstrap) else "No bootstrap rows."
    reasons = decision.get("main_failure_reasons", [])
    reason_text = "\n".join(f"- {reason}" for reason in reasons) if reasons else "- None."
    text = f"""# 3D-RPFM v3 residual feasibility report

Decision: `{decision["overall_decision"]}`

## Claim boundary

- This run evaluates a baseline-plus-gated-residual scoring object.
- It does not train or claim calibrated GWAS target posterior probability by itself.
- No-direct candidates must remain exactly equal to the frozen baseline.

## Metrics

```text
{metric_text}
```

## Grouped bootstrap

```text
{bootstrap_text}
```

## Failure reasons

{reason_text}
"""
    (root / "v3_residual_feasibility_report.md").write_text(text, encoding="utf-8")


def _read_frame(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    separator = "\t" if path.suffix in {".tsv", ".txt"} else ","
    return pd.read_csv(path, sep=separator)


def run_v3_residual_benchmark(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    model_path: str | Path | None = None,
    bootstrap_replicates: int = 500,
    seed: int = 20260628,
    command: list[str] | None = None,
) -> dict[str, Any]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = Path(input_path)
    frame = _read_frame(path)
    model = V3ResidualModelArtifact.from_json(model_path) if model_path else V3ResidualModelArtifact.default()
    scored = score_v3_candidates(frame, model)
    if "label" not in scored.columns:
        if "label_status" in scored.columns:
            scored["label"] = scored.label_status.astype(str).eq("positive").astype(int)
        else:
            raise ValueError("v3 residual benchmark requires label or label_status")
    scored.to_parquet(root / "v3_score_decomposition.parquet", index=False)
    metrics = _metric_table(scored)
    metrics.to_parquet(root / "v3_metric_by_method.parquet", index=False)
    bootstrap = pd.concat(
        [
            _bootstrap_delta(scored, subset="all", replicates=bootstrap_replicates, seed=seed),
            _bootstrap_delta(
                scored,
                subset="direct_supported",
                replicates=bootstrap_replicates,
                seed=seed + 1,
            ),
        ],
        ignore_index=True,
    )
    bootstrap.to_parquet(root / "v3_grouped_bootstrap.parquet", index=False)
    decision = decide_v3_gate(scored, metrics, bootstrap)
    decision["bootstrap_replicates_requested"] = bootstrap_replicates
    decision["random_seed"] = seed
    (root / "v3_gate_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    model.write_json(root / "v3_model_artifact.json")
    write_v3_report(metrics, bootstrap, decision, root)
    input_paths = [path]
    if model_path is not None:
        input_paths.append(Path(model_path))
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": "3.0.0",
                "model_type": model.model_type,
                "bootstrap_replicates": bootstrap_replicates,
                "seed": seed,
                "no_training": True,
            },
            input_paths=input_paths,
            random_seed=seed,
        ),
        root / "provenance.json",
    )
    return decision
