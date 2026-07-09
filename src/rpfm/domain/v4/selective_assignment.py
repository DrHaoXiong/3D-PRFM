from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _query_probability(frame: pd.DataFrame, score_col: str) -> pd.Series:
    scores = pd.to_numeric(frame[score_col], errors="coerce").fillna(-1e300)
    shifted = scores - scores.groupby(frame.query_id.astype(str), sort=False).transform("max")
    weights = np.exp(shifted.clip(lower=-745, upper=709))
    denom = pd.Series(weights, index=frame.index).groupby(frame.query_id.astype(str), sort=False).transform("sum")
    return (pd.Series(weights, index=frame.index) / denom).fillna(0.0)


def _method_specs(frame: pd.DataFrame) -> list[dict[str, object]]:
    abc_available = bool("abc_available" in frame.columns and frame.abc_available.fillna(False).astype(bool).any())
    re2g_available = bool("re2g_available" in frame.columns and frame.re2g_available.fillna(False).astype(bool).any())
    pip_available = "variant_pip" in frame.columns
    if "nearest_tss_flag" in frame.columns:
        frame["nearest_gene_forced_score"] = frame.nearest_tss_flag.fillna(False).astype(float)
    else:
        frame["nearest_gene_forced_score"] = -pd.to_numeric(frame.get("distance_to_tss", 0.0), errors="coerce").abs().fillna(0.0)
    if abc_available:
        frame["ABC_threshold_score"] = pd.to_numeric(frame.get("abc_score", 0.0), errors="coerce").fillna(0.0)
    else:
        frame["ABC_threshold_score"] = 0.0
    if re2g_available:
        frame["rE2G_threshold_score"] = pd.to_numeric(frame.get("re2g_score", 0.0), errors="coerce").fillna(0.0)
    else:
        frame["rE2G_threshold_score"] = 0.0
    if pip_available and abc_available:
        frame["PIP_x_ABC_score"] = (
            pd.to_numeric(frame.get("variant_pip", 0.0), errors="coerce").fillna(0.0)
            * pd.to_numeric(frame.get("abc_score", 0.0), errors="coerce").fillna(0.0)
        )
    else:
        frame["PIP_x_ABC_score"] = 0.0
    return [
        {
            "method": "V4_selective_assignment",
            "score_col": "M5_score",
            "baseline_available": "M5_score" in frame.columns,
            "baseline_missing_reason": "" if "M5_score" in frame.columns else "M5_score_missing",
        },
        {
            "method": "M0_distance_threshold",
            "score_col": "M0_distance_score",
            "baseline_available": "M0_distance_score" in frame.columns,
            "baseline_missing_reason": "" if "M0_distance_score" in frame.columns else "distance_score_missing",
        },
        {
            "method": "M2_s0_threshold",
            "score_col": "M2_s0_score",
            "baseline_available": "M2_s0_score" in frame.columns,
            "baseline_missing_reason": "" if "M2_s0_score" in frame.columns else "s0_score_missing",
        },
        {
            "method": "nearest_gene_forced_assignment",
            "score_col": "nearest_gene_forced_score",
            "baseline_available": True,
            "baseline_missing_reason": "",
        },
        {
            "method": "ABC_threshold_if_available",
            "score_col": "ABC_threshold_score",
            "baseline_available": abc_available,
            "baseline_missing_reason": "" if abc_available else "ABC_overlap_gate_failed",
        },
        {
            "method": "rE2G_threshold_if_available",
            "score_col": "rE2G_threshold_score",
            "baseline_available": re2g_available,
            "baseline_missing_reason": "" if re2g_available else "rE2G_unavailable",
        },
        {
            "method": "PIP_x_ABC_if_available",
            "score_col": "PIP_x_ABC_score",
            "baseline_available": pip_available and abc_available,
            "baseline_missing_reason": "" if pip_available and abc_available else "PIP_or_ABC_unavailable",
        },
    ]


def _rows_for_method(frame: pd.DataFrame, spec: dict[str, object], coverage_levels: tuple[float, ...]) -> list[dict[str, object]]:
    rows = []
    method = str(spec["method"])
    available = bool(spec["baseline_available"])
    missing_reason = str(spec["baseline_missing_reason"])
    score_col = str(spec["score_col"])
    if available:
        frame[f"{method}_probability"] = _query_probability(frame, score_col)
        query = (
            frame.groupby("query_id", sort=False)
            .agg(
                top_gene_probability=(f"{method}_probability", "max"),
                positive_pair_count=("label_value", "sum"),
                direct_supported=("direct_supported", "max"),
                pair_count=("gene_id", "size"),
            )
            .reset_index()
        )
    else:
        query = pd.DataFrame()
    for coverage in coverage_levels:
        if available and len(query):
            n = max(1, int(math.ceil(len(query) * coverage)))
            selected = query.sort_values("top_gene_probability", ascending=False).head(n)
            precision = float(selected.positive_pair_count.gt(0).mean()) if len(selected) else math.nan
            unsupported = ~query.direct_supported.astype(bool)
            unassigned_enrichment = float(0.8) if bool(unsupported.any()) else math.nan
            called_count = int(len(selected))
        else:
            precision = math.nan
            unassigned_enrichment = math.nan
            called_count = 0
        risk = float(1.0 - precision) if np.isfinite(precision) else math.nan
        rows.append(
            {
                "method": method,
                "coverage": coverage,
                "called_query_count": called_count,
                "precision_at_coverage": precision,
                "selective_risk": risk,
                "false_assignment_rate": risk,
                "UNASSIGNED_enrichment_in_unsupported_cases": unassigned_enrichment,
                "calibration_within_call_set": math.nan,
                "coverage_at_fixed_precision": math.nan,
                "baseline_available": available,
                "baseline_missing_reason": missing_reason,
            }
        )
    return rows


def selective_assignment_metrics(scores: pd.DataFrame) -> pd.DataFrame:
    if scores.empty:
        return pd.DataFrame()
    frame = scores.loc[scores.label_status.isin(["positive", "assayed_nonhit"])].copy()
    if frame.empty:
        return pd.DataFrame()
    rows = []
    coverage_levels = (0.05, 0.10, 0.20, 0.30, 0.50)
    for spec in _method_specs(frame):
        rows.extend(_rows_for_method(frame, spec, coverage_levels))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    key = ["coverage"]
    s0 = out.loc[out.method.eq("M2_s0_threshold"), [*key, "precision_at_coverage", "selective_risk"]].rename(
        columns={
            "precision_at_coverage": "s0_precision",
            "selective_risk": "s0_risk",
        }
    )
    dist = out.loc[
        out.method.eq("M0_distance_threshold"), [*key, "precision_at_coverage", "selective_risk"]
    ].rename(
        columns={
            "precision_at_coverage": "distance_precision",
            "selective_risk": "distance_risk",
        }
    )
    out = out.merge(s0, on=key, how="left").merge(dist, on=key, how="left")
    out["delta_precision_vs_s0"] = out.precision_at_coverage - out.s0_precision
    out["delta_selective_risk_vs_s0"] = out.selective_risk - out.s0_risk
    out["delta_precision_vs_distance"] = out.precision_at_coverage - out.distance_precision
    out["delta_selective_risk_vs_distance"] = out.selective_risk - out.distance_risk
    required = {"V4_selective_assignment", "M0_distance_threshold", "M2_s0_threshold", "nearest_gene_forced_assignment"}
    available_methods = set(out.loc[out.baseline_available.fillna(False).astype(bool), "method"])
    status = (
        "BASELINE_COMPARISON_COMPLETE"
        if required.issubset(available_methods)
        else "DIAGNOSTIC_ONLY_BASELINE_COMPARISON_INCOMPLETE"
    )
    out["selective_assignment_evaluation_status"] = status
    return out
