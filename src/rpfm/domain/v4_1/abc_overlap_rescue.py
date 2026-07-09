from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import V41IdentifiabilityDataRescueConfig
from .coordinate_harmonization import parse_interval
from .denominator_builder import V41BaseTables


def _abc_files_for_context(root: Path, contexts: set[str]) -> list[Path]:
    if not root.exists():
        return []
    files = sorted(root.rglob("EnhancerPredictionsFull.txt"))
    selected = []
    lower_contexts = {c.lower() for c in contexts if c and c.lower() != "unknown"}
    for path in files:
        text = path.as_posix().lower()
        if any(context in text for context in lower_contexts):
            selected.append(path)
    return selected


def _candidate_interval_frame(tables: V41BaseTables) -> pd.DataFrame:
    labels = tables.label_registry.loc[
        :,
        ["pair_id", "query_id", "element_id", "gene_id", "gene_symbol", "label_status", "cell_context"],
    ].copy()
    coords = labels.element_id.map(parse_interval)
    labels["abc_chr"] = [c[0] for c in coords]
    labels["abc_start"] = [c[1] for c in coords]
    labels["abc_end"] = [c[2] for c in coords]
    labels["gene_symbol_upper"] = labels.gene_symbol.astype(str).str.upper()
    labels = labels.loc[
        labels.abc_chr.ne("")
        & labels.abc_start.notna()
        & labels.abc_end.notna()
        & labels.gene_symbol_upper.ne("")
    ].copy()
    labels["abc_start"] = labels.abc_start.astype(int)
    labels["abc_end"] = labels.abc_end.astype(int)
    return labels


def _read_abc_matches(path: Path, candidates: pd.DataFrame) -> pd.DataFrame:
    if candidates.empty:
        return pd.DataFrame()
    symbols = set(candidates.gene_symbol_upper)
    chroms = set(candidates.abc_chr)
    rows = []
    usecols = ["chr", "start", "end", "name", "TargetGene", "ABC.Score", "CellType"]
    for chunk in pd.read_csv(path, sep="\t", usecols=usecols, chunksize=100_000):
        chunk = chunk.loc[
            chunk["TargetGene"].astype(str).str.upper().isin(symbols)
            & chunk["chr"].astype(str).isin(chroms)
        ].copy()
        if chunk.empty:
            continue
        chunk["gene_symbol_upper"] = chunk["TargetGene"].astype(str).str.upper()
        chunk["start"] = pd.to_numeric(chunk["start"], errors="coerce")
        chunk["end"] = pd.to_numeric(chunk["end"], errors="coerce")
        merged = candidates.merge(
            chunk,
            left_on=["abc_chr", "gene_symbol_upper"],
            right_on=["chr", "gene_symbol_upper"],
            how="inner",
        )
        if merged.empty:
            continue
        overlap = merged.abc_start.lt(merged.end) & merged.abc_end.gt(merged.start)
        matched = merged.loc[overlap].copy()
        if matched.empty:
            continue
        matched["abc_source_file"] = str(path)
        rows.append(
            matched.loc[
                :,
                [
                    "pair_id",
                    "query_id",
                    "gene_id",
                    "element_id",
                    "ABC.Score",
                    "CellType",
                    "abc_source_file",
                ],
            ].rename(columns={"ABC.Score": "abc_score", "CellType": "abc_context"})
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def rescue_abc_overlap(
    config: V41IdentifiabilityDataRescueConfig,
    tables: V41BaseTables,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = tables.label_registry.loc[
        :,
        ["pair_id", "query_id", "gene_id", "element_id", "label_status", "cell_context"],
    ].copy()
    base["abc_available"] = False
    base["abc_score"] = np.nan
    base["abc_rank"] = np.nan
    base["abc_context"] = ""
    base["abc_match_strategy"] = ""
    base["abc_missing_reason"] = "abc_resource_not_scanned"
    base["abc_true_zero_if_known"] = False
    base["candidate_universe_compatible"] = True
    if config.abc_root is None or not config.abc_root.exists():
        summary = _abc_summary(base, config, "FAIL", ["abc_root_missing"])
        return summary, base

    candidates = _candidate_interval_frame(tables)
    files = _abc_files_for_context(config.abc_root, set(base.cell_context.astype(str)))
    matches = []
    for path in files:
        matches.append(_read_abc_matches(path, candidates))
    matched = pd.concat([m for m in matches if not m.empty], ignore_index=True) if matches else pd.DataFrame()
    if not matched.empty:
        matched["abc_score"] = pd.to_numeric(matched["abc_score"], errors="coerce").fillna(0.0)
        best = (
            matched.sort_values("abc_score", ascending=False)
            .drop_duplicates("pair_id")
            .loc[:, ["pair_id", "abc_score", "abc_context", "abc_source_file"]]
        )
        base = base.merge(best, on="pair_id", how="left", suffixes=("", "_rescued"))
        base["abc_available"] = base.abc_score_rescued.notna()
        base["abc_score"] = base.abc_score_rescued
        base["abc_context"] = base.abc_context_rescued.fillna("")
        base["abc_match_strategy"] = np.where(
            base.abc_available, "coordinate_overlap_element_gene_symbol_context", ""
        )
        base["abc_missing_reason"] = np.where(base.abc_available, "", "no_context_compatible_coordinate_overlap")
        base = base.drop(columns=[c for c in ("abc_score_rescued", "abc_context_rescued") if c in base.columns])
        base["abc_rank"] = (
            base.groupby("query_id", sort=False).abc_score.rank(method="dense", ascending=False)
            if bool(base.abc_available.any())
            else np.nan
        )
    else:
        base["abc_missing_reason"] = "no_abc_overlap_match_found_after_context_scan"
    reasons = []
    supervised = base.loc[base.label_status.isin(["positive", "assayed_nonhit"])]
    available_fraction = float(supervised.abc_available.mean()) if len(supervised) else 0.0
    if available_fraction < config.min_abc_available_fraction:
        reasons.append("abc_available_fraction_below_threshold")
    if supervised.loc[supervised.label_status.eq("positive"), "abc_available"].sum() == 0:
        reasons.append("abc_missing_in_positives")
    if supervised.loc[supervised.label_status.eq("assayed_nonhit"), "abc_available"].sum() == 0:
        reasons.append("abc_missing_in_assayed_nonhits")
    status = "PASS" if not reasons else "FAIL"
    summary = _abc_summary(base, config, status, reasons)
    return summary, base


def _abc_summary(pair_registry: pd.DataFrame, config: V41IdentifiabilityDataRescueConfig, status: str, reasons: list[str]) -> pd.DataFrame:
    supervised = pair_registry.loc[pair_registry.label_status.isin(["positive", "assayed_nonhit"])]
    rows = [
        {
            "summary_scope": "all_supervised",
            "abc_available_fraction_all": float(supervised.abc_available.mean()) if len(supervised) else 0.0,
            "abc_available_fraction_positive": float(
                supervised.loc[supervised.label_status.eq("positive"), "abc_available"].mean()
            )
            if bool(supervised.label_status.eq("positive").any())
            else 0.0,
            "abc_available_fraction_nonhit": float(
                supervised.loc[supervised.label_status.eq("assayed_nonhit"), "abc_available"].mean()
            )
            if bool(supervised.label_status.eq("assayed_nonhit").any())
            else 0.0,
            "abc_available_fraction_by_dataset": "",
            "abc_available_fraction_by_context": "",
            "abc_overlap_gate_status": status,
            "failure_reasons": ";".join(reasons),
            "threshold": config.min_abc_available_fraction,
        }
    ]
    if "cell_context" in supervised.columns and not supervised.empty:
        for context, group in supervised.groupby("cell_context", sort=False):
            rows.append(
                {
                    "summary_scope": f"context:{context}",
                    "abc_available_fraction_all": float(group.abc_available.mean()),
                    "abc_available_fraction_positive": float(
                        group.loc[group.label_status.eq("positive"), "abc_available"].mean()
                    )
                    if bool(group.label_status.eq("positive").any())
                    else 0.0,
                    "abc_available_fraction_nonhit": float(
                        group.loc[group.label_status.eq("assayed_nonhit"), "abc_available"].mean()
                    )
                    if bool(group.label_status.eq("assayed_nonhit").any())
                    else 0.0,
                    "abc_available_fraction_by_dataset": "",
                    "abc_available_fraction_by_context": str(context),
                    "abc_overlap_gate_status": status,
                    "failure_reasons": ";".join(reasons),
                    "threshold": config.min_abc_available_fraction,
                }
            )
    return pd.DataFrame(rows)
