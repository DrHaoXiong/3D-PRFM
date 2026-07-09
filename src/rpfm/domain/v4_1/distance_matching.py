from __future__ import annotations

import numpy as np
import pandas as pd

from .config import V41IdentifiabilityDataRescueConfig

DISTANCE_BINS = [10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, np.inf]
DISTANCE_BIN_LABELS = ["10-25kb", "25-50kb", "50-100kb", "100-250kb", "250-500kb", "500kb-1Mb", ">1Mb"]


def build_distance_matched_distal(
    config: V41IdentifiabilityDataRescueConfig,
    pair_frame: pd.DataFrame,
    *,
    ratio: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if pair_frame.empty:
        return pd.DataFrame(), _empty_summary(config, ratio)
    frame = pair_frame.loc[pair_frame.label_status.isin(["positive", "assayed_nonhit"])].copy()
    distance = pd.to_numeric(frame.distance_to_tss, errors="coerce").abs()
    frame["distance_abs"] = distance
    frame["distance_bin"] = pd.cut(
        distance,
        bins=DISTANCE_BINS,
        labels=DISTANCE_BIN_LABELS,
        include_lowest=True,
        right=False,
    ).astype(str)
    promoter = frame.get("is_promoter_proximal", False)
    promoter = promoter.fillna(False).astype(bool) if hasattr(promoter, "fillna") else False
    eligible = frame.get("is_distal", False).fillna(False).astype(bool) & ~promoter & distance.notna() & distance.ge(10_000)
    frame = frame.loc[eligible & frame.distance_bin.ne("nan")].copy()
    rng = np.random.default_rng(config.seed)
    selected = []
    summary_rows = []
    for bin_name, group in frame.groupby("distance_bin", sort=False):
        positives = group.loc[group.label_status.eq("positive")]
        nonhits = group.loc[group.label_status.eq("assayed_nonhit")]
        used: set[str] = set()
        positive_ids: list[str] = []
        nonhit_ids: list[str] = []
        for positive in positives.itertuples(index=False):
            pool = nonhits.loc[~nonhits.pair_id.astype(str).isin(used)]
            preferred = pool.loc[
                pool.dataset_id.eq(positive.dataset_id)
                & pool.cell_context.eq(positive.cell_context)
                & pool.query_id.eq(positive.query_id)
            ]
            if preferred.empty:
                preferred = pool.loc[pool.dataset_id.eq(positive.dataset_id) & pool.cell_context.eq(positive.cell_context)]
            if preferred.empty:
                preferred = pool
            if preferred.empty:
                continue
            take = min(ratio, len(preferred))
            sampled = preferred.loc[rng.choice(preferred.index.to_numpy(), size=take, replace=False)]
            positive_ids.append(str(positive.pair_id))
            nonhit_ids.extend(sampled.pair_id.astype(str).tolist())
            used.update(sampled.pair_id.astype(str).tolist())
        ids = set(positive_ids) | set(nonhit_ids)
        subset = group.loc[group.pair_id.astype(str).isin(ids)].copy()
        if not subset.empty:
            subset["match_role"] = np.where(subset.label_status.eq("positive"), "positive", "matched_nonhit")
            subset["match_set"] = str(bin_name)
            selected.append(subset)
        summary_rows.append(
            {
                "distance_bin": str(bin_name),
                "positive_count": int(len(positives)),
                "available_nonhit_count": int(len(nonhits)),
                "matched_nonhit_count": int(len(nonhit_ids)),
                "unmatched_positive_count": int(len(positives) - len(set(positive_ids))),
                "dataset_count": int(group.dataset_id.nunique()),
                "context_count": int(group.cell_context.nunique()),
                "query_count": int(group.query_id.nunique()),
                "matching_ratio": ratio,
                "matching_status": "MATCHED" if positive_ids and nonhit_ids else "NOT_EVALUABLE",
                "claim_eligible": False,
            }
        )
    pairs = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()
    summary = pd.DataFrame(summary_rows) if summary_rows else _empty_summary(config, ratio)
    matched_positive = int(pairs.label_status.eq("positive").sum()) if not pairs.empty else 0
    matched_nonhit = int(pairs.label_status.eq("assayed_nonhit").sum()) if not pairs.empty else 0
    query_count = int(pairs.query_id.nunique()) if not pairs.empty else 0
    claim = (
        matched_positive >= config.min_distance_matched_positive_count
        and matched_nonhit >= config.min_distance_matched_nonhit_count
        and query_count >= config.min_distance_matched_query_count
    )
    if not summary.empty:
        summary["claim_eligible"] = claim
    return pairs, summary


def _empty_summary(config: V41IdentifiabilityDataRescueConfig, ratio: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "distance_bin": "all",
                "positive_count": 0,
                "available_nonhit_count": 0,
                "matched_nonhit_count": 0,
                "unmatched_positive_count": 0,
                "dataset_count": 0,
                "context_count": 0,
                "query_count": 0,
                "matching_ratio": ratio,
                "matching_status": "NOT_EVALUABLE",
                "claim_eligible": False,
            }
        ]
    )
