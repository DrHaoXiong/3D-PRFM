from __future__ import annotations

import pandas as pd

from .config import V41IdentifiabilityDataRescueConfig


def build_direct_supported_multigene(
    config: V41IdentifiabilityDataRescueConfig,
    pair_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if pair_frame.empty:
        empty = pd.DataFrame(
            [
                {
                    "query_count": 0,
                    "claim_eligible_query_count": 0,
                    "median_candidates_per_query": 0.0,
                    "direct_supported_query_fraction": 0.0,
                    "positive_pair_count": 0,
                    "assayed_nonhit_pair_count": 0,
                    "claim_eligible": False,
                    "failure_reasons": "empty_pair_frame",
                }
            ]
        )
        return pd.DataFrame(), empty
    frame = pair_frame.copy()
    for name in ("contact_available", "variant_effect_available", "abc_available"):
        if name not in frame.columns:
            frame[name] = False
        frame[name] = frame[name].fillna(False).astype(bool)
    frame["direct_supported"] = frame.contact_available | frame.variant_effect_available
    rows = []
    for query_id, group in frame.groupby("query_id", sort=False):
        supervised = group.loc[group.label_status.isin(["positive", "assayed_nonhit"])]
        candidate_count = int(group.gene_id.nunique())
        direct_count = int(group.loc[group.direct_supported].gene_id.nunique())
        variant_count = int(group.loc[group.variant_effect_available].gene_id.nunique())
        positive_count = int(supervised.label_status.eq("positive").sum())
        nonhit_count = int(supervised.label_status.eq("assayed_nonhit").sum())
        median_candidates = float(candidate_count)
        reasons = []
        if candidate_count < 2:
            reasons.append("candidate_gene_count_lt_2")
        if positive_count == 0:
            reasons.append("no_positive_pair")
        if direct_count == 0:
            reasons.append("no_direct_supported_candidate")
        if nonhit_count == 0:
            reasons.append("no_assayed_nonhit_same_denominator")
        top1_interpretable = median_candidates > 1.0
        claim_eligible = not reasons and top1_interpretable
        rows.append(
            {
                "query_id": str(query_id),
                "candidate_gene_count": candidate_count,
                "direct_supported_candidate_count": direct_count,
                "variant_effect_supported_candidate_count": variant_count,
                "positive_count": positive_count,
                "assayed_nonhit_count": nonhit_count,
                "abc_available_fraction": float(group.abc_available.mean()) if len(group) else 0.0,
                "contact_available_fraction": float(group.contact_available.mean()) if len(group) else 0.0,
                "variant_effect_available_fraction": float(group.variant_effect_available.mean()) if len(group) else 0.0,
                "median_candidates_per_query": median_candidates,
                "top1_metric_interpretable": top1_interpretable,
                "claim_eligible": claim_eligible,
                "exclusion_reason": ";".join(reasons),
            }
        )
    registry = pd.DataFrame(rows)
    claim = registry.claim_eligible.fillna(False).astype(bool)
    summary = pd.DataFrame(
        [
            {
                "query_count": int(len(registry)),
                "claim_eligible_query_count": int(claim.sum()),
                "median_candidates_per_query": float(registry.candidate_gene_count.median()) if len(registry) else 0.0,
                "direct_supported_query_fraction": float(registry.direct_supported_candidate_count.gt(0).mean())
                if len(registry)
                else 0.0,
                "positive_pair_count": int(registry.positive_count.sum()) if len(registry) else 0,
                "assayed_nonhit_pair_count": int(registry.assayed_nonhit_count.sum()) if len(registry) else 0,
                "claim_eligible": bool(
                    int(claim.sum()) >= config.min_pair_query_count
                    and float(registry.direct_supported_candidate_count.gt(0).mean())
                    >= config.min_direct_supported_query_fraction
                )
                if len(registry)
                else False,
                "failure_reasons": ""
                if bool(claim.any())
                else "no_claim_eligible_direct_supported_multigene_queries",
            }
        ]
    )
    return registry, summary
