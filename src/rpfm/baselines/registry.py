from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BaselineSpec:
    name: str
    tier: str
    required_inputs: frozenset[str]


BASELINES = (
    BaselineSpec("nearest", "core_mandatory", frozenset({"gene_coordinates"})),
    BaselineSpec("distance", "core_mandatory", frozenset({"gene_coordinates"})),
    BaselineSpec("ABC", "core_mandatory", frozenset({"abc_scores"})),
    BaselineSpec("PIPxABC", "core_mandatory", frozenset({"variant_pip", "abc_scores"})),
    BaselineSpec(
        "PIPxABCxactivity",
        "core_mandatory",
        frozenset({"variant_pip", "abc_scores", "cell_activity"}),
    ),
    BaselineSpec("SuSiE", "core_mandatory", frozenset({"summary_stats", "ld"})),
    BaselineSpec("L2G", "overlap_mandatory", frozenset({"l2g_scores"})),
    BaselineSpec("PIPxL2G", "overlap_mandatory", frozenset({"variant_pip", "l2g_scores"})),
    BaselineSpec("cS2G", "overlap_mandatory", frozenset({"cs2g_scores"})),
    BaselineSpec("TGFM", "overlap_mandatory", frozenset({"tgfm_resources"})),
    BaselineSpec("cTWAS", "overlap_mandatory", frozenset({"ctwas_resources"})),
    BaselineSpec("FINEMAP", "sensitivity", frozenset({"summary_stats", "ld", "finemap_binary"})),
    BaselineSpec(
        "PolyFun", "sensitivity", frozenset({"polyfun_annotations", "summary_stats", "ld"})
    ),
)

