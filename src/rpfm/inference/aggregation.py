from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from rpfm.errors import SchemaError, SignalQCError

from .context import context_support


DEFAULT_TOY_COEFFICIENTS = {
    "intercept": -0.25,
    "contact_log1p": 0.60,
    "enhancer_activity_log1p": 0.35,
    "promoter_activity_log1p": 0.25,
    "distance_log1p_abs": -0.08,
    "promoter_degree_percentile": -0.15,
    "coverage_score": 0.30,
    "assay_quality": 0.20,
}


@dataclass(frozen=True)
class LinearPathModel:
    model_type: str
    model_version: str
    coefficients: Mapping[str, float]
    temperature: float = 1.0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def toy(cls) -> "LinearPathModel":
        return cls("toy_fixed_linear", "1.0.0", dict(DEFAULT_TOY_COEFFICIENTS), 1.0)

    @classmethod
    def from_json(cls, path: str | Path) -> "LinearPathModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            model_type=str(payload["model_type"]),
            model_version=str(payload["model_version"]),
            coefficients={str(key): float(value) for key, value in payload["coefficients"].items()},
            temperature=float(payload.get("temperature", 1.0)),
        )


@dataclass(frozen=True)
class AggregatedPathScores:
    gene_scores: Mapping[str, Mapping[str, float]]
    context_scores: Mapping[str, Mapping[str, Mapping[str, float]]]
    diagnostics: Mapping[str, object]


def write_toy_model(path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(LinearPathModel.toy().to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _finite_feature(row: Mapping[str, object], name: str) -> float:
    value = row.get(name)
    if value is None:
        return 0.0
    numeric = float(value)
    if not math.isfinite(numeric):
        return 0.0
    return numeric


def _logsumexp(values: Sequence[float]) -> float:
    if not values:
        raise SignalQCError("logsumexp requires at least one path")
    maximum = max(values)
    return maximum + math.log(math.fsum(math.exp(value - maximum) for value in values))


def aggregate_path_scores(
    records: Iterable[Mapping[str, object]], model: LinearPathModel
) -> AggregatedPathScores:
    """Aggregate element-context scores to variant-gene utilities.

    Rows with missing coverage or zero projection weight are deliberately
    ignored, so adding an all-missing context cannot change gene mass.
    """

    required = {"variant_id_grch38", "element_id", "gene_id", "context_id", "projection_weight"}
    keyed: dict[tuple[str, str, str, str], dict[str, object]] = {}
    duplicate_count = 0
    ignored_missing_contexts = 0
    for original in records:
        missing = required.difference(original)
        if missing:
            raise SchemaError(f"path feature row missing: {', '.join(sorted(missing))}")
        row = dict(original)
        key = tuple(str(row[name]) for name in (
            "variant_id_grch38", "element_id", "gene_id", "context_id"
        ))
        if key in keyed:
            if keyed[key] != row:
                raise SchemaError(f"conflicting aggregated path row: {key}")
            duplicate_count += 1
            continue
        keyed[key] = row

    contributions: dict[tuple[str, str], list[tuple[str, float]]] = {}
    for key in sorted(keyed):
        row = keyed[key]
        covered = bool(row.get("coverage_binary", True))
        weight = float(row["projection_weight"])
        if not math.isfinite(weight) or weight < 0.0:
            raise SignalQCError(f"invalid projection weight for {key}: {weight}")
        if not covered or weight == 0.0:
            ignored_missing_contexts += 1
            continue
        score = float(model.coefficients.get("intercept", 0.0))
        for feature, coefficient in model.coefficients.items():
            if feature == "intercept":
                continue
            score += float(coefficient) * _finite_feature(row, feature)
        variant_id, _, gene_id, context_id = key
        contributions.setdefault((variant_id, gene_id), []).append(
            (context_id, math.log(weight) + score)
        )

    gene_scores: dict[str, dict[str, float]] = {}
    context_scores: dict[str, dict[str, dict[str, float]]] = {}
    for (variant_id, gene_id), values in sorted(contributions.items()):
        gene_scores.setdefault(variant_id, {})[gene_id] = _logsumexp(
            [value for _, value in values]
        )
        by_context: dict[str, list[float]] = {}
        for context_id, value in values:
            by_context.setdefault(context_id, []).append(value)
        collapsed = {context: _logsumexp(scores) for context, scores in by_context.items()}
        context_scores.setdefault(variant_id, {})[gene_id] = context_support(collapsed)
    return AggregatedPathScores(
        gene_scores={variant: dict(sorted(genes.items())) for variant, genes in sorted(gene_scores.items())},
        context_scores={
            variant: {gene: dict(sorted(contexts.items())) for gene, contexts in sorted(genes.items())}
            for variant, genes in sorted(context_scores.items())
        },
        diagnostics={
            "input_path_count": len(keyed) + duplicate_count,
            "unique_path_count": len(keyed),
            "exact_duplicate_count": duplicate_count,
            "ignored_missing_context_count": ignored_missing_contexts,
            "variant_gene_count": len(contributions),
        },
    )
