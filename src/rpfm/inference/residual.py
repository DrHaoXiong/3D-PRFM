from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from rpfm.errors import SchemaError, SignalQCError

from .distributions import temperature_softmax


SCHEMA_VERSION = "3.0.0"
MODEL_TYPE = "rpfm_v3_baseline_plus_gated_residual"

BASELINE_FEATURES = (
    "distance_log1p_abs",
    "distance_rank",
    "nearest_tss",
    "promoter_overlap",
    "within_2kb_tss",
    "promoter_proximal",
    "abc_score",
    "abc_missing",
    "abc_rank",
    "abc_relative_to_max",
    "baseline_minus_max_competitor",
    "baseline_rank_normalized",
    "baseline_top1_top2_gap",
)

RESIDUAL_FEATURES = (
    "contact_log1p",
    "pchic_score",
    "hic_score",
    "hichip_score",
    "ccre_gene_link",
    "enhancer_gene_link",
    "enhancer_activity_log1p",
    "promoter_activity_log1p",
    "direct_evidence_source_count",
    "evidence_agreement",
    "contact_relative_rank",
    "activity_relative_rank",
    "promoter_degree_percentile",
    "coverage_score",
    "assay_quality",
    "mapping_confidence",
    "context_compatibility",
    "evidence_conflict",
)

DEFAULT_BASELINE_COEFFICIENTS = {
    "distance_log1p_abs": -0.20,
    "distance_rank": -0.10,
    "nearest_tss": 0.35,
    "promoter_overlap": 0.40,
    "within_2kb_tss": 0.30,
    "promoter_proximal": 0.15,
    "abc_score": 1.00,
    "abc_missing": -0.05,
    "abc_rank": -0.05,
    "abc_relative_to_max": 0.20,
    "baseline_minus_max_competitor": 0.10,
    "baseline_rank_normalized": -0.05,
    "baseline_top1_top2_gap": 0.05,
}

DEFAULT_RESIDUAL_COEFFICIENTS = {name: 0.0 for name in RESIDUAL_FEATURES}


@dataclass(frozen=True)
class LinearScoreModel:
    feature_names: tuple[str, ...]
    coefficients: tuple[float, ...]
    intercept: float = 0.0
    scaler_mean: tuple[float, ...] = ()
    scaler_scale: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if len(self.feature_names) != len(self.coefficients):
            raise ValueError("feature_names and coefficients must have identical lengths")
        if self.scaler_mean and len(self.scaler_mean) != len(self.feature_names):
            raise ValueError("scaler_mean must match feature_names length")
        if self.scaler_scale and len(self.scaler_scale) != len(self.feature_names):
            raise ValueError("scaler_scale must match feature_names length")

    @classmethod
    def from_coefficients(
        cls,
        coefficients: Mapping[str, float],
        *,
        intercept: float = 0.0,
        feature_names: Sequence[str] | None = None,
    ) -> "LinearScoreModel":
        names = tuple(feature_names or coefficients.keys())
        return cls(
            feature_names=names,
            coefficients=tuple(float(coefficients.get(name, 0.0)) for name in names),
            intercept=float(intercept),
        )

    def design_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        values = []
        for name in self.feature_names:
            if name in frame.columns:
                values.append(pd.to_numeric(frame[name], errors="coerce").fillna(0.0))
            else:
                values.append(pd.Series(0.0, index=frame.index))
        matrix = np.column_stack([series.to_numpy(float) for series in values])
        if self.scaler_mean:
            mean = np.asarray(self.scaler_mean, dtype=float)
            scale = np.asarray(self.scaler_scale or (1.0,) * len(self.feature_names), dtype=float)
            scale = np.where(scale == 0.0, 1.0, scale)
            matrix = (matrix - mean) / scale
        return matrix

    def score_frame(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = self.design_matrix(frame)
        coefficients = np.asarray(self.coefficients, dtype=float)
        return self.intercept + matrix @ coefficients

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "LinearScoreModel":
        return cls(
            feature_names=tuple(str(value) for value in payload["feature_names"]),
            coefficients=tuple(float(value) for value in payload["coefficients"]),
            intercept=float(payload.get("intercept", 0.0)),
            scaler_mean=tuple(float(value) for value in payload.get("scaler_mean", ())),
            scaler_scale=tuple(float(value) for value in payload.get("scaler_scale", ())),
        )


@dataclass(frozen=True)
class V3ResidualModelArtifact:
    baseline_model: LinearScoreModel
    residual_model: LinearScoreModel
    schema_version: str = SCHEMA_VERSION
    model_type: str = MODEL_TYPE
    gate_definition_version: str = "deterministic_direct_evidence_v1"
    residual_l2_penalty: float = 1.0
    softmax_temperature: float = 1.0
    training_split_fingerprints: Mapping[str, str] = field(default_factory=dict)
    calibration_provenance: Mapping[str, object] = field(default_factory=dict)
    input_checksums: Mapping[str, str] = field(default_factory=dict)
    no_leakage_statement: str = "v3 residual scorer requires grouped OOF fitting for trained artifacts"
    benchmark_eligibility_flags: Mapping[str, object] = field(default_factory=dict)

    @classmethod
    def default(cls) -> "V3ResidualModelArtifact":
        return cls(
            baseline_model=LinearScoreModel.from_coefficients(
                DEFAULT_BASELINE_COEFFICIENTS,
                feature_names=BASELINE_FEATURES,
            ),
            residual_model=LinearScoreModel.from_coefficients(
                DEFAULT_RESIDUAL_COEFFICIENTS,
                feature_names=RESIDUAL_FEATURES,
            ),
            benchmark_eligibility_flags={
                "residual_coefficients_all_zero": True,
                "training_status": "untrained_default",
                "claim_status": "no_performance_claim",
            },
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "model_type": self.model_type,
            "baseline_model": self.baseline_model.to_dict(),
            "residual_model": self.residual_model.to_dict(),
            "gate_definition_version": self.gate_definition_version,
            "residual_l2_penalty": self.residual_l2_penalty,
            "softmax_temperature": self.softmax_temperature,
            "training_split_fingerprints": dict(self.training_split_fingerprints),
            "calibration_provenance": dict(self.calibration_provenance),
            "input_checksums": dict(self.input_checksums),
            "no_leakage_statement": self.no_leakage_statement,
            "benchmark_eligibility_flags": dict(self.benchmark_eligibility_flags),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "V3ResidualModelArtifact":
        if str(payload.get("model_type")) != MODEL_TYPE:
            raise SchemaError(f"unsupported v3 model_type: {payload.get('model_type')}")
        return cls(
            schema_version=str(payload.get("schema_version", SCHEMA_VERSION)),
            model_type=str(payload.get("model_type", MODEL_TYPE)),
            baseline_model=LinearScoreModel.from_dict(payload["baseline_model"]),
            residual_model=LinearScoreModel.from_dict(payload["residual_model"]),
            gate_definition_version=str(
                payload.get("gate_definition_version", "deterministic_direct_evidence_v1")
            ),
            residual_l2_penalty=float(payload.get("residual_l2_penalty", 1.0)),
            softmax_temperature=float(payload.get("softmax_temperature", 1.0)),
            training_split_fingerprints=dict(payload.get("training_split_fingerprints", {})),
            calibration_provenance=dict(payload.get("calibration_provenance", {})),
            input_checksums=dict(payload.get("input_checksums", {})),
            no_leakage_statement=str(payload.get("no_leakage_statement", "")),
            benchmark_eligibility_flags=dict(payload.get("benchmark_eligibility_flags", {})),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "V3ResidualModelArtifact":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def write_json(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _first_existing(row: pd.Series, names: Sequence[str], default: object = math.nan) -> object:
    for name in names:
        if name in row.index and pd.notna(row[name]):
            return row[name]
    return default


def _numeric_series(frame: pd.DataFrame, names: Sequence[str], default: float = 0.0) -> pd.Series:
    for name in names:
        if name in frame.columns:
            return pd.to_numeric(frame[name], errors="coerce").fillna(default)
    return pd.Series(default, index=frame.index, dtype=float)


def _bool_series(frame: pd.DataFrame, names: Sequence[str], default: bool = False) -> pd.Series:
    for name in names:
        if name in frame.columns:
            return frame[name].fillna(default).astype(bool)
    return pd.Series(default, index=frame.index, dtype=bool)


def _normalize_input(records: Iterable[Mapping[str, object]] | pd.DataFrame) -> pd.DataFrame:
    frame = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    if frame.empty:
        return pd.DataFrame(columns=["variant_id", "gene_id"])
    if "variant_id" not in frame.columns:
        for name in ("variant_id_grch38", "query_id"):
            if name in frame.columns:
                frame["variant_id"] = frame[name].astype(str)
                break
    if "gene_id" not in frame.columns:
        for name in ("candidate_gene_ensembl", "target_gene_id"):
            if name in frame.columns:
                frame["gene_id"] = frame[name].astype(str)
                break
    required = {"variant_id", "gene_id"}
    if missing := required.difference(frame.columns):
        raise SchemaError(f"v3 score input missing required identifiers: {sorted(missing)}")
    frame["variant_id"] = frame.variant_id.astype(str)
    frame["gene_id"] = frame.gene_id.astype(str)
    return frame


def add_v3_baseline_features(records: Iterable[Mapping[str, object]] | pd.DataFrame) -> pd.DataFrame:
    frame = _normalize_input(records)
    if frame.empty:
        return frame
    abs_distance = _numeric_series(frame, ("abs_distance_to_tss", "abs_distance", "distance_abs"))
    if "distance_to_tss" in frame.columns:
        abs_distance = abs_distance.mask(
            abs_distance.eq(0.0),
            pd.to_numeric(frame.distance_to_tss, errors="coerce").abs(),
        ).fillna(abs_distance)
    frame["abs_distance"] = abs_distance
    frame["distance_log1p_abs"] = np.log1p(abs_distance.clip(lower=0.0))
    if "candidate_rank_by_distance" in frame.columns:
        frame["distance_rank"] = pd.to_numeric(frame.candidate_rank_by_distance, errors="coerce")
    else:
        frame["distance_rank"] = (
            frame.groupby("variant_id", sort=False).abs_distance.rank(method="first", ascending=True)
        )
    frame["nearest_tss"] = _bool_series(frame, ("nearest_tss",), False) | frame.distance_rank.eq(1)
    frame["promoter_overlap"] = _bool_series(frame, ("promoter_overlap",), False)
    frame["within_2kb_tss"] = frame.abs_distance.le(2_000)
    frame["promoter_proximal"] = frame.promoter_overlap | frame.within_2kb_tss
    abc = _numeric_series(frame, ("ABC", "abc_score"), math.nan)
    frame["abc_missing"] = abc.isna()
    frame["abc_score"] = abc.fillna(0.0)
    frame["abc_rank"] = (
        frame.assign(_abc_for_rank=frame.abc_score.where(~frame.abc_missing, -math.inf))
        .groupby("variant_id", sort=False)._abc_for_rank.rank(method="first", ascending=False)
    )
    max_abc = frame.groupby("variant_id", sort=False).abc_score.transform("max")
    frame["abc_relative_to_max"] = frame.abc_score - max_abc
    for name in (
        "nearest_tss",
        "promoter_overlap",
        "within_2kb_tss",
        "promoter_proximal",
        "abc_missing",
    ):
        frame[name] = frame[name].astype(float)
    return frame


def _add_baseline_relative_features(frame: pd.DataFrame, initial_score: np.ndarray) -> pd.DataFrame:
    values = frame.copy()
    values["_baseline_initial_score"] = initial_score
    group = values.groupby("variant_id", sort=False)
    max_score = group._baseline_initial_score.transform("max")
    rank = group._baseline_initial_score.rank(method="first", ascending=False)
    count = group._baseline_initial_score.transform("count").clip(lower=1)
    top_scores = group._baseline_initial_score.transform(
        lambda series: series.sort_values(ascending=False).iloc[0]
        - (series.sort_values(ascending=False).iloc[1] if len(series) > 1 else series.iloc[0])
    )
    values["baseline_minus_max_competitor"] = values._baseline_initial_score - max_score
    values["baseline_rank_normalized"] = (rank - 1.0) / count
    values["baseline_top1_top2_gap"] = top_scores
    return values.drop(columns=["_baseline_initial_score"])


def _direct_source_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    candidates = (
        "contact_log1p",
        "pchic_score",
        "PCHiC",
        "hic_score",
        "hichip_score",
        "ccre_gene_link",
        "enhancer_gene_link",
        "contact_supported",
        "abc_supported",
        "pchic_supported",
    )
    return tuple(name for name in candidates if name in frame.columns)


def add_v3_residual_features(records: pd.DataFrame) -> pd.DataFrame:
    frame = records.copy()
    if frame.empty:
        return frame
    reliability_defaults = {
        "coverage_score",
        "assay_quality",
        "mapping_confidence",
        "context_compatibility",
        "evidence_agreement",
    }
    for name in RESIDUAL_FEATURES:
        if name not in frame.columns and name not in reliability_defaults:
            frame[name] = 0.0
    source_columns = _direct_source_columns(frame)
    source_matrix = []
    source_names: list[str] = []
    for name in source_columns:
        if frame[name].dtype == bool:
            active = frame[name].fillna(False).astype(bool)
        else:
            active = pd.to_numeric(frame[name], errors="coerce").fillna(0.0).gt(0.0)
        source_matrix.append(active)
        source_names.append(name)
    if source_matrix:
        source_df = pd.concat(source_matrix, axis=1)
        frame["direct_evidence_source_count"] = source_df.sum(axis=1).astype(float)
        frame["_direct_evidence_present"] = source_df.any(axis=1)
    else:
        frame["direct_evidence_source_count"] = 0.0
        frame["_direct_evidence_present"] = False
    frame["direct_evidence_sources"] = [
        ";".join(name for name, active in zip(source_names, row, strict=True) if bool(active))
        for row in (
            pd.concat(source_matrix, axis=1).to_numpy(bool)
            if source_matrix
            else np.zeros((len(frame), 0), dtype=bool)
        )
    ]
    contact = _numeric_series(frame, ("contact_log1p", "pchic_score", "PCHiC", "hic_score", "hichip_score"))
    frame["contact_relative_rank"] = (
        frame.assign(_contact=contact)
        .groupby("variant_id", sort=False)._contact.rank(method="first", ascending=False)
    )
    activity = _numeric_series(frame, ("enhancer_activity_log1p", "promoter_activity_log1p"))
    frame["activity_relative_rank"] = (
        frame.assign(_activity=activity)
        .groupby("variant_id", sort=False)._activity.rank(method="first", ascending=False)
    )
    for name, default in (
        ("coverage_score", 1.0),
        ("assay_quality", 1.0),
        ("mapping_confidence", 1.0),
        ("context_compatibility", 1.0),
        ("evidence_agreement", 1.0),
        ("evidence_conflict", 0.0),
    ):
        frame[name] = _numeric_series(frame, (name,), default).clip(lower=0.0)
    return frame


def deterministic_direct_gate(frame: pd.DataFrame) -> pd.Series:
    values = add_v3_residual_features(frame)
    if values.empty:
        return pd.Series(dtype=float)
    reliability = (
        values.coverage_score.clip(0.0, 1.0)
        * values.assay_quality.clip(0.0, 1.0)
        * values.mapping_confidence.clip(0.0, 1.0)
        * values.context_compatibility.clip(0.0, 1.0)
    )
    conflict_penalty = np.where(values.evidence_conflict.gt(0.0), 0.5, 1.0)
    gate = reliability * conflict_penalty
    gate = pd.Series(gate, index=values.index, dtype=float)
    gate = gate.where(values._direct_evidence_present, 0.0)
    return gate.clip(0.0, 1.0)


def score_v3_candidates(
    records: Iterable[Mapping[str, object]] | pd.DataFrame,
    model: V3ResidualModelArtifact | None = None,
) -> pd.DataFrame:
    artifact = model or V3ResidualModelArtifact.default()
    frame = add_v3_baseline_features(records)
    if frame.empty:
        return frame
    primitive_features = [name for name in artifact.baseline_model.feature_names if name in frame.columns]
    primitive_model = LinearScoreModel(
        feature_names=tuple(primitive_features),
        coefficients=tuple(
            artifact.baseline_model.coefficients[
                artifact.baseline_model.feature_names.index(name)
            ]
            for name in primitive_features
        ),
        intercept=artifact.baseline_model.intercept,
    )
    initial = primitive_model.score_frame(frame)
    frame = _add_baseline_relative_features(frame, initial)
    frame = add_v3_residual_features(frame)
    frame["baseline_score"] = artifact.baseline_model.score_frame(frame)
    frame["direct_gate"] = deterministic_direct_gate(frame)
    frame["residual_delta"] = artifact.residual_model.score_frame(frame)
    frame["final_score"] = frame.baseline_score + frame.direct_gate * frame.residual_delta
    no_direct = frame.direct_gate.eq(0.0)
    if not np.allclose(frame.loc[no_direct, "baseline_score"], frame.loc[no_direct, "final_score"], atol=0.0):
        raise SignalQCError("v3 invariant failed: direct_gate=0 changed final_score")
    frame["residual_applied"] = frame.direct_gate.gt(0.0)
    frame["baseline_rank"] = frame.groupby("variant_id", sort=False).baseline_score.rank(
        method="first", ascending=False
    )
    frame["final_rank"] = frame.groupby("variant_id", sort=False).final_score.rank(
        method="first", ascending=False
    )
    frame["coverage_grade"] = np.select(
        [frame.direct_gate.eq(0.0), frame.direct_gate.lt(0.75)],
        ["baseline_only", "partial_direct_support"],
        default="high_direct_support",
    )
    frame["reason_codes"] = np.where(
        frame.direct_gate.eq(0.0), "no_reliable_direct_evidence", "direct_residual_applied"
    )
    probabilities: dict[int, float] = {}
    for _, group in frame.groupby("variant_id", sort=False):
        distribution = temperature_softmax(
            dict(zip(group.index.astype(str), group.final_score.astype(float), strict=True)),
            artifact.softmax_temperature,
        )
        probabilities.update({int(index): probability for index, probability in distribution.items()})
    frame["r_given_variant"] = pd.Series(probabilities)
    return frame.sort_values(["variant_id", "gene_id"], kind="stable").reset_index(drop=True)


def v3_gene_scores(
    records: Iterable[Mapping[str, object]] | pd.DataFrame,
    model: V3ResidualModelArtifact | None = None,
) -> dict[str, dict[str, float]]:
    scored = score_v3_candidates(records, model)
    result: dict[str, dict[str, float]] = {}
    for row in scored.itertuples(index=False):
        result.setdefault(str(row.variant_id), {})[str(row.gene_id)] = float(row.final_score)
    return result
