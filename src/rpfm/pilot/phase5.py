from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, logsumexp
from scipy.stats import spearmanr

from rpfm.finemap import AlphaQCResult, AlphaVariant, alpha_wide_to_long
from rpfm.inference import ReasonCodes, infer_signal
from rpfm.learning import summarize_gene_scores
from rpfm.reporting import compare_gene_assignments


TRAITS: dict[str, tuple[str, str]] = {
    "GCST90002316": ("Lymphocyte count", "multi_cohort_EUR"),
    "GCST90002388": ("Lymphocyte count", "UKB_British"),
    "GCST90002357": ("Platelet count", "multi_cohort_EUR"),
    "GCST90002402": ("Platelet count", "UKB_British"),
}
MODEL_PATH_FEATURES = (
    "contact_log1p",
    "enhancer_activity_log1p",
    "promoter_activity_quantile",
    "distance_log1p",
    "contact_coverage",
)
ASSIGNABILITY_FEATURES = (
    "max_gene_score",
    "top1_top2_gap",
    "entropy",
    "top_gene_probability",
    "candidate_count",
    "coverage",
    "missingness",
    "assay_quality",
)


def _phase4b_coverage_gate(frame: pd.DataFrame) -> np.ndarray:
    candidate = frame.candidate_count.to_numpy(float) > 0
    missingness = frame.missingness_fraction.to_numpy(float)
    quality = frame.assay_quality_mean.fillna(0.0).to_numpy(float)
    distance_only = frame.distance_only_fraction.to_numpy(float)
    value = candidate * (1.0 - missingness) * quality * (
        0.25 + 0.75 * (1.0 - distance_only)
    )
    return np.clip(value, 0.0, 1.0)


@dataclass(frozen=True)
class Phase5Config:
    signal_alpha: Path
    signal_qc: Path
    path_build_root: Path
    onekg_root: Path
    model: Path
    output_dir: Path
    domain_query_features: Path | None = None
    random_seed: int = 20260620
    credible_set_coverage: float = 0.95
    depth_permutations: int = 500


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def _training_unit_provenance(artifact: Mapping[str, Any]) -> dict[str, str]:
    if "training_unit" in artifact:
        return {
            "model_training_unit": str(artifact["training_unit"]),
            "model_training_unit_source": "artifact",
        }
    return {
        "model_training_unit": "experimentally_assayed_element_gene_pair",
        "model_training_unit_source": "phase4b_artifact_contract_default",
    }


def _softmax(scores: Mapping[str, float], temperature: float) -> dict[str, float]:
    if not scores:
        return {}
    keys = sorted(scores)
    values = np.asarray([scores[key] for key in keys], dtype=float) / temperature
    values -= values.max()
    probabilities = np.exp(values)
    probabilities /= probabilities.sum()
    return dict(zip(keys, probabilities.tolist(), strict=True))


class FrozenModelScorer:
    """Apply the Phase 4 frozen model without trait-level refitting."""

    def __init__(self, artifact_path: Path, domain_query_features: Path | None = None):
        self.path = artifact_path
        self.artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        if tuple(self.artifact["feature_names"]) != MODEL_PATH_FEATURES:
            raise ValueError("frozen gene-model feature contract is not Phase-5 compatible")
        self.phase4b_selective = "domain_component" in self.artifact
        self.domain_queries = pd.DataFrame()
        if self.phase4b_selective:
            if domain_query_features is None:
                raise ValueError("Phase-4b model requires frozen domain query features")
            domain = pd.read_parquet(domain_query_features)
            if domain.query_id.duplicated().any():
                raise ValueError("Phase-4b domain query features are not query-unique")
            domain["a_coverage"] = _phase4b_coverage_gate(domain)
            domain["a_discrimination"] = 1.0
            domain["a_combined"] = domain.a_coverage * domain.a_domain
            self.domain_queries = domain.set_index("query_id")
        elif tuple(self.artifact["assignability_feature_names"]) != ASSIGNABILITY_FEATURES:
            raise ValueError("frozen assignability feature contract is not Phase-5 compatible")
        self.temperature = float(self.artifact["temperature"])
        self.assignment_threshold = float(self.artifact["assignment_call_threshold"])

    @staticmethod
    def path_feature_frame(paths: pd.DataFrame) -> pd.DataFrame:
        contact = pd.to_numeric(paths["contact_log1p"], errors="coerce")
        enhancer = pd.to_numeric(paths["enhancer_activity_log1p"], errors="coerce")
        promoter = pd.to_numeric(paths["promoter_activity_log1p"], errors="coerce")
        distance = pd.to_numeric(paths["distance_log1p_abs"], errors="coerce")
        return pd.DataFrame(
            {
                "contact_log1p": contact.fillna(0.0),
                "enhancer_activity_log1p": enhancer.fillna(0.0),
                # Nasser promoter activity is an empirical quantile. Phase 2 stored log1p(raw).
                "promoter_activity_quantile": np.expm1(promoter).fillna(0.0),
                "distance_log1p": distance.fillna(0.0),
                "contact_coverage": contact.notna().astype(float),
            },
            index=paths.index,
        )

    def path_logits(self, paths: pd.DataFrame) -> np.ndarray:
        features = self.path_feature_frame(paths).to_numpy(dtype=float)
        mean = np.asarray(self.artifact["gene_scaler_mean"], dtype=float)
        scale = np.asarray(self.artifact["gene_scaler_scale"], dtype=float)
        coefficients = np.asarray(self.artifact["gene_coefficients"], dtype=float)
        return (features - mean).dot(coefficients / scale) + float(
            self.artifact["gene_intercept"]
        )

    def assignability(self, values: Mapping[str, float]) -> float:
        if self.phase4b_selective:
            raise ValueError("Phase-4b assignability is read from the frozen domain audit")
        row = np.asarray([values[name] for name in ASSIGNABILITY_FEATURES], dtype=float)
        mean = np.asarray(self.artifact["assignability_scaler_mean"], dtype=float)
        scale = np.asarray(self.artifact["assignability_scaler_scale"], dtype=float)
        coefficients = np.asarray(self.artifact["assignability_coefficients"], dtype=float)
        logit = float((row - mean).dot(coefficients / scale)) + float(
            self.artifact["assignability_intercept"]
        )
        if self.artifact.get("platt_calibrated", False):
            logit = float(self.artifact["platt_coefficient"]) * logit + float(
                self.artifact["platt_intercept"]
            )
        return float(expit(logit))

    def selective_components(self, variant_id: str) -> dict[str, Any]:
        if not self.phase4b_selective:
            raise ValueError("selective components are unavailable for the legacy model")
        if variant_id not in self.domain_queries.index:
            return {
                "a_coverage": 0.0,
                "a_discrimination": 1.0,
                "a_domain": 0.0,
                "a_combined": 0.0,
                "domain_status": "UNASSESSABLE_MISSING_FROZEN_QUERY",
            }
        row = self.domain_queries.loc[variant_id]
        return {
            "a_coverage": float(row.a_coverage),
            "a_discrimination": 1.0,
            "a_domain": float(row.a_domain),
            "a_combined": float(row.a_combined),
            "domain_status": str(row.domain_status),
        }


@dataclass
class LocusScores:
    gene_scores: dict[str, dict[str, float]]
    assignability: dict[str, float]
    reasons: dict[str, ReasonCodes]
    pair_features: pd.DataFrame
    context_support: pd.DataFrame
    variant_metrics: pd.DataFrame
    assay_depth: pd.DataFrame


def _source_has_regulatory_evidence(value: object) -> bool:
    text = str(value).upper()
    return any(token in text for token in ("ABC", "CONTACT", "PCHIC", "PCHI-C"))


def score_locus_paths(
    path_file: Path,
    variants: set[str],
    scorer: FrozenModelScorer,
) -> LocusScores:
    columns = [
        "variant_id_grch38",
        "element_id",
        "gene_id",
        "context_id",
        "evidence_sources",
        "contact_log1p",
        "enhancer_activity_log1p",
        "promoter_activity_log1p",
        "distance_log1p_abs",
        "distance_abs_bp",
        "abc_score_baseline",
        "coverage_score",
        "assay_quality",
        "projection_weight",
    ]
    paths = pd.read_parquet(path_file, columns=columns)
    paths = paths[paths["variant_id_grch38"].astype(str).isin(variants)].copy()
    paths["variant_id_grch38"] = paths["variant_id_grch38"].astype(str)
    paths["gene_id"] = paths["gene_id"].astype(str)
    paths["context_id"] = paths["context_id"].astype(str)
    if paths.empty:
        return LocusScores({}, {}, {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())

    paths["model_path_logit"] = scorer.path_logits(paths)
    weight = pd.to_numeric(paths["projection_weight"], errors="coerce").fillna(0.0)
    paths = paths[weight > 0.0].copy()
    paths["log_weighted_score"] = np.log(weight[weight > 0.0]) + paths["model_path_logit"]

    pair = (
        paths.groupby(["variant_id_grch38", "gene_id"], sort=False)
        .agg(
            gene_score=("log_weighted_score", lambda x: float(logsumexp(x))),
            min_distance=("distance_abs_bp", "min"),
            max_abc=("abc_score_baseline", "max"),
            max_activity=("enhancer_activity_log1p", "max"),
            evidence_count=("element_id", "size"),
        )
        .reset_index()
    )
    pair["abc_activity"] = pd.to_numeric(pair["max_abc"], errors="coerce").fillna(0.0) * np.expm1(
        pd.to_numeric(pair["max_activity"], errors="coerce").fillna(0.0)
    )
    gene_scores: dict[str, dict[str, float]] = {}
    for variant_id, group in pair.groupby("variant_id_grch38", sort=False):
        gene_scores[str(variant_id)] = dict(
            zip(group["gene_id"].astype(str), group["gene_score"].astype(float), strict=True)
        )

    real_context = paths[paths["context_id"] != "DISTANCE_ONLY"].copy()
    if real_context.empty:
        context = pd.DataFrame(columns=["variant_id_grch38", "gene_id", "context_id", "context_support"])
        depth = pd.DataFrame(columns=["context_id", "assay_depth"])
    else:
        context = (
            real_context.groupby(["variant_id_grch38", "gene_id", "context_id"], sort=False)[
                "log_weighted_score"
            ]
            .apply(lambda x: float(logsumexp(x)))
            .rename("context_log_score")
            .reset_index()
        )
        context["context_support"] = context.groupby(
            ["variant_id_grch38", "gene_id"], sort=False
        )["context_log_score"].transform(lambda x: np.exp(x - logsumexp(x)))
        depth = (
            real_context.groupby("context_id", sort=False)
            .size()
            .rename("assay_depth")
            .reset_index()
        )

    paths["has_regulatory_evidence"] = paths["evidence_sources"].map(
        _source_has_regulatory_evidence
    )
    variant_metrics = (
        paths.groupby("variant_id_grch38", sort=False)
        .agg(
            coverage=("coverage_score", "max"),
            assay_quality=("assay_quality", "max"),
            has_regulatory_evidence=("has_regulatory_evidence", "max"),
            min_distance=("distance_abs_bp", "min"),
            contact_present=("contact_log1p", lambda x: bool(pd.to_numeric(x, errors="coerce").notna().any())),
        )
        .reset_index()
    )
    assignability: dict[str, float] = {}
    reasons: dict[str, ReasonCodes] = {}
    component_rows: list[dict[str, Any]] = []
    metrics_by_variant = variant_metrics.set_index("variant_id_grch38")
    for variant_id in variants:
        scores = gene_scores.get(variant_id, {})
        if not scores:
            assignability[variant_id] = 0.0
            reasons[variant_id] = ReasonCodes(missing_coverage=True, no_candidate_gene=True)
            continue
        metric = metrics_by_variant.loc[variant_id]
        summary = summarize_gene_scores(scores, temperature=scorer.temperature)
        coverage = float(np.clip(pd.to_numeric(metric["coverage"], errors="coerce"), 0.0, 1.0))
        quality = float(np.clip(pd.to_numeric(metric["assay_quality"], errors="coerce"), 0.0, 1.0))
        features = {
            **summary,
            "coverage": coverage,
            "missingness": 1.0 - coverage,
            "assay_quality": quality,
        }
        if scorer.phase4b_selective:
            components = scorer.selective_components(variant_id)
            a_v = float(components["a_combined"])
            component_rows.append({"variant_id_grch38": variant_id, **components})
        else:
            a_v = scorer.assignability(features)
            component_rows.append(
                {
                    "variant_id_grch38": variant_id,
                    "a_coverage": math.nan,
                    "a_discrimination": math.nan,
                    "a_domain": math.nan,
                    "a_combined": a_v,
                    "domain_status": "NOT_APPLICABLE_LEGACY_MODEL",
                }
            )
        assignability[variant_id] = a_v
        reasons[variant_id] = ReasonCodes(
            missing_coverage=coverage <= 0.0,
            promoter_proximal=float(metric["min_distance"]) <= 2000.0,
            low_support=a_v < scorer.assignment_threshold,
        )
    components = pd.DataFrame(component_rows)
    if not components.empty:
        variant_metrics = variant_metrics.merge(
            components, on="variant_id_grch38", how="left", validate="one_to_one"
        )
    return LocusScores(
        gene_scores=gene_scores,
        assignability=assignability,
        reasons=reasons,
        pair_features=pair,
        context_support=context,
        variant_metrics=variant_metrics,
        assay_depth=depth,
    )


def _alpha_result(signal_id: str, rows: pd.DataFrame, retained_mass: float) -> AlphaQCResult:
    variants = tuple(
        AlphaVariant(
            variant_id=str(row.variant_id_grch38),
            alpha_original=float(row.alpha_raw),
            qc_pass=str(row.variant_qc_status) == "PASS",
            alpha_qc_renorm=float(row.alpha_retained_norm)
            if str(row.variant_qc_status) == "PASS"
            else None,
        )
        for row in rows.itertuples(index=False)
    )
    return AlphaQCResult(
        signal_id=signal_id,
        original_mass=float(rows["alpha_raw"].sum()),
        retained_mass=float(retained_mass),
        min_retained_mass=0.0,
        excluded=False,
        variants=variants,
    )


def _provisional_alpha(signal_id: str, values: Mapping[str, float]) -> AlphaQCResult:
    total = math.fsum(float(value) for value in values.values())
    if total <= 0.0:
        raise ValueError(f"empty sensitivity component: {signal_id}")
    return AlphaQCResult(
        signal_id=signal_id,
        original_mass=total,
        retained_mass=total,
        min_retained_mass=0.0,
        excluded=False,
        variants=tuple(
            AlphaVariant(str(variant), float(alpha), True, float(alpha) / total)
            for variant, alpha in values.items()
        ),
    )


def _cosine(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    overlap = set(left) & set(right)
    dot = math.fsum(left[key] * right[key] for key in overlap)
    left_norm = math.sqrt(math.fsum(value * value for value in left.values()))
    right_norm = math.sqrt(math.fsum(value * value for value in right.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def match_components(
    primary: Mapping[str, Mapping[str, float]],
    sensitivity: Mapping[str, Mapping[str, float]],
) -> list[tuple[str, str, float]]:
    if not primary or not sensitivity:
        return []
    left, right = sorted(primary), sorted(sensitivity)
    similarities = np.asarray(
        [[_cosine(primary[a], sensitivity[b]) for b in right] for a in left], dtype=float
    )
    row_index, column_index = linear_sum_assignment(-similarities)
    return [
        (left[i], right[j], float(similarities[i, j]))
        for i, j in zip(row_index, column_index, strict=True)
    ]


def _gene_rows(inference: Any, common: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    path_rows = [{**common, **asdict(row)} for row in inference.path_rows]
    unassigned = []
    for row in inference.unassigned_rows:
        values = asdict(row)
        reasons = values.pop("reasons")
        values["reason_codes"] = sorted(key for key, value in reasons.items() if value)
        unassigned.append({**common, **values})
    return path_rows, unassigned


def _signal_summary_rows(
    inference: Any,
    common: Mapping[str, Any],
    coverage_grade: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    genes = [
        {**common, "member_id": gene, "member_type": "GENE", "probability": probability}
        for gene, probability in inference.gene_probabilities.items()
    ]
    genes.append(
        {
            **common,
            "member_id": "UNASSIGNED",
            "member_type": "UNASSIGNED",
            "probability": inference.unassigned_probability,
        }
    )
    credible = [
        {
            **common,
            "member_id": member.member_id,
            "member_type": "UNASSIGNED" if member.member_id == "UNASSIGNED" else "GENE",
            "probability": member.probability,
            "cumulative_probability": member.cumulative_probability,
            "coverage_grade": coverage_grade,
        }
        for member in inference.credible_set
    ]
    return genes, credible


def _coverage_grade(alpha_rows: pd.DataFrame, metrics: pd.DataFrame) -> tuple[str, float]:
    if metrics.empty:
        return "D", 0.0
    regulatory = set(
        metrics.loc[metrics["has_regulatory_evidence"].astype(bool), "variant_id_grch38"].astype(str)
    )
    mass = float(
        alpha_rows.loc[alpha_rows["variant_id_grch38"].astype(str).isin(regulatory), "alpha_retained_norm"].sum()
    )
    grade = "A" if mass >= 0.8 else "B" if mass >= 0.5 else "C" if mass >= 0.2 else "D"
    return grade, mass


def _baseline_rows(
    signal_rows: pd.DataFrame,
    pair: pd.DataFrame,
    common: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if pair.empty:
        return [
            {**common, "baseline": name, "gene_id": None, "probability": None, "status": "not_evaluable"}
            for name in ("nearest", "distance", "ABC", "PIPxABC", "PIPxABCxactivity")
        ]
    pip = signal_rows.set_index("variant_id_grch38")["variant_pip"].astype(float)
    frame = pair.copy()
    frame["pip"] = frame["variant_id_grch38"].map(pip).fillna(0.0)
    frame["distance_score"] = 1.0 / (pd.to_numeric(frame["min_distance"], errors="coerce").fillna(np.inf) + 1.0)
    frame["abc"] = pd.to_numeric(frame["max_abc"], errors="coerce").fillna(0.0).clip(lower=0.0)
    frame["abc_activity"] = pd.to_numeric(frame["abc_activity"], errors="coerce").fillna(0.0).clip(lower=0.0)
    nearest = frame.loc[frame.groupby("variant_id_grch38")["min_distance"].idxmin()].copy()
    nearest["nearest"] = nearest["pip"]
    definitions = {
        "nearest": (nearest, "nearest"),
        "distance": (frame, "distance_score"),
        "ABC": (frame, "abc"),
        "PIPxABC": (frame.assign(value=frame["pip"] * frame["abc"]), "value"),
        "PIPxABCxactivity": (
            frame.assign(value=frame["pip"] * frame["abc_activity"]),
            "value",
        ),
    }
    output: list[dict[str, Any]] = []
    for name, (data, column) in definitions.items():
        grouped = data.groupby("gene_id", sort=False)[column].sum().clip(lower=0.0)
        denominator = float(grouped.sum())
        if denominator <= 0.0:
            output.append(
                {**common, "baseline": name, "gene_id": None, "probability": None, "status": "not_evaluable"}
            )
            continue
        output.extend(
            {
                **common,
                "baseline": name,
                "gene_id": str(gene),
                "probability": float(value / denominator),
                "status": "available",
            }
            for gene, value in grouped.items()
            if value > 0.0
        )
    return output


def _sensitivity_dir_index(root: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    index: dict[str, tuple[Path, dict[str, Any]]] = {}
    for qc_path in root.glob("pilot_*/susie_raw/susie_sensitivity_qc.json"):
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
        index[str(qc["locus_id"])] = (qc_path.parent, qc)
    return index


def _write_gene_annotations(path_build_root: Path, output: Path) -> int:
    annotations = pd.concat(
        [
            pd.read_parquet(path, columns=["gene_id", "hgnc_symbol"])
            for path in path_build_root.glob("locus_*/path_features.parquet")
        ],
        ignore_index=True,
    ).drop_duplicates()
    annotations["hgnc_symbol"] = annotations["hgnc_symbol"].replace("", pd.NA)
    counts = (
        annotations.dropna(subset=["hgnc_symbol"])
        .groupby("gene_id")["hgnc_symbol"]
        .nunique()
    )
    conflicting = set(counts[counts > 1].index.astype(str))
    annotations[annotations["gene_id"].astype(str).isin(conflicting)].sort_values(
        ["gene_id", "hgnc_symbol"]
    ).to_parquet(output / "gene_annotation_conflicts.parquet", index=False)
    clean = annotations[~annotations["gene_id"].astype(str).isin(conflicting)].sort_values(
        ["gene_id", "hgnc_symbol"], na_position="last"
    ).drop_duplicates("gene_id")
    clean["annotation_status"] = "PASS"
    unresolved = pd.DataFrame(
        {
            "gene_id": sorted(conflicting),
            "hgnc_symbol": [pd.NA] * len(conflicting),
            "annotation_status": ["CONFLICT_RECORDED"] * len(conflicting),
        }
    )
    pd.concat([clean, unresolved], ignore_index=True).sort_values("gene_id").to_parquet(
        output / "gene_annotations.parquet", index=False
    )
    return len(conflicting)


def _read_sensitivity_components(raw_dir: Path) -> dict[str, dict[str, float]]:
    alpha = pd.read_csv(raw_dir / "selected.alpha.tsv", sep="\t")
    long = alpha_wide_to_long(alpha)
    long["signal_id"] = "L" + long["component_index"].astype(int).astype(str)
    cs = pd.read_csv(raw_dir / "selected.cs.tsv", sep="\t")
    valid = set(cs["signal_id"].astype(str))
    return {
        signal: dict(
            zip(
                group["variant_id_grch38"].astype(str),
                group["alpha_raw"].astype(float),
                strict=True,
            )
        )
        for signal, group in long[long["signal_id"].isin(valid)].groupby("signal_id", sort=False)
    }


def _collapse_cell_support(
    context: pd.DataFrame,
    path_rows: pd.DataFrame,
    common: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if context.empty or path_rows.empty:
        return []
    merged = context.merge(
        path_rows[["variant_id", "gene_id", "path_probability"]],
        left_on=["variant_id_grch38", "gene_id"],
        right_on=["variant_id", "gene_id"],
        how="inner",
        validate="many_to_one",
    )
    merged["exploratory_triplet_score"] = merged["context_support"] * merged["path_probability"]
    collapsed = (
        merged.groupby(["gene_id", "context_id"], sort=False)["exploratory_triplet_score"]
        .sum()
        .reset_index()
    )
    return [{**common, **row._asdict()} for row in collapsed.itertuples(index=False)]


def _depth_diagnostics(
    cell: pd.DataFrame,
    depth: pd.DataFrame,
    seed: int,
    permutations: int,
) -> pd.DataFrame:
    columns = [
        "accession",
        "trait",
        "n_contexts",
        "spearman_rho",
        "permutation_pvalue",
        "permutation_count",
    ]
    if cell.empty or depth.empty:
        return pd.DataFrame(columns=columns)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for accession, group in cell.groupby("accession", sort=False):
        mass = group.groupby("context_id")["exploratory_triplet_score"].sum().rename("cell_mass")
        d = depth[depth["accession"] == accession].groupby("context_id")["assay_depth"].sum()
        joined = pd.concat([mass, d], axis=1, join="inner").dropna()
        if len(joined) < 3 or joined["assay_depth"].nunique() < 2:
            rho, pvalue = math.nan, math.nan
        else:
            observed = float(spearmanr(joined["cell_mass"], np.log1p(joined["assay_depth"])).statistic)
            bins = pd.qcut(joined["assay_depth"].rank(method="first"), q=min(10, len(joined)), labels=False)
            null = []
            values = joined["cell_mass"].to_numpy()
            for _ in range(permutations):
                shuffled = values.copy()
                for bin_id in np.unique(bins):
                    indices = np.flatnonzero(np.asarray(bins) == bin_id)
                    shuffled[indices] = rng.permutation(shuffled[indices])
                null.append(float(spearmanr(shuffled, np.log1p(joined["assay_depth"])).statistic))
            rho = observed
            pvalue = (1 + sum(abs(value) >= abs(observed) for value in null)) / (permutations + 1)
        rows.append(
            {
                "accession": accession,
                "trait": TRAITS[str(accession)][0],
                "n_contexts": len(joined),
                "spearman_rho": rho,
                "permutation_pvalue": pvalue,
                "permutation_count": permutations,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def build_phase5_provenance(
    config: Phase5Config,
    scorer: FrozenModelScorer,
    path_index: Mapping[str, Path],
    sensitivity_index: Mapping[str, tuple[Path, dict[str, Any]]],
) -> dict[str, Any]:
    """Build the immutable input/model provenance for a completed Phase-5 run."""

    return {
        "config": asdict(config),
        "model_sha256": _sha256(config.model),
        "signal_alpha_sha256": _sha256(config.signal_alpha),
        "signal_qc_sha256": _sha256(config.signal_qc),
        "path_build_summary_sha256": _sha256(
            config.path_build_root / "build_summary.json"
        ),
        "path_feature_sha256_by_locus": {
            locus_id: _sha256(path) for locus_id, path in sorted(path_index.items())
        },
        "domain_query_features_sha256": (
            _sha256(config.domain_query_features)
            if config.domain_query_features is not None
            else None
        ),
        "sensitivity_input_sha256_by_locus": {
            locus_id: {
                name: _sha256(raw_dir / name)
                for name in (
                    "selected.alpha.tsv",
                    "selected.cs.tsv",
                    "susie_sensitivity_qc.json",
                )
            }
            for locus_id, (raw_dir, _) in sorted(sensitivity_index.items())
        },
        "model_type": scorer.artifact["model_type"],
        **_training_unit_provenance(scorer.artifact),
        "confidence_interpretation": scorer.artifact["confidence_interpretation"],
        "path_adapter": {
            "contact": "Nasser hic_contact_pl_scaled_adj log1p used as audited proxy for Phase4 hic_contact log1p",
            "promoter_activity": "expm1(path promoter_activity_log1p)",
            "contact_adapter_k562_pearson": 0.9999832166,
            "contact_adapter_k562_spearman": 0.99993243897,
        },
    }


def run_blood_trait_pilot(config: Phase5Config) -> dict[str, Any]:
    output = config.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    run_lock = output / ".RUNNING.lock"
    try:
        with run_lock.open("x", encoding="utf-8") as handle:
            handle.write("phase5_blood_trait_pilot\n")
    except FileExistsError as exc:
        raise FileExistsError(f"Phase-5 output is already being written: {output}") from exc
    partitions = output / "loci"
    partitions.mkdir()

    scorer = FrozenModelScorer(config.model, config.domain_query_features)
    alpha = pd.read_parquet(config.signal_alpha)
    qc = pd.read_parquet(config.signal_qc)
    accessions = sorted(set(alpha["locus_id"].str.split(":").str[0]))
    if set(accessions) != set(TRAITS):
        raise ValueError(f"unexpected pilot accessions: {accessions}")
    passed_qc = qc[qc["signal_qc_status"] == "PASS"].copy()
    build = json.loads((config.path_build_root / "build_summary.json").read_text(encoding="utf-8"))
    path_index = {str(row["locus_id"]): config.path_build_root / str(row["slug"]) / "path_features.parquet" for row in build["results"]}
    sensitivity_index = _sensitivity_dir_index(config.onekg_root)

    gene_records: list[dict[str, Any]] = []
    credible_records: list[dict[str, Any]] = []
    diagnostic_records: list[dict[str, Any]] = []
    baseline_records: list[dict[str, Any]] = []
    stability_records: list[dict[str, Any]] = []
    cell_records: list[dict[str, Any]] = []
    depth_records: list[dict[str, Any]] = []
    assignment_component_records: list[dict[str, Any]] = []
    variant_gene_row_count = 0
    unassigned_row_count = 0

    for locus_id in sorted(passed_qc["locus_id"].unique()):
        locus_path_records: list[dict[str, Any]] = []
        locus_unassigned_records: list[dict[str, Any]] = []
        accession = str(locus_id).split(":", maxsplit=1)[0]
        trait, cohort = TRAITS[accession]
        locus_alpha = alpha[alpha["locus_id"] == locus_id].copy()
        variants = set(locus_alpha["variant_id_grch38"].astype(str))
        scored = score_locus_paths(path_index[str(locus_id)], variants, scorer)
        if not scored.variant_metrics.empty and "a_combined" in scored.variant_metrics:
            assignment_component_records.extend(
                {
                    "accession": accession,
                    "trait": trait,
                    "locus_id": locus_id,
                    **row._asdict(),
                }
                for row in scored.variant_metrics[
                    [
                        "variant_id_grch38",
                        "a_coverage",
                        "a_discrimination",
                        "a_domain",
                        "a_combined",
                        "domain_status",
                    ]
                ].itertuples(index=False)
            )
        if not scored.assay_depth.empty:
            depth_records.extend(
                {"accession": accession, "trait": trait, "locus_id": locus_id, **row._asdict()}
                for row in scored.assay_depth.itertuples(index=False)
            )
        primary_inferences: dict[str, Any] = {}
        primary_components: dict[str, dict[str, float]] = {}

        for qc_row in passed_qc[passed_qc["locus_id"] == locus_id].itertuples(index=False):
            signal_id = str(qc_row.signal_id)
            signal_rows = locus_alpha[locus_alpha["signal_id"] == signal_id].copy()
            alpha_result = _alpha_result(signal_id, signal_rows, float(qc_row.retained_alpha_mass))
            inference = infer_signal(
                alpha_result,
                scored.gene_scores,
                scored.assignability,
                temperature=scorer.temperature,
                assignment_threshold=scorer.assignment_threshold,
                credible_set_coverage=config.credible_set_coverage,
                reason_codes=scored.reasons,
            )
            primary_inferences[signal_id] = inference
            primary_components[signal_id] = dict(
                zip(signal_rows["variant_id_grch38"].astype(str), signal_rows["alpha_retained_norm"].astype(float), strict=True)
            )
            grade, regulatory_mass = _coverage_grade(signal_rows, scored.variant_metrics)
            common = {
                "accession": accession,
                "trait": trait,
                "cohort": cohort,
                "locus_id": locus_id,
                "signal_id": signal_id,
                "ld_reference": "Broad_PolyFun_UKBB_British",
                "analysis_role": "primary",
            }
            paths, unassigned = _gene_rows(inference, common)
            locus_path_records.extend(paths)
            locus_unassigned_records.extend(unassigned)
            genes, credible = _signal_summary_rows(inference, common, grade)
            gene_records.extend(genes)
            credible_records.extend(credible)
            baseline_records.extend(_baseline_rows(signal_rows, scored.pair_features, common))
            diagnostic_records.append(
                {
                    **common,
                    "retained_alpha_mass": float(qc_row.retained_alpha_mass),
                    "selected_lambda": float(qc_row.selected_lambda),
                    "cs_purity": float(qc_row.cs_purity),
                    "coverage_grade": grade,
                    "regulatory_coverage_alpha_mass": regulatory_mass,
                    "assigned_probability": 1.0 - inference.unassigned_probability,
                    "unassigned_probability": inference.unassigned_probability,
                    "gene_entropy_conditional_assigned": float(
                        -sum(
                            (p / (1.0 - inference.unassigned_probability))
                            * math.log(p / (1.0 - inference.unassigned_probability))
                            for p in inference.gene_probabilities.values()
                            if p > 0 and inference.unassigned_probability < 1.0
                        )
                    ),
                    "mass_error": inference.diagnostics["mass_error"],
                    "confidence_interpretation": scorer.artifact["confidence_interpretation"],
                }
            )
            primary_paths = pd.DataFrame(paths)
            cell_records.extend(_collapse_cell_support(scored.context_support, primary_paths, common))

        raw_dir, sensitivity_qc = sensitivity_index[str(locus_id)]
        sensitivity_components = (
            _read_sensitivity_components(raw_dir) if sensitivity_qc["susie_converged"] else {}
        )
        matches = match_components(primary_components, sensitivity_components)
        for primary_id, sensitivity_local_id, cosine in matches:
            values = sensitivity_components[sensitivity_local_id]
            sensitivity_id = f"{locus_id}::1000g_{sensitivity_local_id}"
            alpha_result = _provisional_alpha(sensitivity_id, values)
            sensitivity_inference = infer_signal(
                alpha_result,
                scored.gene_scores,
                {variant: scored.assignability.get(variant, 0.0) for variant in values},
                temperature=scorer.temperature,
                assignment_threshold=scorer.assignment_threshold,
                credible_set_coverage=config.credible_set_coverage,
                reason_codes={
                    variant: scored.reasons.get(
                        variant, ReasonCodes(missing_coverage=True, no_candidate_gene=True)
                    )
                    for variant in values
                },
            )
            common = {
                "accession": accession,
                "trait": trait,
                "cohort": cohort,
                "locus_id": locus_id,
                "signal_id": sensitivity_id,
                "matched_primary_signal_id": primary_id,
                "ld_reference": "1000G_30x_GRCh38_EUR",
                "analysis_role": "sensitivity_only",
            }
            paths, unassigned = _gene_rows(sensitivity_inference, common)
            locus_path_records.extend(paths)
            locus_unassigned_records.extend(unassigned)
            genes, credible = _signal_summary_rows(sensitivity_inference, common, "SENSITIVITY_ONLY")
            gene_records.extend(genes)
            credible_records.extend(credible)
            primary_inference = primary_inferences[primary_id]
            comparison = compare_gene_assignments(
                primary_inference.gene_probabilities,
                primary_inference.unassigned_probability,
                sensitivity_inference.gene_probabilities,
                sensitivity_inference.unassigned_probability,
                primary_ld_qc_status="PASS_PRIMARY",
                sensitivity_ld_qc_status="FAIL_SENSITIVITY",
            )
            stability_records.append(
                {
                    "accession": accession,
                    "trait": trait,
                    "locus_id": locus_id,
                    "primary_signal_id": primary_id,
                    "sensitivity_signal_id": sensitivity_id,
                    "alpha_cosine_similarity": cosine,
                    **comparison.to_dict(),
                    "sensitivity_ld_qc_failures": sensitivity_qc["ld_qc_failures"],
                }
            )

        locus_slug = path_index[str(locus_id)].parent.name
        locus_output = partitions / locus_slug
        locus_output.mkdir()
        pd.DataFrame(locus_path_records).to_parquet(
            locus_output / "variant_gene.parquet", index=False
        )
        pd.DataFrame(locus_unassigned_records).to_parquet(
            locus_output / "unassigned.parquet", index=False
        )
        variant_gene_row_count += len(locus_path_records)
        unassigned_row_count += len(locus_unassigned_records)

    tables = {
        "signal_gene_probabilities.parquet": pd.DataFrame(gene_records),
        "gene_credible_sets.parquet": pd.DataFrame(credible_records),
        "signal_diagnostics.parquet": pd.DataFrame(diagnostic_records),
        "baseline_gene_probabilities.parquet": pd.DataFrame(baseline_records),
        "ld_reference_stability.parquet": pd.DataFrame(stability_records),
        "cell_support.parquet": pd.DataFrame(cell_records),
        "context_assay_depth.parquet": pd.DataFrame(depth_records),
        "locus_eligibility.parquet": pd.DataFrame(
            [
                {
                    "locus_id": row["locus_id"],
                    "accession": str(row["locus_id"]).split(":", maxsplit=1)[0],
                    "trait": TRAITS[str(row["locus_id"]).split(":", maxsplit=1)[0]][0],
                    "primary_infer_eligible": row["locus_id"]
                    in set(passed_qc["locus_id"]),
                    "passing_primary_signal_count": int(
                        (passed_qc["locus_id"] == row["locus_id"]).sum()
                    ),
                    "exclusion_reason": None
                    if row["locus_id"] in set(passed_qc["locus_id"])
                    else "NO_SIGNAL_PASSED_SIGNAL_CONTRACT_QC",
                }
                for row in build["results"]
            ]
        ),
        "assignment_components.parquet": pd.DataFrame(assignment_component_records),
    }
    for name, table in tables.items():
        table.to_parquet(output / name, index=False)
    depth_diagnostics = _depth_diagnostics(
        tables["cell_support.parquet"],
        tables["context_assay_depth.parquet"],
        config.random_seed,
        config.depth_permutations,
    )
    depth_diagnostics.to_parquet(output / "cell_depth_diagnostics.parquet", index=False)
    annotation_conflict_count = _write_gene_annotations(config.path_build_root, output)

    stability = tables["ld_reference_stability.parquet"]
    summary = {
        "schema_version": "2.0.0",
        "phase": "Phase 5 Platelet + Lymphocyte pilot",
        "accessions": accessions,
        "frozen_locus_count": int(build["locus_count"]),
        "assessed_locus_count": int(build["locus_count"]),
        "primary_infer_eligible_locus_count": int(passed_qc["locus_id"].nunique()),
        "primary_infer_excluded_locus_count": int(
            build["locus_count"] - passed_qc["locus_id"].nunique()
        ),
        "primary_signal_count": int(len(diagnostic_records)),
        "matched_sensitivity_signal_count": int(len(stability)),
        "variant_gene_row_count": variant_gene_row_count,
        "unassigned_row_count": unassigned_row_count,
        "provisional_stability_pass_count": int(stability["stability_pass"].sum()) if not stability.empty else 0,
        "high_confidence_call_count": int(stability["high_confidence_eligible"].sum()) if not stability.empty else 0,
        "gene_annotation_conflict_count": annotation_conflict_count,
        "formal_interpretation": (
            "diagnostic_only_not_identifiable"
            if scorer.phase4b_selective
            else "provisional_only_no_high_confidence_calls"
        ),
        "claim_guardrails": {
            "frozen_model_no_trait_refit": True,
            "onekg_role": "sensitivity_only",
            "onekg_all_loci_ld_qc_pass": False,
            "superiority_claim_allowed": False,
            "calibrated_probability_claim_allowed": False,
            "phase4b_release_status": scorer.artifact.get("release_status", "not_applicable"),
        },
    }
    (output / "run_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    provenance = build_phase5_provenance(
        config, scorer, path_index, sensitivity_index
    )
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    run_lock.unlink()
    return summary
