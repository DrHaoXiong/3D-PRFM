from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from rpfm.contracts import SCHEMA_VERSION, write_parquet
from rpfm.errors import SchemaError


ALPHA_COLUMNS = {"component_index", "variant_id_grch38", "alpha_raw"}
VARIANT_COLUMNS = {
    "variant_id_grch38", "chrom", "pos", "ref", "alt", "variant_qc_status",
    "variant_qc_reason_codes",
}


@dataclass(frozen=True)
class LambdaFit:
    lambda_value: float
    alpha: pd.DataFrame
    pip: pd.DataFrame
    credible_sets: pd.DataFrame
    converged: bool


@dataclass(frozen=True)
class SignalContractBundle:
    signal_alpha: tuple[dict[str, object], ...]
    signal_qc: tuple[dict[str, object], ...]
    lambda_stability: tuple[dict[str, object], ...]
    flat_contract: tuple[dict[str, object], ...]


def _require(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise SchemaError(f"{label} missing columns: {', '.join(missing)}")


def alpha_wide_to_long(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize the R wide alpha export without confusing alpha with PIP."""

    if ALPHA_COLUMNS.issubset(frame.columns):
        result = frame.loc[:, sorted(ALPHA_COLUMNS)].copy()
    elif "signal_index" in frame.columns:
        result = frame.melt(
            id_vars=["signal_index"], var_name="variant_id_grch38", value_name="alpha_raw"
        ).rename(columns={"signal_index": "component_index"})
    else:
        raise SchemaError("alpha table must be long format or contain signal_index")
    result["component_index"] = result.component_index.astype(int)
    result["variant_id_grch38"] = result.variant_id_grch38.astype(str)
    result["alpha_raw"] = result.alpha_raw.astype(float)
    if result.duplicated(["component_index", "variant_id_grch38"]).any():
        raise SchemaError("alpha table contains duplicate component/variant rows")
    return result.sort_values(["component_index", "variant_id_grch38"]).reset_index(drop=True)


def _signal_id(locus_id: str, component_index: int) -> str:
    return f"{locus_id}::susie_L{component_index:02d}"


def _normalize_cs(frame: pd.DataFrame, locus_id: str) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "component_index", "variant_id_grch38", "cs_id", "cs_purity", "cs_coverage"
            ]
        )
    values = frame.copy()
    if "variant_id" in values and "variant_id_grch38" not in values:
        values = values.rename(columns={"variant_id": "variant_id_grch38"})
    if "component_index" not in values:
        source = values.get("signal_id", values.get("cs_id"))
        if source is None:
            raise SchemaError("credible-set table requires component_index or signal_id")
        extracted = source.astype(str).str.extract(r"(\d+)$", expand=False)
        if extracted.isna().any():
            raise SchemaError("could not derive component_index from credible-set signal_id")
        values["component_index"] = extracted.astype(int)
    _require(values, {"component_index", "variant_id_grch38", "cs_purity"}, "credible sets")
    if "cs_coverage" not in values:
        values["cs_coverage"] = 0.95
    values["component_index"] = values.component_index.astype(int)
    if "cs_id" not in values:
        values["cs_id"] = values.component_index.map(
            lambda index: f"{locus_id}::CS{int(index):02d}"
        )
    if values.duplicated(["component_index", "variant_id_grch38"]).any():
        raise SchemaError("credible-set table contains duplicate members")
    return values


def _normalize_pip(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame.copy()
    aliases = {}
    if "variant_id" in values and "variant_id_grch38" not in values:
        aliases["variant_id"] = "variant_id_grch38"
    if "pip" in values and "variant_pip" not in values:
        aliases["pip"] = "variant_pip"
    values = values.rename(columns=aliases)
    _require(values, {"variant_id_grch38", "variant_pip"}, "PIP table")
    if values.variant_id_grch38.duplicated().any():
        raise SchemaError("PIP table contains duplicate variants")
    return values


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator > 0.0 else 0.0


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def match_lambda_signals(
    *,
    run_id: str,
    ld_reference_id: str,
    locus_id: str,
    selected: LambdaFit,
    comparisons: Sequence[LambdaFit],
    expected_lambdas: Sequence[float],
) -> list[dict[str, object]]:
    """Match components one-to-one by alpha cosine and emit auditable stability rows."""

    selected_alpha = alpha_wide_to_long(selected.alpha)
    selected_pivot = selected_alpha.pivot(
        index="component_index", columns="variant_id_grch38", values="alpha_raw"
    ).fillna(0.0)
    selected_cs = _normalize_cs(selected.credible_sets, locus_id)
    selected_pip = _normalize_pip(selected.pip).set_index("variant_id_grch38")[
        "variant_pip"
    ].astype(float)
    expected = {round(float(value), 12) for value in expected_lambdas}
    observed = {round(float(item.lambda_value), 12) for item in comparisons}
    grid_complete = expected.issubset(observed)
    rows: list[dict[str, object]] = []

    for comparison in comparisons:
        compared_alpha = alpha_wide_to_long(comparison.alpha)
        compared_pivot = compared_alpha.pivot(
            index="component_index", columns="variant_id_grch38", values="alpha_raw"
        ).fillna(0.0)
        common_variants = selected_pivot.columns.intersection(compared_pivot.columns)
        selected_components = list(selected_pivot.index)
        compared_components = list(compared_pivot.index)
        similarity = np.zeros((len(selected_components), len(compared_components)))
        for i, left_index in enumerate(selected_components):
            for j, right_index in enumerate(compared_components):
                similarity[i, j] = _cosine(
                    selected_pivot.loc[left_index, common_variants].to_numpy(float),
                    compared_pivot.loc[right_index, common_variants].to_numpy(float),
                )
        row_indices, column_indices = linear_sum_assignment(-similarity)
        matches = {selected_components[i]: compared_components[j] for i, j in zip(row_indices, column_indices)}

        comparison_pip = _normalize_pip(comparison.pip).set_index("variant_id_grch38")[
            "variant_pip"
        ].astype(float)
        common_pip = selected_pip.index.intersection(comparison_pip.index)
        rho = float("nan")
        maximum_delta = float("nan")
        if len(common_pip) >= 2:
            rho = float(spearmanr(selected_pip.loc[common_pip], comparison_pip.loc[common_pip]).statistic)
            maximum_delta = float(
                np.max(np.abs(selected_pip.loc[common_pip] - comparison_pip.loc[common_pip]))
            )
        selected_top = set(selected_pip.nlargest(min(50, len(selected_pip))).index)
        compared_top = set(comparison_pip.nlargest(min(50, len(comparison_pip))).index)
        compared_cs = _normalize_cs(comparison.credible_sets, locus_id)

        for component_index in selected_components:
            matched_index = matches.get(component_index)
            matched = matched_index is not None
            left_members = set(
                selected_cs.loc[
                    selected_cs.component_index == component_index, "variant_id_grch38"
                ].astype(str)
            )
            right_members = set()
            if matched:
                right_members = set(
                    compared_cs.loc[
                        compared_cs.component_index == matched_index, "variant_id_grch38"
                    ].astype(str)
                )
            rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "ld_reference_id": ld_reference_id,
                    "locus_id": locus_id,
                    "signal_id": _signal_id(locus_id, int(component_index)),
                    "comparison_lambda": float(comparison.lambda_value),
                    "matched_signal_id": (
                        _signal_id(locus_id, int(matched_index)) if matched else None
                    ),
                    "matched": matched,
                    "grid_complete": grid_complete,
                    "comparison_converged": bool(comparison.converged),
                    "pip_spearman_vs_selected": rho if math.isfinite(rho) else None,
                    "pip_max_abs_delta_vs_selected": (
                        maximum_delta if math.isfinite(maximum_delta) else None
                    ),
                    "top50_jaccard_vs_selected": _jaccard(selected_top, compared_top),
                    "alpha_cosine_similarity": (
                        float(similarity[selected_components.index(component_index), compared_components.index(matched_index)])
                        if matched
                        else None
                    ),
                    "credible_set_jaccard": _jaccard(left_members, right_members),
                }
            )
    return rows


def build_signal_contract(
    *,
    run_id: str,
    ld_reference_id: str,
    analysis_role: str,
    locus_id: str,
    variants: pd.DataFrame,
    selected_fit: LambdaFit,
    comparisons: Sequence[LambdaFit] = (),
    expected_lambdas: Sequence[float] = (),
    ld_qc_status: str,
    shrinkage_tier: str,
    min_retained_alpha_mass: float = 0.95,
    min_cs_purity: float = 0.50,
    original_mass_tolerance: float = 1e-6,
) -> SignalContractBundle:
    _require(variants, VARIANT_COLUMNS, "variant manifest")
    if variants.variant_id_grch38.duplicated().any():
        raise SchemaError("variant manifest contains duplicate GRCh38 variant IDs")
    alpha = alpha_wide_to_long(selected_fit.alpha)
    pip = _normalize_pip(selected_fit.pip)
    cs = _normalize_cs(selected_fit.credible_sets, locus_id)
    manifest = variants.set_index("variant_id_grch38", drop=False)
    pip_by_variant = pip.set_index("variant_id_grch38").variant_pip.astype(float)

    stability = match_lambda_signals(
        run_id=run_id,
        ld_reference_id=ld_reference_id,
        locus_id=locus_id,
        selected=selected_fit,
        comparisons=comparisons,
        expected_lambdas=expected_lambdas,
    ) if comparisons else []
    stability_by_component: dict[int, list[dict[str, object]]] = {}
    for item in stability:
        component = int(str(item["signal_id"]).rsplit("L", 1)[1])
        stability_by_component.setdefault(component, []).append(item)

    alpha_rows: list[dict[str, object]] = []
    qc_rows: list[dict[str, object]] = []
    for component_index, component in alpha.groupby("component_index", sort=True):
        signal_id = _signal_id(locus_id, int(component_index))
        original_mass = math.fsum(component.alpha_raw.astype(float))
        reasons: list[str] = []
        if abs(original_mass - 1.0) > original_mass_tolerance:
            reasons.append("ALPHA_ORIGINAL_MASS_INVALID")
        unknown = set(component.variant_id_grch38).difference(manifest.index)
        if unknown:
            raise SchemaError(f"alpha contains {len(unknown)} variants absent from manifest")
        passed = component.variant_id_grch38.map(
            lambda value: str(manifest.loc[value, "variant_qc_status"]).upper() == "PASS"
        )
        retained_mass = math.fsum(component.loc[passed, "alpha_raw"].astype(float))
        if retained_mass < min_retained_alpha_mass:
            reasons.append("RETAINED_ALPHA_MASS_LOW")
        component_cs = cs.loc[cs.component_index == component_index]
        cs_id = str(component_cs.cs_id.iloc[0]) if not component_cs.empty else None
        cs_purity = float(component_cs.cs_purity.min()) if not component_cs.empty else None
        cs_coverage = float(component_cs.cs_coverage.iloc[0]) if not component_cs.empty else None
        if component_cs.empty:
            reasons.append("NO_CREDIBLE_SET")
        elif cs_purity is None or cs_purity < min_cs_purity:
            reasons.append("CS_PURITY_LOW")
        if not selected_fit.converged:
            reasons.append("SUSIE_NOT_CONVERGED")
        if ld_qc_status not in {"PASS", "PASS_PRIMARY", "PASS_SENSITIVITY"}:
            reasons.append("LD_QC_NOT_PASS")
        component_stability = stability_by_component.get(int(component_index), [])
        if expected_lambdas and (
            not component_stability
            or not all(bool(item["grid_complete"]) for item in component_stability)
        ):
            reasons.append("LAMBDA_STABILITY_INCOMPLETE")
        if component_stability and not all(bool(item["comparison_converged"]) for item in component_stability):
            reasons.append("LAMBDA_SUSIE_NOT_CONVERGED")
        if component_stability and not all(bool(item["matched"]) for item in component_stability):
            reasons.append("LAMBDA_SIGNAL_UNMATCHED")
        signal_status = "PASS" if not reasons else "EXCLUDED"

        cs_members = set(component_cs.variant_id_grch38.astype(str))
        for row, qc_pass in zip(component.itertuples(index=False), passed, strict=True):
            variant_id = str(row.variant_id_grch38)
            variant = manifest.loc[variant_id]
            normalized = (
                float(row.alpha_raw) / retained_mass
                if signal_status == "PASS" and bool(qc_pass) and retained_mass > 0.0
                else None
            )
            alpha_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "ld_reference_id": ld_reference_id,
                    "analysis_role": analysis_role,
                    "locus_id": locus_id,
                    "signal_id": signal_id,
                    "component_index": int(component_index),
                    "variant_id_grch38": variant_id,
                    "chrom": str(variant.chrom),
                    "pos": int(variant.pos),
                    "ref": str(variant.ref),
                    "alt": str(variant.alt),
                    "alpha_raw": float(row.alpha_raw),
                    "alpha_retained_norm": normalized,
                    "variant_pip": float(pip_by_variant.get(variant_id, 0.0)),
                    "variant_qc_status": str(variant.variant_qc_status),
                    "variant_qc_reason_codes": list(variant.variant_qc_reason_codes or []),
                    "cs_id": cs_id,
                    "cs_member": variant_id in cs_members,
                }
            )
        qc_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "ld_reference_id": ld_reference_id,
                "analysis_role": analysis_role,
                "locus_id": locus_id,
                "signal_id": signal_id,
                "component_index": int(component_index),
                "alpha_original_mass": original_mass,
                "retained_alpha_mass": retained_mass,
                "cs_id": cs_id,
                "cs_coverage": cs_coverage,
                "cs_purity": cs_purity,
                "selected_lambda": float(selected_fit.lambda_value),
                "susie_converged": bool(selected_fit.converged),
                "ld_qc_status": ld_qc_status,
                "shrinkage_tier": shrinkage_tier,
                "signal_qc_status": signal_status,
                "exclusion_reason_codes": sorted(set(reasons)),
            }
        )

    stability_by_signal: dict[str, list[dict[str, object]]] = {}
    for row in stability:
        stability_by_signal.setdefault(str(row["signal_id"]), []).append(row)
    qc_by_signal = {str(row["signal_id"]): row for row in qc_rows}
    flat_rows: list[dict[str, object]] = []
    for row in alpha_rows:
        qc = qc_by_signal[str(row["signal_id"])]
        metrics = stability_by_signal.get(str(row["signal_id"]), [])
        flat_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "locus_id": row["locus_id"],
                "signal_id": row["signal_id"],
                "variant_id_grch38": row["variant_id_grch38"],
                "chrom": row["chrom"],
                "pos": row["pos"],
                "ref": row["ref"],
                "alt": row["alt"],
                "alpha_raw": row["alpha_raw"],
                "alpha_retained_norm": row["alpha_retained_norm"],
                "variant_pip": row["variant_pip"],
                "cs_id": row["cs_id"],
                "cs_purity": qc["cs_purity"],
                "selected_lambda": qc["selected_lambda"],
                "lambda_stability_metrics": {
                    "grid_complete": all(bool(item["grid_complete"]) for item in metrics) if metrics else False,
                    "all_converged": all(bool(item["comparison_converged"]) for item in metrics) if metrics else False,
                    "min_pip_spearman": min((item["pip_spearman_vs_selected"] for item in metrics if item["pip_spearman_vs_selected"] is not None), default=None),
                    "max_pip_abs_delta": max((item["pip_max_abs_delta_vs_selected"] for item in metrics if item["pip_max_abs_delta_vs_selected"] is not None), default=None),
                    "min_top50_jaccard": min((float(item["top50_jaccard_vs_selected"]) for item in metrics), default=None),
                    "min_alpha_cosine": min((float(item["alpha_cosine_similarity"]) for item in metrics if item["alpha_cosine_similarity"] is not None), default=None),
                    "min_cs_jaccard": min((float(item["credible_set_jaccard"]) for item in metrics), default=None),
                    "all_matched": all(bool(item["matched"]) for item in metrics) if metrics else False,
                },
                "retained_alpha_mass": qc["retained_alpha_mass"],
                "ld_qc_status": qc["ld_qc_status"],
            }
        )
    return SignalContractBundle(
        tuple(alpha_rows), tuple(qc_rows), tuple(stability), tuple(flat_rows)
    )


def write_signal_contract(bundle: SignalContractBundle, output_dir: str | Path) -> None:
    root = Path(output_dir)
    write_parquet("signal_alpha", bundle.signal_alpha, root / "signal_alpha.parquet")
    write_parquet("signal_qc", bundle.signal_qc, root / "signal_qc.parquet")
    write_parquet("lambda_stability", bundle.lambda_stability, root / "lambda_stability.parquet")
    write_parquet(
        "finemap_signal_contract", bundle.flat_contract, root / "finemap_signal_contract.parquet"
    )
