from __future__ import annotations

from rpfm.finemap import qc_susie_alpha
from rpfm.inference import LinearPathModel, ReasonCodes, aggregate_path_scores, infer_signal


def toy_payload() -> dict[str, object]:
    return {
        "signal_id": "toy_signal_1",
        "variants": [
            {"variant_id": "v1", "alpha": 0.60, "qc_pass": True},
            {"variant_id": "v2", "alpha": 0.38, "qc_pass": True},
            {"variant_id": "v3", "alpha": 0.02, "qc_pass": False},
        ],
        "assignability": {"v1": 0.80, "v2": 0.25},
        "path_features": [
            {
                "variant_id_grch38": variant,
                "element_id": element,
                "gene_id": gene,
                "context_id": context,
                "projection_weight": 1.0,
                "coverage_binary": True,
                "contact_log1p": contact,
                "enhancer_activity_log1p": activity,
                "promoter_activity_log1p": 0.0,
                "distance_log1p_abs": distance,
                "promoter_degree_percentile": 0.2,
                "coverage_score": 1.0,
                "assay_quality": 1.0,
            }
            for variant, element, gene, context, contact, activity, distance in (
                ("v1", "E1", "GENE_A", "blood", 2.0, 1.0, 2.0),
                ("v1", "E2", "GENE_B", "blood", 0.5, 0.2, 4.0),
                ("v2", "E3", "GENE_A", "blood", 0.2, 0.1, 3.0),
                ("v2", "E4", "GENE_C", "blood", 1.1, 0.8, 2.0),
            )
        ],
        "reason_codes": {"v2": {"missing_coverage": True}},
    }


def run_toy_benchmark(
    *, min_retained_mass: float = 0.95, assignment_threshold: float = 0.8
) -> dict[str, object]:
    payload = toy_payload()
    alpha_qc = qc_susie_alpha(
        str(payload["signal_id"]),
        {str(row["variant_id"]): float(row["alpha"]) for row in payload["variants"]},
        {str(row["variant_id"]): bool(row["qc_pass"]) for row in payload["variants"]},
        min_retained_mass=min_retained_mass,
    )
    reasons = {
        variant_id: ReasonCodes(**values)
        for variant_id, values in payload["reason_codes"].items()
    }
    aggregation = aggregate_path_scores(payload["path_features"], LinearPathModel.toy())
    inference = infer_signal(
        alpha_qc,
        aggregation.gene_scores,
        payload["assignability"],
        assignment_threshold=assignment_threshold,
        reason_codes=reasons,
        context_scores=aggregation.context_scores,
    )
    return {
        "model": LinearPathModel.toy().to_dict(),
        "aggregation_diagnostics": dict(aggregation.diagnostics),
        "alpha_qc": alpha_qc.to_dict(),
        "inference": inference.to_dict(),
    }
