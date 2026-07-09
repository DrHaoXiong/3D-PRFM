import math

from rpfm.finemap import qc_susie_alpha
from rpfm.inference import LinearPathModel, aggregate_path_scores, infer_signal


def _row(context, weight, covered=True):
    return {
        "variant_id_grch38": "1:10:A:G",
        "element_id": f"E:{context}",
        "gene_id": "ENSG00000000001",
        "context_id": context,
        "projection_weight": weight,
        "coverage_binary": covered,
        "contact_log1p": 1.0,
        "enhancer_activity_log1p": 1.0,
        "promoter_activity_log1p": 0.0,
        "distance_log1p_abs": 1.0,
        "promoter_degree_percentile": 0.5,
        "coverage_score": 1.0,
        "assay_quality": 1.0,
    }


def test_missing_context_does_not_change_gene_mass_and_cell_support_is_conditional():
    model = LinearPathModel.toy()
    base = aggregate_path_scores([_row("blood", 1.0)], model)
    with_missing = aggregate_path_scores(
        [_row("blood", 1.0), _row("missing", 0.0, covered=False)], model
    )
    assert base.gene_scores == with_missing.gene_scores
    alpha = qc_susie_alpha("s1", {"1:10:A:G": 1.0}, {"1:10:A:G": True})
    result = infer_signal(
        alpha,
        with_missing.gene_scores,
        {"1:10:A:G": 0.7},
        context_scores=with_missing.context_scores,
    )
    assert math.isclose(result.total_probability, 1.0)
    assert result.cell_support["1:10:A:G"]["ENSG00000000001"] == {"blood": 1.0}
    assert math.isclose(result.triplet_scores[0]["exploratory_triplet_score"], 0.7)


def test_path_and_source_order_are_invariant_and_exact_duplicates_are_idempotent():
    model = LinearPathModel.toy()
    rows = [_row("blood", 0.6), _row("immune", 0.4)]
    first = aggregate_path_scores(rows, model)
    second = aggregate_path_scores(list(reversed(rows)) + [rows[0]], model)
    assert first.gene_scores == second.gene_scores
    assert first.context_scores == second.context_scores
    assert second.diagnostics["exact_duplicate_count"] == 1
