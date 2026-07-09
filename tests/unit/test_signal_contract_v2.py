import math

import pandas as pd

from rpfm.finemap import LambdaFit, build_signal_contract


def _fit(lambda_value: float, swap: bool = False) -> LambdaFit:
    alpha = pd.DataFrame(
        {
            "component_index": [1, 1, 1, 2, 2, 2],
            "variant_id_grch38": ["1:10:A:G", "1:20:C:T", "1:30:G:A"] * 2,
            "alpha_raw": ([0.70, 0.25, 0.05, 0.10, 0.20, 0.70] if not swap else [0.10, 0.20, 0.70, 0.70, 0.25, 0.05]),
        }
    )
    pip = pd.DataFrame(
        {
            "variant_id_grch38": ["1:10:A:G", "1:20:C:T", "1:30:G:A"],
            "variant_pip": [0.8, 0.4, 0.7],
        }
    )
    cs = pd.DataFrame(
        {
            "component_index": [1, 1, 2],
            "variant_id_grch38": ["1:10:A:G", "1:20:C:T", "1:30:G:A"],
            "cs_purity": [0.8, 0.8, 0.9],
            "cs_coverage": [0.95, 0.95, 0.95],
        }
    )
    return LambdaFit(lambda_value, alpha, pip, cs, True)


def test_contract_distinguishes_alpha_pip_and_postfit_retained_mass():
    variants = pd.DataFrame(
        {
            "variant_id_grch38": ["1:10:A:G", "1:20:C:T", "1:30:G:A"],
            "chrom": ["1", "1", "1"],
            "pos": [10, 20, 30],
            "ref": ["A", "C", "G"],
            "alt": ["G", "T", "A"],
            "variant_qc_status": ["PASS", "PASS", "FAIL"],
            "variant_qc_reason_codes": [[], [], ["ALLELE_QC_FAIL"]],
        }
    )
    bundle = build_signal_contract(
        run_id="run1",
        ld_reference_id="ukbb",
        analysis_role="primary",
        locus_id="locus1",
        variants=variants,
        selected_fit=_fit(0.01),
        comparisons=[_fit(0.02, swap=True)],
        expected_lambdas=[0.02],
        ld_qc_status="PASS_PRIMARY",
        shrinkage_tier="PRIMARY",
        min_retained_alpha_mass=0.90,
    )
    signal1 = [row for row in bundle.signal_qc if row["component_index"] == 1][0]
    assert math.isclose(signal1["retained_alpha_mass"], 0.95)
    alpha_rows = [
        row for row in bundle.signal_alpha
        if row["component_index"] == 1 and row["alpha_retained_norm"] is not None
    ]
    assert math.isclose(sum(row["alpha_retained_norm"] for row in alpha_rows), 1.0)
    first = next(row for row in alpha_rows if row["variant_id_grch38"] == "1:10:A:G")
    assert first["alpha_raw"] == 0.70
    assert first["variant_pip"] == 0.8
    assert bundle.lambda_stability[0]["grid_complete"] is True

