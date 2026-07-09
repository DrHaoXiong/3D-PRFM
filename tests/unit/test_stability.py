from rpfm.reporting import compare_gene_assignments


def test_sensitivity_only_reference_never_enters_high_confidence_set():
    result = compare_gene_assignments(
        {"G1": 0.7}, 0.3, {"G1": 0.7}, 0.3,
        primary_ld_qc_status="PASS_PRIMARY",
        sensitivity_ld_qc_status="SENSITIVITY_ONLY",
    )
    assert result.stability_pass is True
    assert result.high_confidence_eligible is False
    assert result.interpretation == "provisional_stability_only"
