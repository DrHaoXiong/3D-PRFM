from __future__ import annotations

from pathlib import Path

import pandas as pd

from rpfm.learning.crispr import FulcoPreparationConfig, prepare_fulco_workbook


def _write_workbook(path: Path) -> None:
    labels = pd.DataFrame(
        [
            ["chr1", 100, 120, "e1", "GENEA", -0.4, True, 0.95, True, None],
            ["chr1", 100, 120, "e1", "GENEB", 0.0, False, 0.95, True, None],
            ["chr2", 200, 220, "e2", "GENEA", 0.3, True, 0.95, True, None],
            ["chr2", 200, 220, "e2", "GENEB", 0.0, False, 0.40, True, None],
        ],
        columns=[
            "chr",
            "start",
            "end",
            "Element name",
            "Gene",
            "Fraction change in gene expr",
            "Significant",
            "Power to detect 25% effects",
            "Valid E-G connection",
            "Invalidating reason",
        ],
    )
    features = labels.loc[:, ["chr", "start", "end", "Element name", "Gene"]].copy()
    features["class"] = "intergenic"
    features["Cell type"] = "K562"
    features["RNA readout method"] = "FlowFISH Screen"
    features["Reference"] = "This study"
    features["Gene TSS"] = [1000, 2000, 1000, 2000]
    features["Normalized HiC Contacts"] = [2.0, 1.0, 1.0, 0.5]
    features["DHS (RPM)"] = 3.0
    features["H3K27ac (RPM)"] = 4.0
    features["Activity"] = 3.5
    features["ABC Score"] = 0.1
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        labels.to_excel(writer, sheet_name="Supplementary Table 3a", startrow=1, index=False)
        features.to_excel(writer, sheet_name="Supplementary Table 6a", startrow=1, index=False)


def test_fulco_preparation_uses_only_activating_hits_and_powered_nonhits(tmp_path: Path):
    workbook = tmp_path / "fulco.xlsx"
    gtf = tmp_path / "genes.gtf"
    chain = tmp_path / "dummy.chain"
    _write_workbook(workbook)
    gtf.write_text(
        'chr1\ttest\tgene\t1\t10\t.\t+\t.\tgene_id "ENSG000001.2"; gene_name "GENEA";\n'
        'chr1\ttest\tgene\t20\t30\t.\t+\t.\tgene_id "ENSG000002.1"; gene_name "GENEB";\n',
        encoding="utf-8",
    )
    chain.write_text("unused\n", encoding="utf-8")
    result = prepare_fulco_workbook(
        workbook,
        gencode_gtf_path=gtf,
        chain_path=chain,
        hgnc_path=None,
        nasser_k562_path=None,
        config=FulcoPreparationConfig(min_assay_completeness=0.5),
        interval_liftover=lambda chrom, start, end: (chrom, start + 10, end + 10),
    )
    assert result.training_pairs.label.tolist() == [1, 0]
    assert result.training_pairs.gene_id.tolist() == ["ENSG000001", "ENSG000002"]
    assert result.diagnostics["positive_pair_count"] == 1
    assert result.diagnostics["negative_pair_count"] == 1
    reasons = {
        row["Gene"]: row.exclusion_reason_codes
        for _, row in result.audit.loc[result.audit["Element name"].eq("e2")].iterrows()
    }
    assert "SIGNIFICANT_EXPRESSION_INCREASE" in reasons["GENEA"]
    assert "UNDERPOWERED_NONHIT" in reasons["GENEB"]
