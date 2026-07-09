from __future__ import annotations

import gzip
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from rpfm.domain.v4_7.denominator_freeze import (
    _extract_tapseq_supplement,
    _geo_sample_supplement_url,
    _inspect_tabular_file,
    _parse_tapseq_filelist,
    _schema_inspection,
)


def test_geo_sample_url_targets_individual_supplement() -> None:
    url = _geo_sample_supplement_url("GSM4012694_TASC_SCREEN_chr8_sample1.pertStatus.csv.gz")
    assert url == (
        "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4012nnn/GSM4012694/suppl/"
        "GSM4012694_TASC_SCREEN_chr8_sample1.pertStatus.csv.gz"
    )


def test_tapseq_filelist_identifies_screen_status_files(tmp_path: Path) -> None:
    path = tmp_path / "filelist.txt"
    path.write_text(
        "#Archive/File\tName\tTime\tSize\tType\n"
        "Archive\tGSE135497_RAW.tar\t03/25/2020 11:50:14\t183797760\tTAR\n"
        "File\tGSM4012694_TASC_SCREEN_chr8_sample1.pertStatus.csv.gz\t"
        "07/16/2019 05:15:18\t129028\tCSV\n"
        "File\tGSM4012694_TASC_SCREEN_chr8_sample1.counts.csv.gz\t"
        "07/16/2019 05:14:59\t509773\tCSV\n",
        encoding="utf-8",
    )
    out = _parse_tapseq_filelist(path)
    assert int(out["is_screen_status_file"].sum()) == 1
    row = out[out["is_screen_status_file"]].iloc[0]
    assert row["sample_accession"] == "GSM4012694"
    assert row["individual_geo_url"].endswith("/GSM4012694_TASC_SCREEN_chr8_sample1.pertStatus.csv.gz")


def test_schema_inspection_detects_label_gene_query_columns(tmp_path: Path) -> None:
    path = tmp_path / "pairs.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("element\tgene\tFDR\tlabel\n")
        handle.write("chr1:1-2\tGENE1\t0.01\t1\n")
    info = _inspect_tabular_file(path)
    assert info["row_count"] == 1
    assert "FDR" in info["label_column_candidates"]
    assert "gene" in info["gene_column_candidates"]
    assert "element" in info["query_column_candidates"]
    downloads = pd.DataFrame(
        {
            "source_id": ["source"],
            "file_name": ["pairs.tsv.gz"],
            "local_path": [str(path)],
            "download_status": ["DOWNLOADED"],
            "error": [""],
        }
    )
    inspected = _schema_inspection(downloads)
    assert inspected.loc[0, "inspection_status"] == "PASS"


def test_extract_tapseq_supplement_creates_expected_json(tmp_path: Path) -> None:
    table_s2 = tmp_path / "Table_S2.xlsx"
    table_s3 = tmp_path / "Table_S3.xlsx"
    with pd.ExcelWriter(table_s2) as writer:
        pd.DataFrame(
            {
                "Coordinates (hg19)": ["chr8:10-20"],
                "Protospacer sequence": ["AAAA"],
            }
        ).to_excel(writer, sheet_name="Chr 8 enhancer library", index=False)
        pd.DataFrame(
            {
                "Coordinates (hg19)": ["chr11:30-40"],
                "Protospacer sequence": ["CCCC"],
            }
        ).to_excel(writer, sheet_name="Chr 11 enhancer library", index=False)
    with pd.ExcelWriter(table_s3) as writer:
        pd.DataFrame(
            {
                "Enhancer (hg19 coordinates)": ["chr8:10-20"],
                "Gene": ["GENE1"],
                "FDR": [0.01],
            }
        ).to_excel(writer, sheet_name="tableS3", index=False)
    zip_path = tmp_path / "supp.zip"
    with ZipFile(zip_path, "w") as zf:
        zf.write(table_s2, "EMS118361-supplement-Table_S2.xlsx")
        zf.write(table_s3, "EMS118361-supplement-Table_S3.xlsx")
    payload, summary = _extract_tapseq_supplement(zip_path, tmp_path / "out")
    assert payload["chr8_library"][1][0] == "chr8:10-20"
    assert payload["significant_pairs"][1][1] == "GENE1"
    assert "PARSED:significant_pairs" in set(summary["entry_name"])
    assert (tmp_path / "out" / "tapseq_extracted_supplement.json").exists()

