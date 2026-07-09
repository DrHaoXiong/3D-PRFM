from __future__ import annotations

import gzip
import json

import pandas as pd

from rpfm.domain.tapseq import (
    _library_frame,
    _observed_screen_targets,
    _read_target_genes,
    _significant_pairs,
)


def test_tapseq_candidate_and_positive_tables_are_parsed_without_hits_only_negatives(
    tmp_path,
):
    payload = {
        "chr8_library": [
            ["Coordinates (hg19)", "Protospacer sequence"],
            ["chr8:10-20", "AAAA"],
            ["chr8:10-20", "CCCC"],
        ],
        "significant_pairs": [
            ["Enhancer (hg19 coordinates)", "Gene", "FDR", "Note"],
            ["chr8:10-20", "GENE1", 0.01, "NA"],
            ["chr8:30-40", "CONTROL", 0.01, "control enhancer"],
        ],
    }
    library = _library_frame(payload, "chr8_library", "8")
    positives = _significant_pairs(payload)
    assert len(library) == 1
    assert library.iloc[0]["Element name"] == "chr8:10-20"
    assert len(positives) == 2
    assert positives.note.str.contains("control enhancer").sum() == 1

    gtf = tmp_path / "targets.gtf"
    gtf.write_text(
        "8\tsource\texon\t100\t200\t.\t+\t.\t"
        "gene_id ENSG000001; gene_name GENE1;\n"
        "X\tsource\texon\t100\t200\t.\t+\t.\t"
        "gene_id ENSG000002; gene_name OFF_CHROM;\n",
        encoding="utf-8",
    )
    genes = _read_target_genes(gtf, "8")
    assert genes[["gene_id", "gene_symbol"]].to_dict("records") == [
        {"gene_id": "ENSG000001", "gene_symbol": "GENE1"}
    ]


def test_tapseq_geo_status_defines_observed_perturbations(tmp_path):
    status = tmp_path / "GSM1_TASC_SCREEN_chr8_sample1.pertStatus.csv.gz"
    with gzip.open(status, "wt", encoding="utf-8") as handle:
        handle.write(",cell1,cell2\npert_a,0,1\npert_b,0,0\n")
    chr8 = tmp_path / "chr8.csv"
    chr11 = tmp_path / "chr11.csv"
    pd.DataFrame(
        {"id": ["pert_a", "pert_b"], "target": ["chr8:10-20", "chr8:30-40"]}
    ).to_csv(chr8, index=False)
    pd.DataFrame({"id": [], "target": []}).to_csv(chr11, index=False)
    targets, file_count = _observed_screen_targets(tmp_path, chr8, chr11)
    assert file_count == 1
    assert targets["chr8"] == {"chr8:10-20"}
    assert targets["chr11"] == set()


def test_extracted_supplement_is_json_serializable():
    payload = {"chr8_library": [["a"], [1]], "significant_pairs": [["a"], [1]]}
    assert json.loads(json.dumps(payload)) == payload
