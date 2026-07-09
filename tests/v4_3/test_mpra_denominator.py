from __future__ import annotations

from pathlib import Path

import pandas as pd

from rpfm.domain.v4_3.mpra_denominator import (
    V43MpraDenominatorConfig,
    _classify_variant_effect,
    _read_mpravardb_bed,
    run_v4_3_mpra_variant_effect_denominator_rescue,
)


SAMPLE_BED = """chr1\t10\t11\trs1\t0\t.\t10\t11\t190,190,190\tA\tG\trs1\ttrait\tK562\texp\t0.5\t0.001\t0.01\tStudy A\t0.5\t0.001\t0.01
chr1\t20\t21\trs2\t0\t.\t20\t21\t190,190,190\tC\tT\trs2\ttrait\tK562\texp\t0.1\t0.50\t0.80\tStudy A\t0.1\t0.50\t0.80
chr1\t30\t31\trs3\t0\t.\t30\t31\t190,190,190\tG\tA\trs3\ttrait\tGM12878\texp\t0.2\t0.01\t0.20\tStudy B\t0.2\t0.01\t0.20
chr1\t40\t41\trs4\t0\t.\t40\t41\t190,190,190\tT\tC,G\trs4\ttrait\tGM12878\texp\t0.2\tNA\tNA\tStudy B\t0.2\tNA\tNA
"""


def test_mpravardb_parser_builds_single_alt_variant_ids(tmp_path: Path) -> None:
    bed = tmp_path / "sample.bed"
    bed.write_text(SAMPLE_BED, encoding="utf-8")
    frame = _read_mpravardb_bed(bed)
    assert frame.loc[0, "variant_id_grch38"] == "chr1:11:A:G"
    assert frame.loc[3, "variant_id_grch38"] == ""
    assert frame.loc[3, "allele_mapping_status"] == "multi_alt_not_split"


def test_variant_effect_status_classification(tmp_path: Path) -> None:
    bed = tmp_path / "sample.bed"
    bed.write_text(SAMPLE_BED, encoding="utf-8")
    frame = _classify_variant_effect(
        _read_mpravardb_bed(bed),
        config=V43MpraDenominatorConfig(),
    )
    assert frame.loc[0, "label_status"] == "positive"
    assert frame.loc[1, "label_status"] == "assayed_nonhit"
    assert frame.loc[2, "label_status"] == "ambiguous"
    assert frame.loc[3, "label_status"] == "unusable"


def test_v43_rescue_writes_denominator_outputs(monkeypatch, tmp_path: Path) -> None:
    from rpfm.domain.v4_3 import mpra_denominator

    def fake_download(
        url: str,
        target: Path,
        *,
        config: V43MpraDenominatorConfig,
        executable: bool = False,
    ) -> dict[str, object]:
        del url, config, executable
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fixture")
        return {
            "url": "fixture",
            "http_status": 200,
            "content_length_bytes": 7,
            "probe_status": "HEAD_OK",
            "probe_error": "",
            "local_path": str(target),
            "download_status": "DOWNLOADED",
            "download_error": "",
            "observed_bytes": 7,
            "sha256": "fixture-sha",
        }

    def fake_convert(tool: Path, bigbed: Path, bed_output: Path) -> dict[str, object]:
        del tool, bigbed
        bed_output.parent.mkdir(parents=True, exist_ok=True)
        bed_output.write_text(SAMPLE_BED, encoding="utf-8")
        return {
            "conversion_status": "CONVERTED",
            "returncode": 0,
            "stdout": "",
            "stderr": "",
            "bed_path": str(bed_output),
            "bed_bytes": bed_output.stat().st_size,
        }

    monkeypatch.setattr(mpra_denominator, "_download_file", fake_download)
    monkeypatch.setattr(mpra_denominator, "_run_bigbed_to_bed", fake_convert)
    output = tmp_path / "out"
    decision = run_v4_3_mpra_variant_effect_denominator_rescue(
        V43MpraDenominatorConfig(
            output_dir=output,
            raw_dir=tmp_path / "raw",
            tool_path=tmp_path / "tools" / "bigBedToBed",
        ),
        command=["pytest"],
    )
    assert decision["variant_level_denominator_status"] == "PASS"
    assert decision["gene_level_denominator_status"] == "FAIL_NO_TARGET_GENE_LABELS"
    for name in [
        "v4_3_resource_manifest.tsv",
        "v4_3_conversion_status.json",
        "v4_3_mpravardb_variant_effect_registry.parquet",
        "v4_3_context_denominator_summary.tsv",
        "v4_3_label_status_summary.tsv",
        "v4_3_mpra_denominator_decision.json",
        "v4_3_mpra_denominator_rescue_report.md",
        "v4_3_freeze_manifest.json",
        "provenance.json",
    ]:
        assert (output / name).exists()
    registry = pd.read_parquet(output / "v4_3_mpravardb_variant_effect_registry.parquet")
    assert len(registry) == 4
