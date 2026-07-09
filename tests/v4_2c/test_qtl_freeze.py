from __future__ import annotations

from pathlib import Path

import pandas as pd

from rpfm.domain.v4_2c.qtl_freeze import (
    V42CQtlFreezeConfig,
    _select_primary_qtl_rows,
    run_v4_2c_qtl_credible_set_freeze,
)


def _manifest(local_target: Path, size: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "resource_id": "QTD000001_credible_sets",
                "source": "eQTL Catalogue",
                "dataset_id": "QTD000001",
                "study_label": "Alasoo_2018",
                "sample_group": "macrophage",
                "resource_class": "qtl",
                "file_role": "credible_sets",
                "selection_tier": "primary_minimal",
                "exact_file_url": "ftp://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS/QTD/QTD.credible_sets.tsv.gz",
                "fetch_url": "http://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS/QTD/QTD.credible_sets.tsv.gz",
                "content_length_bytes": size,
                "local_target": str(local_target),
            },
            {
                "resource_id": "QTD000001_lbf_variable",
                "source": "eQTL Catalogue",
                "dataset_id": "QTD000001",
                "study_label": "Alasoo_2018",
                "sample_group": "macrophage",
                "resource_class": "qtl",
                "file_role": "lbf_variable",
                "selection_tier": "optional_support_not_minimal",
                "exact_file_url": "ftp://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS/QTD/QTD.lbf_variable.txt.gz",
                "fetch_url": "http://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS/QTD/QTD.lbf_variable.txt.gz",
                "content_length_bytes": 999,
                "local_target": str(local_target),
            },
        ]
    )


def test_select_primary_qtl_rows_excludes_lbf(tmp_path: Path) -> None:
    selected = _select_primary_qtl_rows(_manifest(tmp_path, 4))
    assert len(selected) == 1
    assert selected.iloc[0]["file_role"] == "credible_sets"
    assert selected.iloc[0]["selection_tier"] == "primary_minimal"


def test_v42c_freeze_writes_checksums(monkeypatch, tmp_path: Path) -> None:
    from rpfm.domain.v4_2c import qtl_freeze

    payload = b"\x1f\x8bfixture"
    manifest_path = tmp_path / "selection.tsv"
    _manifest(tmp_path / "raw", len(payload)).to_csv(manifest_path, sep="\t", index=False)

    def fake_download(
        url: str,
        target: Path,
        *,
        config: V42CQtlFreezeConfig,
    ) -> tuple[str, str]:
        del url, config
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return "DOWNLOADED", ""

    monkeypatch.setattr(qtl_freeze, "_download_to_path", fake_download)
    output = tmp_path / "out"
    summary = run_v4_2c_qtl_credible_set_freeze(
        V42CQtlFreezeConfig(
            selection_manifest=manifest_path,
            output_dir=output,
            workers=1,
        ),
        command=["pytest"],
    )
    assert summary["all_files_frozen"] is True
    assert summary["successful_frozen_files"] == 1
    for name in [
        "v4_2c_selected_qtl_manifest.tsv",
        "v4_2c_download_status.tsv",
        "v4_2c_checksum_manifest.tsv",
        "v4_2c_qtl_freeze_summary.json",
        "v4_2c_qtl_freeze_report.md",
        "v4_2c_freeze_manifest.json",
        "provenance.json",
    ]:
        assert (output / name).exists()
    checksums = pd.read_csv(output / "v4_2c_checksum_manifest.tsv", sep="\t")
    assert bool(checksums.iloc[0]["gzip_magic_ok"]) is True
