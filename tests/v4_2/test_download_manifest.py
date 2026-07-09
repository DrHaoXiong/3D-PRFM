from __future__ import annotations

from pathlib import Path

import pandas as pd

from rpfm.domain.v4_2.download_manifest import V42DryRunConfig, _local_rows, run_v4_2_download_manifest_dry_run


def test_local_rows_do_not_create_download_budget(tmp_path: Path) -> None:
    local = tmp_path / "local"
    local.mkdir()
    (local / "x.txt").write_text("abc", encoding="utf-8")
    config = V42DryRunConfig(local_abc_root=local, local_sting_root=local, local_v4_1_root=local)
    rows = _local_rows(config)
    assert rows
    assert all(row["download_action"] == "no_download_local_exists" for row in rows)


def test_dryrun_writes_manifest_without_large_downloads(tmp_path: Path) -> None:
    local = tmp_path / "local"
    local.mkdir()
    config = V42DryRunConfig(
        output_dir=tmp_path / "out",
        local_abc_root=local,
        local_sting_root=local,
        local_v4_1_root=local,
        encode_accessions=(),
        timeout_seconds=5,
    )
    summary = run_v4_2_download_manifest_dry_run(config, command=["test"])
    manifest = pd.read_csv(config.output_dir / "v4_2_download_manifest_dryrun.tsv", sep="\t")
    assert summary["dry_run_only"] is True
    assert summary["downloaded_large_files"] is False
    assert not manifest.empty
