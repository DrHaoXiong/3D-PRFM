from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


def _path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    text = str(value)
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if os.name != "nt" and match:
        rest = match.group(2).replace("\\", "/")
        return Path(f"/mnt/{match.group(1).lower()}/{rest}")
    return Path(text)


@dataclass(frozen=True)
class V42CQtlFreezeConfig:
    selection_manifest: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/"
        "v4_2b_qtl_mpra_file_selection_dryrun_20260629/"
        "v4_2b_exact_file_selection_manifest.tsv"
    )
    output_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/v4_2c_qtl_credible_set_freeze_20260629"
    )
    random_seed: int = 20260629
    user_agent: str = "3D-RPFM-V4.2c-qtl-credible-set-freeze/1.0"
    timeout_seconds: int = 60
    workers: int = 6
    retries: int = 2
    chunk_size: int = 1024 * 1024
    max_file_bytes: int = 5_000_000_000
    redownload_mismatched: bool = False


def _select_primary_qtl_rows(manifest: pd.DataFrame) -> pd.DataFrame:
    required = {
        "resource_class",
        "file_role",
        "selection_tier",
        "fetch_url",
        "exact_file_url",
        "content_length_bytes",
        "local_target",
    }
    missing = sorted(required.difference(manifest.columns))
    if missing:
        raise ValueError("selection manifest is missing required columns: " + ", ".join(missing))
    selected = manifest.loc[
        (manifest["resource_class"] == "qtl")
        & (manifest["file_role"] == "credible_sets")
        & (manifest["selection_tier"] == "primary_minimal")
    ].copy()
    selected = selected.sort_values(["study_label", "dataset_id", "resource_id"]).reset_index(
        drop=True
    )
    return selected


def _filename_from_url(url: str) -> str:
    name = url.rstrip("/").split("/")[-1]
    if not name:
        raise ValueError(f"cannot infer filename from URL: {url}")
    return name


def _target_path(row: pd.Series) -> Path:
    target_dir = _path(str(row["local_target"]))
    if target_dir is None:
        raise ValueError("local_target cannot be None")
    return target_dir / _filename_from_url(str(row["fetch_url"] or row["exact_file_url"]))


def _sha256_and_gzip_magic(path: Path, chunk_size: int) -> tuple[str, bool]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        first = handle.read(2)
        gzip_magic_ok = first == b"\x1f\x8b"
        digest.update(first)
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest(), gzip_magic_ok


def _download_to_path(
    url: str,
    target: Path,
    *,
    config: V42CQtlFreezeConfig,
) -> tuple[str, str]:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        partial.unlink()
    last_error = ""
    for attempt in range(max(1, config.retries + 1)):
        request = urllib.request.Request(url, headers={"User-Agent": config.user_agent})
        try:
            with urllib.request.urlopen(request, timeout=config.timeout_seconds) as response:
                with partial.open("wb") as handle:
                    shutil.copyfileobj(response, handle, length=config.chunk_size)
            os.replace(partial, target)
            return "DOWNLOADED", ""
        except Exception as exc:  # noqa: BLE001 - downloader records all network failures.
            last_error = repr(exc)
            if partial.exists():
                partial.unlink()
            if attempt < config.retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            return "DOWNLOAD_FAILED", last_error
    return "DOWNLOAD_FAILED", last_error


def _freeze_one(row_dict: dict[str, Any], config: V42CQtlFreezeConfig) -> dict[str, Any]:
    row = pd.Series(row_dict)
    target = _target_path(row)
    expected_bytes = int(float(row["content_length_bytes"]))
    if expected_bytes > config.max_file_bytes:
        return {
            **row_dict,
            "local_path": str(target),
            "download_status": "SKIPPED_FILE_EXCEEDS_GUARDRAIL",
            "download_error": "",
            "expected_bytes": expected_bytes,
            "observed_bytes": None,
            "size_matches_expected": False,
            "sha256": "",
            "gzip_magic_ok": False,
        }
    if target.exists():
        observed = target.stat().st_size
        if observed == expected_bytes:
            digest, gzip_magic_ok = _sha256_and_gzip_magic(target, config.chunk_size)
            return {
                **row_dict,
                "local_path": str(target),
                "download_status": "ALREADY_PRESENT",
                "download_error": "",
                "expected_bytes": expected_bytes,
                "observed_bytes": observed,
                "size_matches_expected": True,
                "sha256": digest,
                "gzip_magic_ok": gzip_magic_ok,
            }
        if not config.redownload_mismatched:
            return {
                **row_dict,
                "local_path": str(target),
                "download_status": "EXISTING_SIZE_MISMATCH_NOT_OVERWRITTEN",
                "download_error": "",
                "expected_bytes": expected_bytes,
                "observed_bytes": observed,
                "size_matches_expected": False,
                "sha256": "",
                "gzip_magic_ok": False,
            }
    status, error = _download_to_path(str(row["fetch_url"]), target, config=config)
    observed = target.stat().st_size if target.exists() else None
    size_ok = observed == expected_bytes
    digest = ""
    gzip_magic_ok = False
    if target.exists():
        digest, gzip_magic_ok = _sha256_and_gzip_magic(target, config.chunk_size)
    return {
        **row_dict,
        "local_path": str(target),
        "download_status": status,
        "download_error": error,
        "expected_bytes": expected_bytes,
        "observed_bytes": observed,
        "size_matches_expected": bool(size_ok),
        "sha256": digest,
        "gzip_magic_ok": bool(gzip_magic_ok),
    }


def _write_output_freeze_manifest(output: Path, schema_version: str) -> None:
    freeze_path = output / "v4_2c_freeze_manifest.json"
    files = [
        {
            "relative_path": path.relative_to(output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != freeze_path
    ]
    freeze_path.write_text(
        json.dumps({"schema_version": schema_version, "files": files}, indent=2) + "\n",
        encoding="utf-8",
    )


def run_v4_2c_qtl_credible_set_freeze(
    config: V42CQtlFreezeConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    manifest_path = _path(config.selection_manifest)
    output = _path(config.output_dir)
    if manifest_path is None or output is None:
        raise ValueError("selection_manifest and output_dir cannot be None")
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    (output / "scripts").mkdir(exist_ok=True)

    manifest = pd.read_csv(manifest_path, sep="\t")
    selected = _select_primary_qtl_rows(manifest)
    selected.to_csv(output / "v4_2c_selected_qtl_manifest.tsv", sep="\t", index=False)

    if selected.empty:
        raise ValueError("no primary_minimal QTL credible-set rows found")
    rows = selected.to_dict(orient="records")
    workers = max(1, int(config.workers))
    if workers == 1:
        status_rows = [_freeze_one(row, config) for row in rows]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            status_rows = list(executor.map(lambda row: _freeze_one(row, config), rows))
    status = pd.DataFrame(status_rows)
    status.to_csv(output / "v4_2c_download_status.tsv", sep="\t", index=False)
    checksum_columns = [
        "resource_id",
        "dataset_id",
        "study_label",
        "sample_group",
        "exact_file_url",
        "fetch_url",
        "local_path",
        "expected_bytes",
        "observed_bytes",
        "size_matches_expected",
        "gzip_magic_ok",
        "sha256",
        "download_status",
    ]
    status.loc[:, checksum_columns].to_csv(
        output / "v4_2c_checksum_manifest.tsv",
        sep="\t",
        index=False,
    )

    ok_statuses = {"DOWNLOADED", "ALREADY_PRESENT"}
    success = status["download_status"].isin(ok_statuses) & status[
        "size_matches_expected"
    ].astype(bool) & status["gzip_magic_ok"].astype(bool)
    total_expected = int(status["expected_bytes"].sum())
    total_observed = int(status.loc[success, "observed_bytes"].sum())
    summary = {
        "schema_version": "4.2c.0",
        "analysis": "qtl_credible_set_freeze",
        "source_manifest": str(manifest_path),
        "selected_files": int(len(status)),
        "downloaded_files": int((status["download_status"] == "DOWNLOADED").sum()),
        "already_present_files": int((status["download_status"] == "ALREADY_PRESENT").sum()),
        "successful_frozen_files": int(success.sum()),
        "failed_files": int((~success).sum()),
        "all_files_frozen": bool(success.all()),
        "expected_total_bytes": total_expected,
        "observed_success_bytes": total_observed,
        "expected_total_gb": total_expected / (1024**3),
        "observed_success_gb": total_observed / (1024**3),
        "downloaded_large_files": False,
        "excluded_by_policy": {
            "lbf_variable": True,
            "secondary_qtl": True,
            "gtex_imported_sumstats": True,
            "mpra_portal_exports": True,
        },
    }
    (output / "v4_2c_qtl_freeze_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    failures = status.loc[~success].copy()
    failures.to_csv(output / "v4_2c_failures.tsv", sep="\t", index=False)
    report = f"""# 3D-RPFM V4.2c QTL credible-set freeze

This run downloaded and froze only the V4.2b primary blood/immune `ge` eQTL
Catalogue SuSiE credible-set files.

## Status

- Selected files: {summary["selected_files"]}
- Successful frozen files: {summary["successful_frozen_files"]}
- Downloaded files: {summary["downloaded_files"]}
- Already present files: {summary["already_present_files"]}
- Failed files: {summary["failed_files"]}
- Expected compressed size: {summary["expected_total_gb"]:.3f} GB
- Observed frozen size: {summary["observed_success_gb"]:.3f} GB

## Policy exclusions

The following were intentionally not downloaded in V4.2c:

- optional eQTL Catalogue SuSiE LBF files;
- secondary non-GE QTL credible sets;
- GTEx imported full summary statistics;
- MPRA portal exports or interactive query downloads.

## Interpretation

V4.2c creates a frozen QTL support resource. It does not create variant-level
regulatory-effect labels, assayed non-hit denominators, or a performance-claim
benchmark.
"""
    (output / "v4_2c_qtl_freeze_report.md").write_text(report, encoding="utf-8")
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": "4.2c.0",
                "analysis": "qtl_credible_set_freeze",
                "selection_manifest": str(manifest_path),
                "output_dir": str(output),
                "workers": config.workers,
                "retries": config.retries,
                "max_file_bytes": config.max_file_bytes,
                "redownload_mismatched": config.redownload_mismatched,
            },
            input_paths=[manifest_path],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    _write_output_freeze_manifest(output, "4.2c.0")
    return summary
