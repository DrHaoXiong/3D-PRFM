from __future__ import annotations

import csv
import gzip
import json
import os
import re
import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pandas as pd

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.7.0"
GEO_GSE135497_FILELIST_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE135nnn/GSE135497/suppl/filelist.txt"
)
EUROPEPMC_TAPSEQ_SUPPLEMENT_ZIP_URL = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7610614/supplementaryFiles"
)
TAPSEQ_GITHUB_RAW_BASE = "https://raw.githubusercontent.com/argschwind/TAPseq_manuscript/master"
TAPSEQ_REQUIRED_GITHUB_FILES = (
    "meta_data/vector_targets_chr8_screen.csv",
    "meta_data/vector_targets_chr11_screen.csv",
    "meta_data/target_gene_panels/target_genes_chr8_screen.gtf",
    "meta_data/target_gene_panels/target_genes_chr11_screen.gtf",
    "meta_data/enhancers_chr8_screen.bed",
    "meta_data/enhancers_chr11_screen.bed",
)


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
class V47DenominatorFreezeConfig:
    v46_recommendations: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/"
        "v4_6_task_matched_denominator_discovery_20260629/"
        "v4_6_minimal_download_recommendations.tsv"
    )
    output_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/"
        "v4_7_denominator_freeze_tapseq_rescue_20260630"
    )
    raw_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/raw/perturbation_denominator/v4_7_20260630"
    )
    random_seed: int = 20260630
    max_auto_download_bytes: int = 250_000_000
    timeout_seconds: int = 120
    redownload_mismatched: bool = False


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _download_url(
    url: str,
    destination: Path,
    *,
    max_bytes: int,
    timeout_seconds: int,
    redownload_mismatched: bool = False,
    expected_size: int | None = None,
) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not redownload_mismatched:
        if expected_size in (None, 0) or destination.stat().st_size == expected_size:
            return {
                "url": url,
                "local_path": str(destination),
                "download_status": "ALREADY_PRESENT",
                "bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
                "downloaded_at_utc": "",
                "error": "",
            }
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "3D-RPFM-v4.7-denominator-freeze"},
    )
    bytes_written = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            header_size = int(response.headers.get("Content-Length") or 0)
            if header_size > max_bytes:
                return {
                    "url": url,
                    "local_path": str(destination),
                    "download_status": "SKIPPED_TOO_LARGE",
                    "bytes": 0,
                    "sha256": "",
                    "downloaded_at_utc": "",
                    "error": f"content-length {header_size} exceeds cap {max_bytes}",
                }
            with tmp.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    bytes_written += len(chunk)
                    if bytes_written > max_bytes:
                        handle.close()
                        tmp.unlink(missing_ok=True)
                        return {
                            "url": url,
                            "local_path": str(destination),
                            "download_status": "SKIPPED_TOO_LARGE",
                            "bytes": 0,
                            "sha256": "",
                            "downloaded_at_utc": "",
                            "error": f"stream exceeded cap {max_bytes}",
                        }
                    handle.write(chunk)
        tmp.replace(destination)
        return {
            "url": url,
            "local_path": str(destination),
            "download_status": "DOWNLOADED",
            "bytes": destination.stat().st_size,
            "sha256": sha256_file(destination),
            "downloaded_at_utc": _now(),
            "error": "",
        }
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        return {
            "url": url,
            "local_path": str(destination),
            "download_status": "FAILED",
            "bytes": 0,
            "sha256": "",
            "downloaded_at_utc": "",
            "error": str(exc),
        }


def _source_subdir(source_id: str) -> str:
    if source_id.startswith("gasperini"):
        return "gasperini_2019_gse120861"
    if source_id.startswith("engreitz"):
        return "engreitz_crispr_comparison"
    return _safe_name(source_id)


def _freeze_gasperini_engreitz(
    recommendations: pd.DataFrame,
    raw_dir: Path,
    *,
    max_bytes: int,
    timeout_seconds: int,
    redownload_mismatched: bool,
) -> pd.DataFrame:
    wanted = recommendations[
        recommendations["source_id"].isin(
            [
                "gasperini_2019_crispri_perturbseq_gse120861",
                "engreitz_crispr_comparison_encode_re2g_benchmark",
            ]
        )
    ].copy()
    rows: list[dict[str, Any]] = []
    for item in wanted.itertuples(index=False):
        source_id = str(item.source_id)
        file_name = str(item.file_name)
        expected_size = int(getattr(item, "bytes", 0) or 0)
        destination = raw_dir / _source_subdir(source_id) / file_name
        result = _download_url(
            str(item.download_url),
            destination,
            max_bytes=max_bytes,
            timeout_seconds=timeout_seconds,
            redownload_mismatched=redownload_mismatched,
            expected_size=expected_size,
        )
        rows.append(
            {
                "resource_group": "gasperini_engreitz_denominator",
                "source_id": source_id,
                "file_name": file_name,
                "expected_bytes": expected_size,
                **result,
            }
        )
    return pd.DataFrame(rows)


def _gzip_text_header(path: Path) -> tuple[list[str], str]:
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        first = handle.readline().rstrip("\n")
    delimiter = "\t" if first.count("\t") >= first.count(",") else ","
    reader = csv.reader([first], delimiter=delimiter)
    return next(reader), delimiter


def _count_gzip_rows(path: Path) -> int:
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        count = sum(1 for _ in handle)
    return max(0, count - 1)


def _sample_gzip(path: Path, delimiter: str, n_rows: int = 5) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        frame = pd.read_csv(handle, sep=delimiter, nrows=n_rows)
    return frame.where(pd.notna(frame), None).to_dict(orient="records")


def _inspect_tabular_file(path: Path) -> dict[str, Any]:
    if path.name.endswith(".gz"):
        columns, delimiter = _gzip_text_header(path)
        row_count = _count_gzip_rows(path)
        sample = _sample_gzip(path, delimiter)
    else:
        with path.open(encoding="utf-8", errors="replace") as handle:
            first = handle.readline().rstrip("\n")
        delimiter = "\t" if first.count("\t") >= first.count(",") else ","
        columns = next(csv.reader([first], delimiter=delimiter))
        with path.open(encoding="utf-8", errors="replace") as handle:
            row_count = max(0, sum(1 for _ in handle) - 1)
        frame = pd.read_csv(path, sep=delimiter, nrows=5)
        sample = frame.where(pd.notna(frame), None).to_dict(orient="records")
    label_candidates = [
        col
        for col in columns
        if re.search(r"label|regulated|signif|hit|fdr|p[-_ ]?value|q[-_ ]?value", col, re.I)
    ]
    gene_candidates = [col for col in columns if re.search(r"gene|target", col, re.I)]
    query_candidates = [
        col
        for col in columns
        if re.search(r"enh|element|grna|guide|region|chrom|start|end|coordinate", col, re.I)
    ]
    return {
        "file_type": "gzip_tabular" if path.name.endswith(".gz") else "tabular",
        "delimiter": "\\t" if delimiter == "\t" else delimiter,
        "row_count": row_count,
        "column_count": len(columns),
        "columns_json": json.dumps(columns, ensure_ascii=False),
        "label_column_candidates": ";".join(label_candidates),
        "gene_column_candidates": ";".join(gene_candidates),
        "query_column_candidates": ";".join(query_candidates),
        "sample_rows_json": json.dumps(sample, ensure_ascii=False, default=str),
    }


def _schema_inspection(downloads: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for item in downloads.itertuples(index=False):
        path = Path(str(item.local_path))
        if str(item.download_status) not in {"DOWNLOADED", "ALREADY_PRESENT"} or not path.exists():
            rows.append(
                {
                    "source_id": item.source_id,
                    "file_name": item.file_name,
                    "inspection_status": "SKIPPED_NOT_DOWNLOADED",
                    "error": str(item.error),
                }
            )
            continue
        try:
            inspection = _inspect_tabular_file(path)
            rows.append(
                {
                    "source_id": item.source_id,
                    "file_name": item.file_name,
                    "local_path": str(path),
                    "inspection_status": "PASS",
                    "error": "",
                    **inspection,
                }
            )
        except Exception as exc:  # pragma: no cover - defensive schema audit
            rows.append(
                {
                    "source_id": item.source_id,
                    "file_name": item.file_name,
                    "local_path": str(path),
                    "inspection_status": "FAIL",
                    "error": str(exc),
                }
            )
    return pd.DataFrame(rows)


def _geo_sample_bucket(sample_accession: str) -> str:
    match = re.match(r"^(GSM)(\d+)$", sample_accession)
    if not match:
        raise ValueError(f"malformed GEO sample accession: {sample_accession}")
    return f"{match.group(1)}{match.group(2)[:4]}nnn"


def _geo_sample_supplement_url(file_name: str) -> str:
    sample = file_name.split("_", maxsplit=1)[0]
    return f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{_geo_sample_bucket(sample)}/{sample}/suppl/{file_name}"


def _parse_tapseq_filelist(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t")
    frame = frame.rename(columns={"#Archive/File": "record_type"})
    frame["is_screen_status_file"] = frame["Name"].astype(str).str.contains(
        r"_TASC_SCREEN_chr(?:8|11)_sample\d+\.pertStatus\.csv\.gz$",
        regex=True,
    )
    frame["is_screen_counts_file"] = frame["Name"].astype(str).str.contains(
        r"_TASC_SCREEN_chr(?:8|11)_sample\d+\.counts\.csv\.gz$",
        regex=True,
    )
    frame["sample_accession"] = frame["Name"].astype(str).str.extract(r"^(GSM\d+)_")[0].fillna("")
    frame["individual_geo_url"] = [
        _geo_sample_supplement_url(name) if status else ""
        for name, status in zip(frame["Name"].astype(str), frame["is_screen_status_file"], strict=True)
    ]
    return frame


def _freeze_tapseq_filelist(
    raw_dir: Path,
    *,
    max_bytes: int,
    timeout_seconds: int,
    redownload_mismatched: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    destination = raw_dir / "tapseq_2020_gse135497" / "geo" / "filelist.txt"
    result = _download_url(
        GEO_GSE135497_FILELIST_URL,
        destination,
        max_bytes=max_bytes,
        timeout_seconds=timeout_seconds,
        redownload_mismatched=redownload_mismatched,
    )
    downloads = pd.DataFrame(
        [
            {
                "resource_group": "tapseq_filelist",
                "source_id": "schraivogel_2020_tapseq_gse135497",
                "file_name": "filelist.txt",
                "expected_bytes": 0,
                **result,
            }
        ]
    )
    inventory = _parse_tapseq_filelist(destination) if destination.exists() else pd.DataFrame()
    return downloads, inventory


def _freeze_tapseq_status_files(
    inventory: pd.DataFrame,
    raw_dir: Path,
    *,
    max_bytes: int,
    timeout_seconds: int,
    redownload_mismatched: bool,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if inventory.empty:
        return pd.DataFrame(rows)
    status = inventory[inventory["is_screen_status_file"]].copy()
    for item in status.itertuples(index=False):
        destination = raw_dir / "tapseq_2020_gse135497" / "geo_status" / str(item.Name)
        result = _download_url(
            str(item.individual_geo_url),
            destination,
            max_bytes=max_bytes,
            timeout_seconds=timeout_seconds,
            redownload_mismatched=redownload_mismatched,
            expected_size=int(item.Size),
        )
        rows.append(
            {
                "resource_group": "tapseq_screen_perturbation_status",
                "source_id": "schraivogel_2020_tapseq_gse135497",
                "file_name": item.Name,
                "sample_accession": item.sample_accession,
                "expected_bytes": int(item.Size),
                "chromosome": "chr8" if "_chr8_" in str(item.Name) else "chr11",
                **result,
            }
        )
    return pd.DataFrame(rows)


def _freeze_tapseq_github_metadata(
    raw_dir: Path,
    *,
    max_bytes: int,
    timeout_seconds: int,
    redownload_mismatched: bool,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for relative in TAPSEQ_REQUIRED_GITHUB_FILES:
        destination = raw_dir / "tapseq_2020_gse135497" / "github" / relative
        url = f"{TAPSEQ_GITHUB_RAW_BASE}/{relative}"
        result = _download_url(
            url,
            destination,
            max_bytes=max_bytes,
            timeout_seconds=timeout_seconds,
            redownload_mismatched=redownload_mismatched,
        )
        rows.append(
            {
                "resource_group": "tapseq_github_metadata",
                "source_id": "schraivogel_2020_tapseq_gse135497",
                "file_name": relative,
                "expected_bytes": 0,
                **result,
            }
        )
    return pd.DataFrame(rows)


def _freeze_tapseq_supplement_zip(
    raw_dir: Path,
    *,
    max_bytes: int,
    timeout_seconds: int,
    redownload_mismatched: bool,
) -> pd.DataFrame:
    destination = (
        raw_dir
        / "tapseq_2020_gse135497"
        / "supplement"
        / "PMC7610614_supplementaryFiles.zip"
    )
    result = _download_url(
        EUROPEPMC_TAPSEQ_SUPPLEMENT_ZIP_URL,
        destination,
        max_bytes=max_bytes,
        timeout_seconds=timeout_seconds,
        redownload_mismatched=redownload_mismatched,
    )
    return pd.DataFrame(
        [
            {
                "resource_group": "tapseq_europepmc_supplement_zip",
                "source_id": "schraivogel_2020_tapseq_gse135497",
                "file_name": "PMC7610614_supplementaryFiles.zip",
                "expected_bytes": 0,
                **result,
            }
        ]
    )


def _json_table(frame: pd.DataFrame) -> list[list[Any]]:
    clean = frame.where(pd.notna(frame), None)
    return [list(map(str, clean.columns.tolist())), *clean.values.tolist()]


def _extract_tapseq_supplement(zip_path: Path, output_dir: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    extracted_dir = output_dir / "tapseq_extracted_supplement"
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(zip_path) as zf:
        entries = [
            {
                "entry_name": info.filename,
                "uncompressed_bytes": info.file_size,
                "compressed_bytes": info.compress_size,
            }
            for info in zf.infolist()
        ]
        required = {
            "EMS118361-supplement-Table_S2.xlsx": extracted_dir / "EMS118361_Table_S2.xlsx",
            "EMS118361-supplement-Table_S3.xlsx": extracted_dir / "EMS118361_Table_S3.xlsx",
        }
        for member, target in required.items():
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    table_s2 = extracted_dir / "EMS118361_Table_S2.xlsx"
    table_s3 = extracted_dir / "EMS118361_Table_S3.xlsx"
    chr8_library = pd.read_excel(table_s2, sheet_name="Chr 8 enhancer library")
    chr11_library = pd.read_excel(table_s2, sheet_name="Chr 11 enhancer library")
    significant = pd.read_excel(table_s3, sheet_name="tableS3")
    payload = {
        "source": "Schraivogel2020_TAPseq",
        "schema_version": SCHEMA_VERSION,
        "chr8_library": _json_table(chr8_library),
        "chr11_library": _json_table(chr11_library),
        "significant_pairs": _json_table(significant),
    }
    (output_dir / "tapseq_extracted_supplement.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    summary = pd.DataFrame(
        [
            *entries,
            {
                "entry_name": "PARSED:chr8_library",
                "uncompressed_bytes": int(chr8_library.shape[0]),
                "compressed_bytes": int(chr8_library.shape[1]),
            },
            {
                "entry_name": "PARSED:chr11_library",
                "uncompressed_bytes": int(chr11_library.shape[0]),
                "compressed_bytes": int(chr11_library.shape[1]),
            },
            {
                "entry_name": "PARSED:significant_pairs",
                "uncompressed_bytes": int(significant.shape[0]),
                "compressed_bytes": int(significant.shape[1]),
            },
        ]
    )
    return payload, summary


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_7_freeze_manifest.json"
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
        json.dumps({"schema_version": SCHEMA_VERSION, "files": files}, indent=2) + "\n",
        encoding="utf-8",
    )


def _decision(
    denominator_downloads: pd.DataFrame,
    schema: pd.DataFrame,
    status_downloads: pd.DataFrame,
    github_downloads: pd.DataFrame,
    supplement_summary: pd.DataFrame,
) -> dict[str, Any]:
    denominator_pass = bool(
        not denominator_downloads.empty
        and denominator_downloads["download_status"].isin(["DOWNLOADED", "ALREADY_PRESENT"]).all()
        and schema["inspection_status"].eq("PASS").all()
    )
    status_pass = bool(
        not status_downloads.empty
        and status_downloads["download_status"].isin(["DOWNLOADED", "ALREADY_PRESENT"]).all()
    )
    github_pass = bool(
        not github_downloads.empty
        and github_downloads["download_status"].isin(["DOWNLOADED", "ALREADY_PRESENT"]).all()
    )
    supplement_pass = bool(
        not supplement_summary.empty
        and {"PARSED:chr8_library", "PARSED:chr11_library", "PARSED:significant_pairs"}.issubset(
            set(supplement_summary["entry_name"].astype(str))
        )
    )
    tapseq_ready = status_pass and github_pass and supplement_pass
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": (
            "PARTIAL_GO_DENOMINATORS_FROZEN_TAPSEQ_READY_FOR_RECONSTRUCTION"
            if denominator_pass and tapseq_ready
            else "PARTIAL_GO_WITH_RESCUE_GAPS"
        ),
        "performance_claim_allowed": False,
        "gasperini_engreitz_freeze_status": "PASS" if denominator_pass else "FAIL",
        "tapseq_exact_file_rescue_status": "PASS" if tapseq_ready else "FAIL",
        "training_allowed_now": bool(denominator_pass),
        "clean_external_heldout_ready": False,
        "tapseq_reconstruction_allowed_next": bool(tapseq_ready),
        "frozen_denominator_file_count": int(len(denominator_downloads)),
        "schema_pass_file_count": int(schema["inspection_status"].eq("PASS").sum())
        if not schema.empty
        else 0,
        "tapseq_status_file_count": int(len(status_downloads)),
        "tapseq_status_downloaded_count": int(
            status_downloads["download_status"].isin(["DOWNLOADED", "ALREADY_PRESENT"]).sum()
        )
        if not status_downloads.empty
        else 0,
        "forbidden_interpretations": [
            "Gasperini/Engreitz as clean new held-out evidence",
            "TAP-seq as usable until denominator reconstruction QC is run",
            "MPRA/QTL/ABC support as gene-level truth labels",
            "performance claim from this freeze/schematic inspection step",
        ],
        "next_steps": [
            "run TAP-seq denominator reconstruction using tapseq_extracted_supplement.json",
            "build leakage-aware role registry for Gasperini and Engreitz tables",
            "audit direct-supported/multi-gene overlap before any residual training claim",
        ],
    }


def _write_report(output: Path, decision: dict[str, Any], schema: pd.DataFrame) -> None:
    row_counts = []
    for row in schema.itertuples(index=False):
        if getattr(row, "inspection_status", "") == "PASS":
            row_counts.append(f"- `{row.file_name}`: {row.row_count} rows, {row.column_count} columns")
    report = [
        "# 3D-RPFM V4.7 denominator freeze and TAP-seq exact-file rescue",
        "",
        "This sprint freezes known Gasperini/Engreitz denominator candidates and rescues",
        "the exact small TAP-seq files required for later assayed-denominator reconstruction.",
        "It does not train, tune, or make a performance claim.",
        "",
        "## Decision",
        "",
        f"`{decision['overall_decision']}`",
        "",
        f"- Gasperini/Engreitz freeze: `{decision['gasperini_engreitz_freeze_status']}`",
        f"- TAP-seq exact-file rescue: `{decision['tapseq_exact_file_rescue_status']}`",
        f"- TAP-seq reconstruction allowed next: `{decision['tapseq_reconstruction_allowed_next']}`",
        f"- Performance claim allowed: `{decision['performance_claim_allowed']}`",
        "",
        "## Schema inspection row counts",
        "",
        *row_counts,
        "",
        "## Boundary",
        "",
        "Gasperini and Engreitz are ready for schema-aware development/diagnostic use,",
        "but neither is a clean new held-out denominator for this project. TAP-seq exact",
        "files are now frozen, but the denominator must still be reconstructed and QCed",
        "before it is used.",
        "",
    ]
    (output / "v4_7_denominator_freeze_tapseq_rescue_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )


def run_v4_7_denominator_freeze_tapseq_rescue(
    config: V47DenominatorFreezeConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    paths = {
        "v46_recommendations": _path(config.v46_recommendations),
        "output_dir": _path(config.output_dir),
        "raw_dir": _path(config.raw_dir),
    }
    if paths["v46_recommendations"] is None or not paths["v46_recommendations"].exists():
        raise FileNotFoundError("missing V4.6 recommendation table")
    output = paths["output_dir"]
    raw_dir = paths["raw_dir"]
    assert output is not None and raw_dir is not None
    output.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    (output / "scripts").mkdir(exist_ok=True)

    recommendations = pd.read_csv(paths["v46_recommendations"], sep="\t")
    denominator_downloads = _freeze_gasperini_engreitz(
        recommendations,
        raw_dir,
        max_bytes=config.max_auto_download_bytes,
        timeout_seconds=config.timeout_seconds,
        redownload_mismatched=config.redownload_mismatched,
    )
    schema = _schema_inspection(denominator_downloads)

    filelist_downloads, tapseq_inventory = _freeze_tapseq_filelist(
        raw_dir,
        max_bytes=config.max_auto_download_bytes,
        timeout_seconds=config.timeout_seconds,
        redownload_mismatched=config.redownload_mismatched,
    )
    status_downloads = _freeze_tapseq_status_files(
        tapseq_inventory,
        raw_dir,
        max_bytes=config.max_auto_download_bytes,
        timeout_seconds=config.timeout_seconds,
        redownload_mismatched=config.redownload_mismatched,
    )
    github_downloads = _freeze_tapseq_github_metadata(
        raw_dir,
        max_bytes=config.max_auto_download_bytes,
        timeout_seconds=config.timeout_seconds,
        redownload_mismatched=config.redownload_mismatched,
    )
    supplement_downloads = _freeze_tapseq_supplement_zip(
        raw_dir,
        max_bytes=config.max_auto_download_bytes,
        timeout_seconds=config.timeout_seconds,
        redownload_mismatched=config.redownload_mismatched,
    )
    supplement_path = Path(str(supplement_downloads.loc[0, "local_path"]))
    if supplement_path.exists():
        _payload, supplement_summary = _extract_tapseq_supplement(supplement_path, output)
    else:
        supplement_summary = pd.DataFrame()

    all_downloads = pd.concat(
        [
            denominator_downloads,
            filelist_downloads,
            status_downloads,
            github_downloads,
            supplement_downloads,
        ],
        ignore_index=True,
        sort=False,
    )
    decision = _decision(
        denominator_downloads,
        schema,
        status_downloads,
        github_downloads,
        supplement_summary,
    )

    all_downloads.to_csv(output / "v4_7_denominator_freeze_manifest.tsv", sep="\t", index=False)
    denominator_downloads.to_csv(
        output / "v4_7_gasperini_engreitz_downloads.tsv",
        sep="\t",
        index=False,
    )
    schema.to_csv(output / "v4_7_schema_inspection.tsv", sep="\t", index=False)
    tapseq_inventory.to_csv(output / "v4_7_tapseq_filelist_inventory.tsv", sep="\t", index=False)
    status_downloads.to_csv(output / "v4_7_tapseq_status_file_manifest.tsv", sep="\t", index=False)
    github_downloads.to_csv(output / "v4_7_tapseq_github_metadata_manifest.tsv", sep="\t", index=False)
    supplement_summary.to_csv(output / "v4_7_tapseq_supplement_inventory.tsv", sep="\t", index=False)
    (output / "v4_7_denominator_freeze_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_report(output, decision, schema)
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "denominator_freeze_tapseq_exact_file_rescue",
                "output_dir": str(output),
                "raw_dir": str(raw_dir),
                "max_auto_download_bytes": config.max_auto_download_bytes,
                "timeout_seconds": config.timeout_seconds,
                "no_training": True,
                "no_tuning": True,
                "no_performance_claim": True,
            },
            input_paths=[paths["v46_recommendations"]],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    _freeze_manifest(output)
    return decision
