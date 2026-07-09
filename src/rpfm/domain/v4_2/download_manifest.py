from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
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
class V42DryRunConfig:
    output_dir: Path = Path("/mnt/d/3D_RPFM/storage/processed/v4_2_download_manifest_dryrun_20260629")
    local_abc_root: Path = Path("/mnt/d/3D_RPFM/storage/raw/regulatory/nasser_2021/ABC-Output")
    local_sting_root: Path = Path("/mnt/d/3D_RPFM/storage/processed/v2_sting_benchmark_20260625")
    local_v4_1_root: Path = Path("/mnt/d/3D_RPFM/storage/processed/v4_1_identifiability_data_rescue_20260629")
    random_seed: int = 20260629
    user_agent: str = "3D-RPFM-V4.2-download-manifest-dryrun/1.0"
    timeout_seconds: int = 30
    encode_accessions: tuple[str, ...] = ("ENCSR030MBR", "ENCSR998YDI", "ENCSR642LEN")
    include_optional_directory_probes: bool = True
    postprocess_multiplier_min: float = 2.0
    postprocess_multiplier_max: float = 3.0


def _dir_size(path: Path) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    if path.is_file():
        return path.stat().st_size, 1
    size = 0
    count = 0
    for file in path.rglob("*"):
        if file.is_file():
            size += file.stat().st_size
            count += 1
    return size, count


def _head(url: str, config: V42DryRunConfig) -> dict[str, Any]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": config.user_agent})
    try:
        with urllib.request.urlopen(req, timeout=config.timeout_seconds) as response:
            length = response.headers.get("content-length")
            return {
                "http_status": int(response.status),
                "content_length_bytes": int(length) if length and length.isdigit() else None,
                "content_type": response.headers.get("content-type", ""),
                "probe_status": "HEAD_OK",
                "probe_error": "",
            }
    except urllib.error.HTTPError as exc:
        return {
            "http_status": int(exc.code),
            "content_length_bytes": None,
            "content_type": "",
            "probe_status": "HEAD_HTTP_ERROR",
            "probe_error": str(exc),
        }
    except Exception as exc:  # noqa: BLE001 - dry-run must record any probe failure.
        return {
            "http_status": None,
            "content_length_bytes": None,
            "content_type": "",
            "probe_status": "HEAD_FAILED",
            "probe_error": repr(exc),
        }


def _encode_files(accession: str, config: V42DryRunConfig) -> list[dict[str, Any]]:
    search = (
        "https://www.encodeproject.org/search/"
        f"?type=File&dataset=/annotations/{accession}/&format=json&limit=all"
    )
    req = urllib.request.Request(search, headers={"Accept": "application/json", "User-Agent": config.user_agent})
    try:
        with urllib.request.urlopen(req, timeout=config.timeout_seconds) as response:
            payload = json.load(response)
    except Exception as exc:  # noqa: BLE001
        return [
            {
                "resource_id": f"encode_{accession}",
                "resource_name": f"ENCODE annotation {accession}",
                "resource_class": "rE2G_or_element_gene",
                "expected_role": "rE2G_overlap_rescue",
                "priority": "must_probe",
                "source": "ENCODE",
                "url": search,
                "local_target": "",
                "download_action": "not_downloaded_probe_failed",
                "probe_status": "ENCODE_API_FAILED",
                "probe_error": repr(exc),
                "http_status": None,
                "content_length_bytes": None,
                "content_type": "application/json",
                "notes": "ENCODE API query failed; no file URLs expanded.",
            }
        ]
    rows = []
    for file_obj in payload.get("@graph", []):
        href = file_obj.get("href")
        url = f"https://www.encodeproject.org{href}" if href else ""
        size = file_obj.get("file_size")
        rows.append(
            {
                "resource_id": f"encode_{accession}_{file_obj.get('accession', 'unknown')}",
                "resource_name": f"ENCODE {accession} {file_obj.get('output_type', '')}".strip(),
                "resource_class": "rE2G_or_element_gene",
                "expected_role": "rE2G_overlap_rescue",
                "priority": "must_download_if_selected",
                "source": "ENCODE",
                "url": url,
                "local_target": f"D:/3D_RPFM/storage/raw/re2g/encode/{accession}/",
                "download_action": "dry_run_only",
                "probe_status": "ENCODE_API_OK",
                "probe_error": "",
                "http_status": 200,
                "content_length_bytes": int(size) if size is not None else None,
                "content_type": str(file_obj.get("file_format", "")),
                "notes": (
                    f"file_accession={file_obj.get('accession')};"
                    f"output_type={file_obj.get('output_type')};"
                    f"assembly={file_obj.get('assembly', '')}"
                ),
            }
        )
    return rows


def _static_remote_rows(config: V42DryRunConfig) -> list[dict[str, Any]]:
    urls = [
        (
            "gencode_v48_gtf",
            "GENCODE v48 GRCh38 annotation GTF",
            "gene_annotation",
            "gene_id_tss_harmonization",
            "must_download",
            "GENCODE",
            "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_48/gencode.v48.annotation.gtf.gz",
            "D:/3D_RPFM/storage/reference/grch38/gencode/",
            "Stable GRCh38 GTF. Used for Ensembl/HGNC/TSS normalization.",
        ),
        (
            "hgnc_complete_set",
            "HGNC complete gene symbol mapping",
            "gene_annotation",
            "gene_symbol_to_ensembl_mapping",
            "must_download",
            "HGNC",
            "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt",
            "D:/3D_RPFM/storage/reference/grch38/hgnc/",
            "Stable HGNC mapping table.",
        ),
        (
            "eqtl_catalogue_data_access",
            "eQTL Catalogue data access page",
            "qtl_manifest",
            "manual_selection_of_finemapped_or_significant_qtl",
            "manual_select_only",
            "EMBL-EBI",
            "https://www.ebi.ac.uk/eqtl/Data_access/",
            "D:/3D_RPFM/storage/raw/qtl/eqtl_catalogue/",
            "Do not download full all-association archives blindly.",
        ),
        (
            "gtex_datasets_page",
            "GTEx datasets page",
            "qtl_manifest",
            "manual_selection_of_open_qtl_processed_files",
            "manual_select_only",
            "GTEx",
            "https://gtexportal.org/home/datasets",
            "D:/3D_RPFM/storage/raw/qtl/gtex/",
            "Use processed/fine-mapped/significant files only; avoid full nominal all-associations.",
        ),
        (
            "kircher_satmutmpra_portal",
            "Kircher saturation mutagenesis MPRA portal",
            "mpra_variant_effect_manifest",
            "variant_effect_evidence_discovery",
            "manual_select_only",
            "KircherLab",
            "https://kircherlab.bihealth.org/satMutMPRA/",
            "D:/3D_RPFM/storage/raw/variant_effect/mpra/kircher_satmutmpra/",
            "Portal probe only. Download exact processed tables after manual URL confirmation.",
        ),
        (
            "mpravardb_portal",
            "MPRAVarDB portal",
            "mpra_variant_effect_manifest",
            "variant_effect_evidence_discovery",
            "manual_select_only",
            "MPRAVarDB",
            "https://mpravardb.rc.ufl.edu/",
            "D:/3D_RPFM/storage/raw/variant_effect/mpra/mpravardb/",
            "Portal probe only. Download exact bulk export after manual URL confirmation.",
        ),
        (
            "alphagenome_github",
            "AlphaGenome SDK / documentation",
            "sequence_model_delta",
            "score_current_variants_only",
            "no_bulk_download",
            "Google DeepMind",
            "https://github.com/google-deepmind/alphagenome",
            "D:/3D_RPFM/storage/processed/variant_effect/sequence_delta/",
            "Use API/SDK to score current variants only; do not download genome-wide tracks.",
        ),
    ]
    rows = []
    for resource_id, name, klass, role, priority, source, url, target, notes in urls:
        probe = _head(url, config)
        rows.append(
            {
                "resource_id": resource_id,
                "resource_name": name,
                "resource_class": klass,
                "expected_role": role,
                "priority": priority,
                "source": source,
                "url": url,
                "local_target": target,
                "download_action": "dry_run_only",
                "notes": notes,
                **probe,
            }
        )
    return rows


def _local_rows(config: V42DryRunConfig) -> list[dict[str, Any]]:
    specs = [
        (
            "local_nasser_abc",
            "Local Nasser 131-cell ABC resource",
            "ABC",
            "abc_overlap_rescue",
            "already_present",
            config.local_abc_root,
        ),
        (
            "local_sting_beesting_scaffold",
            "Local STING/beeSTING scaffold",
            "perturbation_denominator",
            "heldout_or_diagnostic_denominator",
            "already_present",
            config.local_sting_root,
        ),
        (
            "local_v4_1_outputs",
            "Local V4.1 identifiability outputs",
            "processed_audit",
            "provenance_and_gate_inputs",
            "already_present",
            config.local_v4_1_root,
        ),
    ]
    rows = []
    for resource_id, name, klass, role, priority, path in specs:
        size, count = _dir_size(path)
        rows.append(
            {
                "resource_id": resource_id,
                "resource_name": name,
                "resource_class": klass,
                "expected_role": role,
                "priority": priority,
                "source": "local",
                "url": "",
                "local_target": str(path),
                "download_action": "no_download_local_exists" if path.exists() else "local_missing",
                "probe_status": "LOCAL_OK" if path.exists() else "LOCAL_MISSING",
                "probe_error": "",
                "http_status": None,
                "content_length_bytes": size,
                "content_type": "local_directory" if path.is_dir() else "local_file",
                "local_file_count": count,
                "notes": "Existing local resource; contributes no new network traffic.",
            }
        )
    return rows


def _bytes_to_gb(value: float | int | None) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return math.nan
    return float(value) / (1024**3)


def run_v4_2_download_manifest_dry_run(
    config: V42DryRunConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    rows.extend(_local_rows(config))
    rows.extend(_static_remote_rows(config))
    for accession in config.encode_accessions:
        rows.extend(_encode_files(accession, config))
    manifest = pd.DataFrame(rows)
    if "local_file_count" not in manifest.columns:
        manifest["local_file_count"] = 0
    manifest["estimated_download_bytes"] = manifest.apply(
        lambda row: 0
        if str(row.get("download_action", "")).startswith("no_download")
        or str(row.get("priority", "")) in {"already_present", "manual_select_only", "no_bulk_download"}
        else row.get("content_length_bytes"),
        axis=1,
    )
    manifest["estimated_download_gb"] = manifest.estimated_download_bytes.map(_bytes_to_gb)
    manifest["content_length_gb"] = manifest.content_length_bytes.map(_bytes_to_gb)
    manifest["postprocess_storage_min_gb"] = manifest.estimated_download_gb.fillna(0.0) * config.postprocess_multiplier_min
    manifest["postprocess_storage_max_gb"] = manifest.estimated_download_gb.fillna(0.0) * config.postprocess_multiplier_max
    manifest.to_csv(output / "v4_2_download_manifest_dryrun.tsv", sep="\t", index=False)

    by_class = (
        manifest.groupby("resource_class", dropna=False)
        .agg(
            resource_count=("resource_id", "size"),
            known_download_gb=("estimated_download_gb", "sum"),
            known_content_gb=("content_length_gb", "sum"),
            probe_ok_count=("probe_status", lambda x: int(x.astype(str).str.contains("OK").sum())),
            probe_failed_count=("probe_status", lambda x: int(x.astype(str).str.contains("FAILED|ERROR|MISSING").sum())),
        )
        .reset_index()
    )
    by_class.to_csv(output / "v4_2_download_budget_by_class.tsv", sep="\t", index=False)

    known_download_gb = float(manifest.estimated_download_gb.fillna(0.0).sum())
    known_selected_gb = float(
        manifest.loc[
            manifest.priority.isin(["must_download", "must_download_if_selected"]), "content_length_gb"
        ].fillna(0.0).sum()
    )
    unknown_manual = manifest.loc[
        manifest.priority.isin(["manual_select_only", "no_bulk_download"])
        | manifest.content_length_bytes.isna()
    ].copy()
    summary = {
        "schema_version": "4.2.0",
        "dry_run_only": True,
        "downloaded_large_files": False,
        "resource_rows": int(len(manifest)),
        "known_selected_content_gb": known_selected_gb,
        "estimated_new_download_gb_if_selected_known_only": known_download_gb,
        "estimated_postprocess_storage_min_gb_known_only": known_download_gb
        * config.postprocess_multiplier_min,
        "estimated_postprocess_storage_max_gb_known_only": known_download_gb
        * config.postprocess_multiplier_max,
        "unknown_or_manual_selection_rows": int(len(unknown_manual)),
        "recommended_guardrail": {
            "do_not_download_raw_fastq_bam_cram": True,
            "do_not_download_full_nominal_qtl": True,
            "require_explicit_user_approval_for_any_single_file_gt_5gb": True,
        },
    }
    (output / "v4_2_download_manifest_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report = f"""# 3D-RPFM V4.2 Download Manifest Dry-Run

This run probed candidate resources without downloading large files.

Known selected content size: {known_selected_gb:.3f} GB.

Estimated new download size for known selected files: {known_download_gb:.3f} GB.

Estimated post-processing storage for known selected files: {summary["estimated_postprocess_storage_min_gb_known_only"]:.3f}-{summary["estimated_postprocess_storage_max_gb_known_only"]:.3f} GB.

Manual-selection resources still need exact file URLs before download:

{unknown_manual.loc[:, ["resource_id", "resource_name", "priority", "probe_status", "url"]].to_string(index=False)}

Guardrail: do not download raw sequencing, full nominal QTL archives, or genome-wide
prediction tracks in this phase.
"""
    (output / "v4_2_download_manifest_dryrun_report.md").write_text(report, encoding="utf-8")
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={"schema_version": "4.2.0", "analysis": "download_manifest_dry_run"},
            input_paths=[],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    freeze_path = output / "v4_2_freeze_manifest.json"
    files = [
        {
            "relative_path": path.relative_to(output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != freeze_path
    ]
    freeze_path.write_text(json.dumps({"schema_version": "4.2.0", "files": files}, indent=2) + "\n", encoding="utf-8")
    return summary
