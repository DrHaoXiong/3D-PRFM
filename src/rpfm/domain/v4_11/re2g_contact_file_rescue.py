from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.11.0"
ENCODE_BASE = "https://www.encodeproject.org"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_11_re2g_contact_file_rescue_dryrun_20260630"
)
DEFAULT_V48_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_8_tapseq_denominator_reconstruction_20260630"
)
DEFAULT_V410_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_10_tapseq_specific_candidate_graph_20260630"
)
DEFAULT_LOCAL_RE2G_DIR = Path("/mnt/d/3D_RPFM/storage/raw/regulatory/encode_re2g_k562_v4_11")
DEFAULT_LOCAL_CONTACT_DIR = Path("/mnt/d/3D_RPFM/storage/raw/regulatory/encode_k562_contact_v3_2b")


def _path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    text = str(value)
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if os.name != "nt" and match:
        rest = match.group(2).replace("\\", "/")
        return Path(f"/mnt/{match.group(1).lower()}/{rest}")
    return Path(text)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        if not np.isfinite(value):
            return None
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            return str(value)
    return value


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _bytes_to_mb(value: int | float | None) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return math.nan
    return float(value) / (1024**2)


def _bytes_to_gb(value: int | float | None) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return math.nan
    return float(value) / (1024**3)


@dataclass(frozen=True)
class V411Re2GContactRescueConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v48_output_dir: Path = DEFAULT_V48_DIR
    v410_output_dir: Path = DEFAULT_V410_DIR
    local_re2g_dir: Path = DEFAULT_LOCAL_RE2G_DIR
    local_contact_dir: Path = DEFAULT_LOCAL_CONTACT_DIR
    encode_re2g_annotation: str = "ENCSR171UQE"
    encode_contact_experiment: str = "ENCSR479XDG"
    timeout_seconds: int = 35
    user_agent: str = "3D-RPFM-V4.11-re2g-contact-file-rescue/1.0"
    random_seed: int = 20260630
    max_primary_download_bytes: int = 100_000_000
    max_optional_download_bytes: int = 1_000_000_000


def _fetch_json(url: str, config: V411Re2GContactRescueConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": config.user_agent,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=config.timeout_seconds) as response:
            payload = json.load(response)
            return payload, {
                "url": url,
                "probe_status": "OK",
                "http_status": int(response.status),
                "content_type": response.headers.get("content-type", ""),
                "fetched_at_utc": _now(),
                "error": "",
            }
    except urllib.error.HTTPError as exc:
        return {}, {
            "url": url,
            "probe_status": "HTTP_ERROR",
            "http_status": int(exc.code),
            "content_type": "",
            "fetched_at_utc": _now(),
            "error": str(exc),
        }
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {}, {
            "url": url,
            "probe_status": "ERROR",
            "http_status": 0,
            "content_type": "",
            "fetched_at_utc": _now(),
            "error": str(exc),
        }


def _encode_file_search_url(dataset_path: str) -> str:
    return f"{ENCODE_BASE}/search/?type=File&dataset={dataset_path}&format=json&limit=all"


def _download_url(file_obj: dict[str, Any]) -> str:
    href = str(file_obj.get("href") or "")
    if not href:
        return ""
    return href if href.startswith("http") else ENCODE_BASE + href


def _dataset_accession_from_path(path: str) -> str:
    parts = [part for part in path.split("/") if part]
    return parts[-1] if parts else ""


def _flatten_encode_file(
    file_obj: dict[str, Any],
    *,
    resource_family: str,
    dataset_accession: str,
) -> dict[str, Any]:
    accession = str(file_obj.get("accession", ""))
    dataset = file_obj.get("dataset")
    dataset_path = dataset if isinstance(dataset, str) else f"/{resource_family}/{dataset_accession}/"
    output_type = str(file_obj.get("output_type", ""))
    file_format = str(file_obj.get("file_format", ""))
    size = file_obj.get("file_size")
    assembly = file_obj.get("assembly")
    if isinstance(assembly, list):
        assembly_text = ";".join(map(str, assembly))
    else:
        assembly_text = str(assembly or "")
    return {
        "source": "ENCODE",
        "resource_family": resource_family,
        "dataset_accession": dataset_accession or _dataset_accession_from_path(str(dataset_path)),
        "file_accession": accession,
        "file_format": file_format,
        "output_type": output_type,
        "assembly": assembly_text,
        "status": str(file_obj.get("status", "")),
        "file_size_bytes": int(size) if size is not None else None,
        "file_size_mb": _bytes_to_mb(size if size is not None else None),
        "download_url": _download_url(file_obj),
        "href": str(file_obj.get("href", "")),
        "md5sum": str(file_obj.get("md5sum", "")),
        "biological_replicates": ";".join(map(str, file_obj.get("biological_replicates", []) or [])),
        "technical_replicates": ";".join(map(str, file_obj.get("technical_replicates", []) or [])),
        "derived_from": ";".join(map(str, file_obj.get("derived_from", []) or [])),
        "assay_title": str(file_obj.get("assay_title", "")),
    }


def fetch_encode_files(
    dataset_path: str,
    *,
    resource_family: str,
    dataset_accession: str,
    config: V411Re2GContactRescueConfig,
    metadata_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    url = _encode_file_search_url(dataset_path)
    payload, probe = _fetch_json(url, config)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = metadata_dir / f"{dataset_accession}_{resource_family}_files.json"
    _write_json(metadata_path, payload)
    graph = payload.get("@graph", []) if isinstance(payload, dict) else []
    rows = [
        _flatten_encode_file(
            file_obj,
            resource_family=resource_family,
            dataset_accession=dataset_accession,
        )
        for file_obj in graph
        if isinstance(file_obj, dict)
    ]
    frame = pd.DataFrame(rows)
    probe = {
        **probe,
        "dataset_path": dataset_path,
        "dataset_accession": dataset_accession,
        "resource_family": resource_family,
        "metadata_path": str(metadata_path),
        "file_count": int(len(frame)),
    }
    return frame, probe


def _local_accession_index(paths: tuple[Path, ...]) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for root in paths:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            for accession in re.findall(r"ENCFF[A-Z0-9]+", path.name):
                index.setdefault(accession, []).append(path)
    return index


def classify_file_row(
    row: pd.Series,
    *,
    local_index: dict[str, list[Path]],
    config: V411Re2GContactRescueConfig,
) -> dict[str, Any]:
    accession = str(row.get("file_accession", ""))
    resource_family = str(row.get("resource_family", ""))
    output_type = str(row.get("output_type", "")).lower()
    file_format = str(row.get("file_format", "")).lower()
    assembly = str(row.get("assembly", ""))
    status = str(row.get("status", "")).lower()
    size = row.get("file_size_bytes")
    size_int = int(size) if pd.notna(size) else 0
    local_paths = local_index.get(accession, [])
    locally_available = bool(local_paths)

    selection_role = "not_selected"
    selection_tier = "exclude"
    download_action = "do_not_download"
    exclusion_reason = ""
    local_target = ""

    if status != "released":
        exclusion_reason = "not_released"
    elif "GRCh38" not in assembly:
        exclusion_reason = "not_grch38"
    elif file_format in {"fastq", "bam", "hic", "cool", "mcool", "bigwig"}:
        selection_role = "raw_or_large_matrix_not_needed_for_v4_11"
        exclusion_reason = "raw_alignment_or_matrix_excluded_by_policy"
    elif resource_family == "annotations" and "element gene links" in output_type:
        selection_role = "rE2G_element_gene_prediction"
        local_target = str(config.local_re2g_dir)
        if "thresholded" in output_type and size_int <= config.max_primary_download_bytes:
            selection_tier = "primary"
            download_action = "already_local" if locally_available else "download_if_user_approves"
        elif size_int <= config.max_optional_download_bytes:
            selection_tier = "optional_full_score"
            download_action = "already_local" if locally_available else "optional_download_after_primary_overlap"
        else:
            selection_tier = "exclude"
            exclusion_reason = "full_score_file_too_large_for_primary_dryrun"
    elif resource_family == "annotations" and "thresholded links" in output_type:
        selection_role = "rE2G_thresholded_link_geometry"
        local_target = str(config.local_re2g_dir)
        selection_tier = "secondary"
        download_action = "already_local" if locally_available else "download_if_user_approves"
    elif resource_family == "experiments" and file_format == "bedpe" and any(
        key in output_type for key in ["loops", "contact", "stripe", "domain", "interaction"]
    ):
        selection_role = "k562_processed_contact"
        local_target = str(config.local_contact_dir)
        selection_tier = "secondary_already_supported" if locally_available else "secondary_contact_gap"
        download_action = "already_local" if locally_available else "download_if_user_approves"
    else:
        exclusion_reason = "not_a_task_matched_re2g_or_processed_contact_file"

    if locally_available and download_action != "already_local":
        download_action = "already_local"
    return {
        "locally_available": locally_available,
        "local_paths": ";".join(str(path) for path in local_paths),
        "selection_role": selection_role,
        "selection_tier": selection_tier,
        "download_action": download_action,
        "exclusion_reason": exclusion_reason,
        "local_target": local_target,
        "estimated_postprocess_bytes_min": int(size_int * 2) if download_action != "already_local" else 0,
        "estimated_postprocess_bytes_max": int(size_int * 3) if download_action != "already_local" else 0,
    }


def classify_file_manifest(
    files: pd.DataFrame,
    *,
    config: V411Re2GContactRescueConfig,
) -> pd.DataFrame:
    if files.empty:
        return files.copy()
    local_index = _local_accession_index((config.local_re2g_dir, config.local_contact_dir))
    classified = [
        {
            **row.to_dict(),
            **classify_file_row(row, local_index=local_index, config=config),
        }
        for _, row in files.iterrows()
    ]
    out = pd.DataFrame(classified)
    order = {
        "primary": 0,
        "secondary_contact_gap": 1,
        "secondary": 2,
        "secondary_already_supported": 3,
        "optional_full_score": 4,
        "exclude": 9,
    }
    out["selection_order"] = out["selection_tier"].map(order).fillna(9).astype(int)
    out = out.sort_values(
        ["selection_order", "file_size_bytes", "resource_family", "file_accession"],
        kind="stable",
    ).reset_index(drop=True)
    return out


def _read_current_gate(v410_output_dir: Path) -> dict[str, Any]:
    path = v410_output_dir / "v4_10_tapseq_identifiability_gate.json"
    if not path.exists():
        return {
            "status": "missing_v4_10_gate",
            "counts": {},
            "overall_decision": "unknown",
            "failure_reasons": ["v4_10_gate_missing"],
        }
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["status"] = "loaded"
    return payload


def _read_tapseq_denominator(v48_output_dir: Path) -> dict[str, Any]:
    path = v48_output_dir / "v4_8_tapseq_label_registry.parquet"
    if not path.exists():
        return {"status": "missing_v4_8_label_registry"}
    frame = pd.read_parquet(path, columns=["query_id", "label_status", "gene_id"])
    return {
        "status": "loaded",
        "pair_count": int(len(frame)),
        "query_count": int(frame.query_id.nunique()),
        "positive_pair_count": int(frame.label_status.eq("positive").sum()),
        "assayed_nonhit_pair_count": int(frame.label_status.eq("assayed_nonhit").sum()),
        "candidate_gene_count": int(frame.gene_id.nunique()),
    }


def build_download_budget(selection: pd.DataFrame) -> pd.DataFrame:
    if selection.empty:
        return pd.DataFrame()
    selected = selection.loc[
        selection.download_action.isin(["download_if_user_approves", "optional_download_after_primary_overlap"])
    ].copy()
    groups = [
        ("primary_recommended", selected.selection_tier.eq("primary")),
        ("primary_plus_secondary", selected.selection_tier.isin(["primary", "secondary", "secondary_contact_gap"])),
        (
            "all_nonraw_selected",
            selected.selection_tier.isin(
                ["primary", "secondary", "secondary_contact_gap", "optional_full_score"]
            ),
        ),
    ]
    rows: list[dict[str, Any]] = []
    for budget_name, mask in groups:
        group = selected.loc[mask]
        total = pd.to_numeric(group.file_size_bytes, errors="coerce").fillna(0).astype(int).sum()
        post_min = pd.to_numeric(group.estimated_postprocess_bytes_min, errors="coerce").fillna(0).astype(int).sum()
        post_max = pd.to_numeric(group.estimated_postprocess_bytes_max, errors="coerce").fillna(0).astype(int).sum()
        rows.append(
            {
                "budget_name": budget_name,
                "file_count": int(len(group)),
                "download_bytes": int(total),
                "download_mb": _bytes_to_mb(total),
                "download_gb": _bytes_to_gb(total),
                "postprocess_bytes_min": int(post_min),
                "postprocess_bytes_max": int(post_max),
                "postprocess_gb_min": _bytes_to_gb(post_min),
                "postprocess_gb_max": _bytes_to_gb(post_max),
            }
        )
    return pd.DataFrame(rows)


def build_readiness_decision(
    selection: pd.DataFrame,
    budget: pd.DataFrame,
    current_gate: dict[str, Any],
    denominator: dict[str, Any],
) -> dict[str, Any]:
    primary = selection.loc[
        selection.selection_tier.eq("primary")
        & selection.download_action.isin(["download_if_user_approves", "already_local"])
    ]
    new_primary = primary.loc[primary.download_action.eq("download_if_user_approves")]
    contact_gap = selection.loc[
        selection.selection_tier.eq("secondary_contact_gap")
        & selection.download_action.eq("download_if_user_approves")
    ]
    current_counts = current_gate.get("counts", {}) if isinstance(current_gate.get("counts"), dict) else {}
    direct_pos = int(current_counts.get("direct_supported_positive_pair_count", 0) or 0)
    direct_distal = int(current_counts.get("distal_direct_supported_positive_count", 0) or 0)
    missing_pos_to_gate = max(0, 50 - direct_pos)
    missing_distal_to_gate = max(0, 20 - direct_distal)
    budget_map = {
        str(row["budget_name"]): row
        for row in budget.to_dict(orient="records")
    }
    failures: list[str] = []
    if primary.empty:
        failures.append("no_primary_thresholded_re2g_element_gene_link_file_identified")
    if not current_counts:
        failures.append("current_v4_10_gate_missing")
    if denominator.get("status") != "loaded":
        failures.append("v4_8_denominator_missing")
    if failures:
        decision = "NO_GO_NO_EXACT_RESCUE_FILE"
    elif len(new_primary):
        decision = "GO_DOWNLOAD_PRIMARY_THRESHOLDED_RE2G_NEXT"
    else:
        decision = "PARTIAL_GO_PRIMARY_ALREADY_LOCAL_OR_ONLY_CONTACT_GAPS"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": decision,
        "performance_claim_allowed": False,
        "training_allowed": False,
        "download_started": False,
        "primary_re2g_file_count": int(len(primary)),
        "new_primary_re2g_file_count": int(len(new_primary)),
        "secondary_contact_gap_file_count": int(len(contact_gap)),
        "missing_direct_positive_pairs_to_v4_10_gate": missing_pos_to_gate,
        "missing_distal_direct_positive_pairs_to_v4_10_gate": missing_distal_to_gate,
        "current_v4_10_decision": current_gate.get("overall_decision", "unknown"),
        "current_v4_10_counts": current_counts,
        "tapseq_denominator": denominator,
        "download_budget": budget_map,
        "failure_reasons": failures,
        "recommended_next_step": (
            "download_and_parse_primary_thresholded_re2g_files_then_rerun_v4_10_attachment"
            if decision == "GO_DOWNLOAD_PRIMARY_THRESHOLDED_RE2G_NEXT"
            else "inspect_manifest_or_add_more_exact_resources"
        ),
        "forbidden_actions": [
            "do not download raw FASTQ/BAM/Hi-C matrices for this rescue step",
            "do not use Engreitz/Gasperini benchmark labels as rE2G prediction evidence",
            "do not train or tune on TAP-seq during exact-file rescue",
        ],
    }


def _write_report(
    output_dir: Path,
    selection: pd.DataFrame,
    budget: pd.DataFrame,
    decision: dict[str, Any],
) -> None:
    primary = selection.loc[selection.selection_tier.eq("primary")].copy()
    secondary = selection.loc[selection.selection_tier.isin(["secondary", "secondary_contact_gap"])].copy()
    optional = selection.loc[selection.selection_tier.eq("optional_full_score")].copy()
    excluded_raw = selection.loc[
        selection.exclusion_reason.eq("raw_alignment_or_matrix_excluded_by_policy")
    ].copy()
    columns = [
        "file_accession",
        "resource_family",
        "output_type",
        "file_format",
        "file_size_mb",
        "download_action",
        "download_url",
    ]
    def table(frame: pd.DataFrame) -> str:
        if frame.empty:
            return "none"
        return frame.loc[:, [column for column in columns if column in frame.columns]].to_string(index=False)

    report = f"""# V4.11 rE2G/contact exact-file rescue dry-run

Schema version: `{SCHEMA_VERSION}`

## Decision

`{decision["overall_decision"]}`

This is a dry-run. No candidate data file was downloaded.

## Why this exists

V4.10 rebuilt a TAP-seq-specific graph and attached real K562/hematopoietic ABC/contact evidence, but the direct-supported positive count remained below the pre-registered gate. V4.11 identifies exact processed files that can plausibly rescue the missing rE2G/contact coverage without downloading raw data.

## Primary rE2G files

```text
{table(primary)}
```

## Secondary link/contact files

```text
{table(secondary)}
```

## Optional full-score files

```text
{table(optional)}
```

## Excluded raw or large matrix files

Excluded count: {len(excluded_raw)}

## Download budget

```text
{budget.to_string(index=False) if len(budget) else "none"}
```

## Current gate gap

```json
{json.dumps(_json_safe({k: decision[k] for k in ["missing_direct_positive_pairs_to_v4_10_gate", "missing_distal_direct_positive_pairs_to_v4_10_gate", "current_v4_10_decision"]}), indent=2)}
```

## Boundary

- Primary recommended downloads are processed GRCh38/K562 thresholded ENCODE-rE2G element-gene links.
- Non-thresholded full rE2G score files are optional because they are hundreds of MB compressed.
- Raw FASTQ/BAM/Hi-C matrix files are explicitly excluded.
- The next step, if approved, is a small controlled download + parse + overlap audit, not training.
"""
    (output_dir / "v4_11_file_selection_report.md").write_text(report, encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_11_freeze_manifest.json"
    files = [
        {
            "relative_path": path.relative_to(output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != freeze_path
    ]
    _write_json(freeze_path, {"schema_version": SCHEMA_VERSION, "files": files})


def run_v4_11_re2g_contact_file_rescue(
    config: V411Re2GContactRescueConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    metadata_dir = output / "metadata"
    re2g_files, re2g_probe = fetch_encode_files(
        f"/annotations/{config.encode_re2g_annotation}/",
        resource_family="annotations",
        dataset_accession=config.encode_re2g_annotation,
        config=config,
        metadata_dir=metadata_dir,
    )
    contact_files, contact_probe = fetch_encode_files(
        f"/experiments/{config.encode_contact_experiment}/",
        resource_family="experiments",
        dataset_accession=config.encode_contact_experiment,
        config=config,
        metadata_dir=metadata_dir,
    )
    files = pd.concat([re2g_files, contact_files], ignore_index=True)
    selection = classify_file_manifest(files, config=config)
    budget = build_download_budget(selection)
    current_gate = _read_current_gate(config.v410_output_dir)
    denominator = _read_tapseq_denominator(config.v48_output_dir)
    decision = build_readiness_decision(selection, budget, current_gate, denominator)

    probes = pd.DataFrame([re2g_probe, contact_probe])
    probes.to_csv(output / "v4_11_metadata_probe_audit.tsv", sep="\t", index=False)
    files.to_csv(output / "v4_11_encode_file_manifest.tsv", sep="\t", index=False)
    selection.to_csv(output / "v4_11_exact_file_selection.tsv", sep="\t", index=False)
    budget.to_csv(output / "v4_11_download_budget.tsv", sep="\t", index=False)
    _write_json(output / "v4_11_tapseq_rescue_readiness.json", decision)
    _write_report(output, selection, budget, decision)
    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_11_re2g_contact_exact_file_rescue_dryrun",
                "encode_re2g_annotation": config.encode_re2g_annotation,
                "encode_contact_experiment": config.encode_contact_experiment,
                "download_started": False,
            },
            input_paths=[
                config.v48_output_dir / "v4_8_tapseq_label_registry.parquet",
                config.v410_output_dir / "v4_10_tapseq_identifiability_gate.json",
            ],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script.exists():
        for script in sorted(source_script.glob("run_v4_11_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return decision
