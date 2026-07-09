from __future__ import annotations

import json
import math
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pandas as pd

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


EQTL_TABIX_MANIFEST_URL = (
    "https://raw.githubusercontent.com/eQTL-Catalogue/"
    "eQTL-Catalogue-resources/master/tabix/tabix_ftp_paths.tsv"
)
EQTL_IMPORTED_MANIFEST_URL = (
    "https://raw.githubusercontent.com/eQTL-Catalogue/"
    "eQTL-Catalogue-resources/master/tabix/tabix_ftp_paths_imported.tsv"
)
KIRCHER_SAT_MUT_MPRA_URL = "https://kircherlab.bihealth.org/satMutMPRA/"
MPRAVARDB_URL = "https://mpravardb.rc.ufl.edu/"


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
class V42BQtlMpraDryRunConfig:
    output_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/"
        "v4_2b_qtl_mpra_file_selection_dryrun_20260629"
    )
    random_seed: int = 20260629
    timeout_seconds: int = 30
    user_agent: str = "3D-RPFM-V4.2b-qtl-mpra-exact-file-selection/1.0"
    eqtl_manifest_url: str = EQTL_TABIX_MANIFEST_URL
    eqtl_imported_manifest_url: str = EQTL_IMPORTED_MANIFEST_URL
    kircher_url: str = KIRCHER_SAT_MUT_MPRA_URL
    mpravardb_url: str = MPRAVARDB_URL
    max_auto_download_bytes: int = 5_000_000_000
    probe_primary_qtl_sizes: bool = True
    probe_secondary_qtl_sizes: bool = False
    probe_optional_lbf_sizes: bool = False
    size_probe_workers: int = 8
    size_probe_retries: int = 2
    postprocess_multiplier_min: float = 2.0
    postprocess_multiplier_max: float = 3.0


class _LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        href = attributes.get("href") or attributes.get("src")
        if href:
            self.links.append(href)

    def handle_data(self, data: str) -> None:
        value = data.strip()
        if value:
            self.text_parts.append(value)


def _to_fetchable_url(url: str) -> str:
    if url.startswith("ftp://ftp.ebi.ac.uk/"):
        return "http://ftp.ebi.ac.uk/" + url.removeprefix("ftp://ftp.ebi.ac.uk/")
    return url


def _bytes_to_gb(value: float | int | None) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return math.nan
    return float(value) / (1024**3)


def _read_remote_table(url: str, timeout_seconds: int, user_agent: str) -> pd.DataFrame:
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        return pd.read_csv(response, sep="\t")


def _probe_url(
    url: str,
    *,
    config: V42BQtlMpraDryRunConfig,
    verify_tls: bool = True,
) -> dict[str, Any]:
    fetch_url = _to_fetchable_url(url)
    context = None if verify_tls else ssl._create_unverified_context()
    transient_http = {429, 500, 502, 503, 504}
    max_attempts = max(1, int(config.size_probe_retries) + 1)
    for attempt in range(max_attempts):
        request = urllib.request.Request(
            fetch_url,
            method="HEAD",
            headers={"User-Agent": config.user_agent},
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=config.timeout_seconds,
                context=context,
            ) as response:
                length = response.headers.get("content-length")
                return {
                    "fetch_url": fetch_url,
                    "http_status": int(response.status),
                    "content_length_bytes": int(length) if length and length.isdigit() else None,
                    "content_type": response.headers.get("content-type", ""),
                    "size_probe_status": "HEAD_OK",
                    "size_probe_error": "",
                }
        except urllib.error.HTTPError as exc:
            if int(exc.code) in transient_http and attempt < max_attempts - 1:
                time.sleep(0.5 * (attempt + 1))
                continue
            return {
                "fetch_url": fetch_url,
                "http_status": int(exc.code),
                "content_length_bytes": None,
                "content_type": "",
                "size_probe_status": "HEAD_HTTP_ERROR",
                "size_probe_error": str(exc),
            }
        except Exception as exc:  # noqa: BLE001 - dry-run must record probe failures.
            if attempt < max_attempts - 1:
                time.sleep(0.5 * (attempt + 1))
                continue
            return {
                "fetch_url": fetch_url,
                "http_status": None,
                "content_length_bytes": None,
                "content_type": "",
                "size_probe_status": "HEAD_FAILED",
                "size_probe_error": repr(exc),
            }
    raise RuntimeError("unreachable size-probe retry state")


def _probe_html_links(
    url: str,
    *,
    config: V42BQtlMpraDryRunConfig,
    verify_tls: bool = True,
) -> dict[str, Any]:
    context = None if verify_tls else ssl._create_unverified_context()
    request = urllib.request.Request(url, headers={"User-Agent": config.user_agent})
    try:
        with urllib.request.urlopen(
            request,
            timeout=config.timeout_seconds,
            context=context,
        ) as response:
            text = response.read(1_000_000).decode("utf-8", "replace")
            parser = _LinkParser()
            parser.feed(text)
            file_like_links = [
                link
                for link in parser.links
                if re.search(
                    r"\.(?:csv|tsv|txt|xlsx|xls|zip|gz|bed|bigBed|bw|bigWig)"
                    r"(?:$|[?#])",
                    link,
                    flags=re.IGNORECASE,
                )
            ]
            return {
                "http_status": int(response.status),
                "content_type": response.headers.get("content-type", ""),
                "page_bytes_read": len(text.encode("utf-8")),
                "file_like_links": file_like_links,
                "link_count": len(parser.links),
                "page_probe_status": "PAGE_OK",
                "page_probe_error": "",
            }
    except Exception as exc:  # noqa: BLE001 - dry-run must record probe failures.
        return {
            "http_status": None,
            "content_type": "",
            "page_bytes_read": 0,
            "file_like_links": [],
            "link_count": 0,
            "page_probe_status": "PAGE_FAILED",
            "page_probe_error": repr(exc),
        }


def _blood_immune_mask(frame: pd.DataFrame) -> pd.Series:
    columns = [
        column
        for column in [
            "study_label",
            "sample_group",
            "tissue_label",
            "condition_label",
            "tissue_ontology_term",
            "qtl_group",
        ]
        if column in frame.columns
    ]
    if not columns:
        return pd.Series(False, index=frame.index)
    text = frame.loc[:, columns].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    pattern = (
        r"blood|immune|macrophage|monocyte|t cell|b cell|lymphocyte|neutrophil|"
        r"\bnk\b|dendritic|cd4|cd8|pbmc|spleen|ebv|lymphoblast|megakaryocyte|"
        r"platelet|erythroid|k562"
    )
    return text.str.contains(pattern, regex=True, na=False)


def _qtl_row(
    *,
    row: pd.Series,
    exact_file_url: str,
    file_role: str,
    selection_tier: str,
    expected_role: str,
    local_target: str,
    config: V42BQtlMpraDryRunConfig,
    probe_size: bool,
) -> dict[str, Any]:
    dataset_id = str(row.get("dataset_id", row.get("qtl_group", "unknown")))
    study_label = str(row.get("study_label", row.get("study", "unknown")))
    quant_method = str(row.get("quant_method", "unknown"))
    source = "eQTL Catalogue" if "dataset_id" in row.index else "GTEx imported via eQTL Catalogue"
    probe = (
        _probe_url(exact_file_url, config=config)
        if probe_size
        else {
            "fetch_url": _to_fetchable_url(exact_file_url),
            "http_status": None,
            "content_length_bytes": None,
            "content_type": "",
            "size_probe_status": "SIZE_NOT_PROBED_BY_POLICY",
            "size_probe_error": "",
        }
    )
    content_length = probe.get("content_length_bytes")
    requires_approval = (
        content_length is None or int(content_length) > config.max_auto_download_bytes
    )
    auto_download_eligible = (
        selection_tier in {"primary_minimal", "secondary_exact_candidate"}
        and content_length is not None
        and int(content_length) <= config.max_auto_download_bytes
        and probe.get("size_probe_status") == "HEAD_OK"
    )
    return {
        "resource_id": f"{dataset_id}_{file_role}",
        "source": source,
        "source_manifest_url": config.eqtl_manifest_url
        if source == "eQTL Catalogue"
        else config.eqtl_imported_manifest_url,
        "dataset_id": dataset_id,
        "study_label": study_label,
        "sample_group": str(row.get("sample_group", row.get("qtl_group", ""))),
        "tissue_label": str(row.get("tissue_label", "")),
        "condition_label": str(row.get("condition_label", "")),
        "context_id": str(row.get("tissue_id", row.get("tissue_ontology_id", ""))),
        "quant_method": quant_method,
        "resource_class": "qtl",
        "evidence_class": "fine_mapped_qtl"
        if file_role in {"credible_sets", "lbf_variable"}
        else "qtl_sumstats",
        "expected_role": expected_role,
        "file_role": file_role,
        "selection_tier": selection_tier,
        "exact_file_url": exact_file_url,
        "local_target": local_target,
        "build": "source_native_unspecified_in_manifest",
        "auto_download_eligible": bool(auto_download_eligible),
        "requires_user_approval": bool(requires_approval),
        "download_action": "dry_run_only_no_download",
        "reason_codes": "BLOOD_IMMUNE_RELEVANT;EXACT_URL_FROM_OFFICIAL_MANIFEST",
        "notes": "File selected from official eQTL Catalogue tabix manifest.",
        **probe,
    }


def select_eqtl_catalogue_files(
    manifest: pd.DataFrame,
    *,
    config: V42BQtlMpraDryRunConfig,
) -> pd.DataFrame:
    mask = _blood_immune_mask(manifest)
    selected = manifest.loc[mask].copy()
    specs: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        quant_method = str(row.get("quant_method", ""))
        is_primary = quant_method == "ge"
        if is_primary:
            selection_tier = "primary_minimal"
            probe_credible = config.probe_primary_qtl_sizes
        else:
            selection_tier = "secondary_exact_candidate"
            probe_credible = config.probe_secondary_qtl_sizes
        cs_url = str(row.get("ftp_cs_path", ""))
        if cs_url and cs_url.lower() != "nan":
            specs.append(
                {
                    "row": row,
                    "exact_file_url": cs_url,
                    "file_role": "credible_sets",
                    "selection_tier": selection_tier,
                    "expected_role": "qtl_colocalization_or_validation_denominator",
                    "local_target": (
                        "D:/3D_RPFM/storage/raw/qtl/eqtl_catalogue/susie/"
                        f"{row.get('study_id', 'unknown')}/{row.get('dataset_id', 'unknown')}/"
                    ),
                    "config": config,
                    "probe_size": probe_credible,
                }
            )
        lbf_url = str(row.get("ftp_lbf_path", ""))
        if is_primary and lbf_url and lbf_url.lower() != "nan":
            specs.append(
                {
                    "row": row,
                    "exact_file_url": lbf_url,
                    "file_role": "lbf_variable",
                    "selection_tier": "optional_support_not_minimal",
                    "expected_role": "optional_susie_support_diagnostics",
                    "local_target": (
                        "D:/3D_RPFM/storage/raw/qtl/eqtl_catalogue/susie/"
                        f"{row.get('study_id', 'unknown')}/{row.get('dataset_id', 'unknown')}/"
                    ),
                    "config": config,
                    "probe_size": config.probe_optional_lbf_sizes,
                }
            )
    rows = _materialize_qtl_specs(specs, config=config)
    return pd.DataFrame(rows)


def select_imported_gtex_files(
    manifest: pd.DataFrame,
    *,
    config: V42BQtlMpraDryRunConfig,
) -> pd.DataFrame:
    selected_groups = {
        "Whole_Blood",
        "Cells_EBV-transformed_lymphocytes",
        "Spleen",
    }
    selected = manifest.loc[
        manifest.get("qtl_group", pd.Series("", index=manifest.index)).isin(selected_groups)
        & (manifest.get("quant_method", pd.Series("", index=manifest.index)) == "ge")
    ].copy()
    specs: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        specs.append(
            {
                "row": row,
                "exact_file_url": str(row.get("ftp_path", "")),
                "file_role": "imported_sumstats",
                "selection_tier": "secondary_exact_candidate",
                "expected_role": "external_qtl_validation_or_support_only_not_primary_training",
                "local_target": "D:/3D_RPFM/storage/raw/qtl/gtex_v8_imported_eqtl_catalogue/",
                "config": config,
                "probe_size": config.probe_secondary_qtl_sizes,
            }
        )
    rows = _materialize_qtl_specs(specs, config=config)
    return pd.DataFrame(rows)


def _materialize_qtl_specs(
    specs: list[dict[str, Any]],
    *,
    config: V42BQtlMpraDryRunConfig,
) -> list[dict[str, Any]]:
    if not specs:
        return []
    if config.size_probe_workers <= 1 or sum(bool(spec["probe_size"]) for spec in specs) <= 1:
        return [_qtl_row(**spec) for spec in specs]
    workers = max(1, int(config.size_probe_workers))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(lambda spec: _qtl_row(**spec), specs))


def inspect_mpra_portals(config: V42BQtlMpraDryRunConfig) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for resource_id, source, url, verify_tls, notes in [
        (
            "kircher_satmutmpra_portal",
            "Kircher saturation mutagenesis MPRA portal",
            config.kircher_url,
            True,
            (
                "Portal page advertises interactive downloads, but the static HTML did not "
                "expose a direct bulk processed table URL."
            ),
        ),
        (
            "mpravardb_portal",
            "MPRAVarDB portal",
            config.mpravardb_url,
            False,
            (
                "Shiny page exposes query/download UI but no static bulk processed table URL "
                "was found in the HTML."
            ),
        ),
    ]:
        page = _probe_html_links(url, config=config, verify_tls=verify_tls)
        exact_links = [
            link
            for link in page.get("file_like_links", [])
            if re.search(r"\.(?:csv|tsv|txt|xlsx|xls|zip|gz)(?:$|[?#])", link, re.I)
        ]
        status = "EXACT_BULK_URL_DISCOVERED" if exact_links else "NO_EXACT_BULK_URL_DISCOVERED"
        rows.append(
            {
                "resource_id": resource_id,
                "source": source,
                "source_manifest_url": url,
                "dataset_id": "",
                "study_label": source,
                "sample_group": "",
                "tissue_label": "",
                "condition_label": "",
                "context_id": "",
                "quant_method": "",
                "resource_class": "mpra_variant_effect",
                "evidence_class": "variant_level_regulatory_effect",
                "expected_role": "variant_level_regulatory_effect_denominator_rescue",
                "file_role": "portal_or_manual_export",
                "selection_tier": "manual_blocker"
                if not exact_links
                else "secondary_exact_candidate",
                "exact_file_url": ";".join(exact_links),
                "fetch_url": url,
                "local_target": (
                    "D:/3D_RPFM/storage/raw/variant_effect/mpra/"
                    f"{resource_id.replace('_portal', '')}/"
                ),
                "build": "portal_metadata_mixed_or_unspecified",
                "auto_download_eligible": False,
                "requires_user_approval": True,
                "download_action": "manual_required_no_download",
                "http_status": page.get("http_status"),
                "content_length_bytes": None,
                "content_type": page.get("content_type", ""),
                "size_probe_status": status,
                "size_probe_error": page.get("page_probe_error", ""),
                "reason_codes": status,
                "notes": notes
                + f" link_count={page.get('link_count')}; page_status={page.get('page_probe_status')}",
            }
        )
    return pd.DataFrame(rows)


def _with_size_columns(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        frame["content_length_gb"] = []
        frame["estimated_download_bytes"] = []
        frame["estimated_download_gb"] = []
        return frame
    frame = frame.copy()
    frame["content_length_gb"] = frame["content_length_bytes"].map(_bytes_to_gb)
    frame["estimated_download_bytes"] = frame.apply(
        lambda row: row["content_length_bytes"]
        if bool(row.get("auto_download_eligible", False))
        else 0,
        axis=1,
    )
    frame["estimated_download_gb"] = frame["estimated_download_bytes"].map(_bytes_to_gb)
    return frame


def _freeze_output(output: Path, schema_version: str) -> None:
    freeze_path = output / "v4_2b_freeze_manifest.json"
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


def run_v4_2b_qtl_mpra_file_selection_dry_run(
    config: V42BQtlMpraDryRunConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = _path(config.output_dir)
    if output is None:
        raise ValueError("output_dir cannot be None")
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    (output / "scripts").mkdir(exist_ok=True)

    eqtl_manifest = _read_remote_table(
        config.eqtl_manifest_url,
        config.timeout_seconds,
        config.user_agent,
    )
    imported_manifest = _read_remote_table(
        config.eqtl_imported_manifest_url,
        config.timeout_seconds,
        config.user_agent,
    )
    qtl_selected = pd.concat(
        [
            select_eqtl_catalogue_files(eqtl_manifest, config=config),
            select_imported_gtex_files(imported_manifest, config=config),
        ],
        ignore_index=True,
    )
    mpra_selected = inspect_mpra_portals(config)
    manifest = pd.concat([qtl_selected, mpra_selected], ignore_index=True, sort=False)
    manifest = _with_size_columns(manifest)

    manifest.to_csv(output / "v4_2b_exact_file_selection_manifest.tsv", sep="\t", index=False)
    qtl_selected = _with_size_columns(qtl_selected)
    qtl_selected.to_csv(output / "v4_2b_qtl_selected_files.tsv", sep="\t", index=False)
    mpra_selected = _with_size_columns(mpra_selected)
    mpra_selected.to_csv(output / "v4_2b_mpra_selected_files.tsv", sep="\t", index=False)

    manual_blockers = manifest.loc[
        (manifest["selection_tier"] == "manual_blocker")
        | manifest["content_length_bytes"].isna()
        | manifest["requires_user_approval"].astype(bool)
    ].copy()
    manual_blockers.to_csv(output / "v4_2b_manual_blockers.tsv", sep="\t", index=False)

    by_source = (
        manifest.groupby(["resource_class", "source", "selection_tier"], dropna=False)
        .agg(
            file_count=("resource_id", "size"),
            known_content_gb=("content_length_gb", "sum"),
            auto_download_gb=("estimated_download_gb", "sum"),
            head_ok_count=("size_probe_status", lambda x: int((x == "HEAD_OK").sum())),
            manual_or_unknown_count=(
                "size_probe_status",
                lambda x: int((x != "HEAD_OK").sum()),
            ),
        )
        .reset_index()
    )
    by_source.to_csv(output / "v4_2b_budget_by_source.tsv", sep="\t", index=False)

    primary_qtl = manifest.loc[
        (manifest["resource_class"] == "qtl")
        & (manifest["file_role"] == "credible_sets")
        & (manifest["selection_tier"] == "primary_minimal")
    ]
    qtl_status = (
        "PASS_EXACT_PRIMARY_CREDIBLE_SETS_SELECTED"
        if len(primary_qtl) > 0
        else "FAIL_NO_PRIMARY_QTL_EXACT_FILES"
    )
    mpra_blocked = bool(
        (
            (manifest["resource_class"] == "mpra_variant_effect")
            & (manifest["selection_tier"] == "manual_blocker")
        ).any()
    )
    mpra_status = (
        "MANUAL_BLOCKED_NO_STATIC_BULK_URL"
        if mpra_blocked
        else "PASS_EXACT_MPRA_FILES_SELECTED"
    )
    overall_status = (
        "PARTIAL_READY_QTL_EXACT_MPRA_MANUAL_BLOCKED"
        if qtl_status.startswith("PASS") and mpra_status.startswith("MANUAL")
        else "READY_EXACT_SELECTION"
        if qtl_status.startswith("PASS")
        else "NOT_READY"
    )
    known_auto_download_gb = float(manifest["estimated_download_gb"].fillna(0.0).sum())
    selected_content_gb = float(
        primary_qtl["content_length_gb"].fillna(0.0).sum()
    )
    summary = {
        "schema_version": "4.2b.0",
        "dry_run_only": True,
        "downloaded_large_files": False,
        "overall_status": overall_status,
        "qtl_exact_selection_status": qtl_status,
        "mpra_exact_selection_status": mpra_status,
        "selected_manifest_rows": int(len(manifest)),
        "primary_qtl_credible_set_files": int(len(primary_qtl)),
        "primary_qtl_known_content_gb": selected_content_gb,
        "auto_download_eligible_files": int(manifest["auto_download_eligible"].sum()),
        "estimated_auto_download_gb": known_auto_download_gb,
        "estimated_postprocess_storage_min_gb": known_auto_download_gb
        * config.postprocess_multiplier_min,
        "estimated_postprocess_storage_max_gb": known_auto_download_gb
        * config.postprocess_multiplier_max,
        "manual_blocker_rows": int(len(manual_blockers)),
        "guardrails": {
            "no_large_body_downloads": True,
            "do_not_download_optional_lbf_by_default": True,
            "do_not_treat_portal_ui_as_exact_bulk_file": True,
            "require_user_approval_over_bytes": config.max_auto_download_bytes,
        },
    }
    (output / "v4_2b_selection_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report = f"""# 3D-RPFM V4.2b QTL/MPRA exact file selection dry-run

This run selected exact processed QTL/MPRA file candidates without downloading
large file bodies.

## Decision

- Overall status: `{overall_status}`
- QTL exact selection: `{qtl_status}`
- MPRA exact selection: `{mpra_status}`

## Minimal QTL selection

- Primary exact QTL files: {len(primary_qtl)} blood/immune `ge` SuSiE credible-set files.
- Known compressed primary QTL size: {selected_content_gb:.3f} GB.
- Auto-download eligible rows across the manifest: {summary["auto_download_eligible_files"]}.
- Estimated auto-download size if approved: {known_auto_download_gb:.3f} GB.
- Estimated parsed/indexed storage: {summary["estimated_postprocess_storage_min_gb"]:.3f}-{summary["estimated_postprocess_storage_max_gb"]:.3f} GB.

## MPRA status

Kircher satMutMPRA and MPRAVarDB were probed as official MPRA/variant-effect
portals. No static bulk processed file URL was exposed by the probed HTML, so
they are retained as manual blockers rather than fabricated download targets.

## Guardrails

- No raw sequencing or large body files were downloaded.
- Optional SuSiE LBF files are listed but not size-probed or selected for the
  minimal download budget by default.
- GTEx imported eQTL files are exact secondary candidates, not the primary QTL
  denominator.
"""
    (output / "v4_2b_exact_file_selection_report.md").write_text(report, encoding="utf-8")
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": "4.2b.0",
                "analysis": "qtl_mpra_exact_file_selection_dry_run",
                "eqtl_manifest_url": config.eqtl_manifest_url,
                "eqtl_imported_manifest_url": config.eqtl_imported_manifest_url,
                "kircher_url": config.kircher_url,
                "mpravardb_url": config.mpravardb_url,
                "downloaded_large_files": False,
            },
            input_paths=[],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    _freeze_output(output, "4.2b.0")
    return summary
