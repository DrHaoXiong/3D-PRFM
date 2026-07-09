from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pandas as pd

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.6.0"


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
class V46TaskMatchedDiscoveryConfig:
    output_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/"
        "v4_6_task_matched_denominator_discovery_20260629"
    )
    random_seed: int = 20260629
    network_probe: bool = True
    timeout_seconds: int = 25
    max_auto_download_bytes: int = 250_000_000
    min_ready_positives: int = 100
    min_ready_nonhits: int = 200


class _HrefParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        values = dict(attrs)
        href = values.get("href")
        if href:
            self.hrefs.append(href)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _request_url(
    url: str,
    *,
    method: str = "GET",
    timeout_seconds: int = 25,
    max_read_bytes: int = 1_000_000,
) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        method=method,
        headers={
            "User-Agent": "3D-RPFM-v4.6-task-matched-denominator-discovery",
            "Accept": "application/json,text/html,text/plain,*/*",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            content = b""
            if method == "GET":
                content = response.read(max_read_bytes)
            return {
                "url": url,
                "method": method,
                "probe_status": "OK",
                "http_status": int(response.status),
                "content_length": int(response.headers.get("Content-Length") or 0),
                "content_type": response.headers.get("Content-Type", ""),
                "fetched_at_utc": _now(),
                "body_preview": content.decode("utf-8", "replace"),
                "error": "",
            }
    except urllib.error.HTTPError as exc:
        return {
            "url": url,
            "method": method,
            "probe_status": "HTTP_ERROR",
            "http_status": int(exc.code),
            "content_length": 0,
            "content_type": "",
            "fetched_at_utc": _now(),
            "body_preview": "",
            "error": str(exc),
        }
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {
            "url": url,
            "method": method,
            "probe_status": "ERROR",
            "http_status": 0,
            "content_length": 0,
            "content_type": "",
            "fetched_at_utc": _now(),
            "body_preview": "",
            "error": str(exc),
        }


def _candidate_sources() -> list[dict[str, Any]]:
    """Pre-registered source list for task-matched denominator discovery.

    These rows intentionally mix directly usable resources and likely manual
    rescue candidates.  V4.6 is a discovery/audit step; it must not silently
    promote prediction resources or support annotations into truth labels.
    """

    return [
        {
            "source_id": "gasperini_2019_crispri_perturbseq_gse120861",
            "priority_rank": 1,
            "source_name": "Gasperini 2019 CRISPRi Perturb-seq",
            "official_url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE120861",
            "discovery_url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE120nnn/GSE120861/suppl/",
            "discovery_kind": "ncbi_ftp_directory",
            "perturbation_unit": "element_or_grna_group",
            "readout_type": "single_cell_gene_expression",
            "cell_context": "K562",
            "coordinate_build": "original_publication_mixed_requires_harmonization",
            "has_positive_pairs": True,
            "has_assayed_nonhit_pairs": True,
            "has_full_tested_denominator": True,
            "has_target_gene_label": True,
            "raw_required_or_not": "no_for_pair_tables_raw_required_for_full_reanalysis",
            "leakage_status": "prior_project_external_validation_candidate",
            "usable_for_training": False,
            "usable_for_external": False,
            "usable_for_diagnostic": True,
            "notes": (
                "Official GEO supplementary directory contains gene-gRNA-group pair "
                "tables and all DEG results; useful for denominator reconstruction, "
                "but not clean new held-out evidence in this project."
            ),
        },
        {
            "source_id": "engreitz_crispr_comparison_encode_re2g_benchmark",
            "priority_rank": 2,
            "source_name": "EngreitzLab CRISPR comparison / ENCODE-rE2G benchmark",
            "official_url": "https://github.com/EngreitzLab/CRISPR_comparison",
            "discovery_url": (
                "https://api.github.com/repos/EngreitzLab/CRISPR_comparison/"
                "contents/resources/crispr_data?ref=main"
            ),
            "discovery_kind": "github_contents_api",
            "perturbation_unit": "element",
            "readout_type": "gene_expression_crispri_benchmark",
            "cell_context": "K562_and_heldout_5_cell_types",
            "coordinate_build": "GRCh38",
            "has_positive_pairs": True,
            "has_assayed_nonhit_pairs": True,
            "has_full_tested_denominator": True,
            "has_target_gene_label": True,
            "raw_required_or_not": "no",
            "leakage_status": "curated_from_fulco_gasperini_nasser_like_sources",
            "usable_for_training": True,
            "usable_for_external": False,
            "usable_for_diagnostic": True,
            "notes": (
                "Exact small GRCh38 benchmark tables are directly downloadable. "
                "This is a strong residual-module development denominator, not a "
                "new independent held-out rescue."
            ),
        },
        {
            "source_id": "schraivogel_2020_tapseq_gse135497",
            "priority_rank": 3,
            "source_name": "Schraivogel 2020 TAP-seq",
            "official_url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE135497",
            "discovery_url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE135nnn/GSE135497/suppl/",
            "discovery_kind": "ncbi_ftp_directory",
            "perturbation_unit": "element",
            "readout_type": "targeted_gene_expression",
            "cell_context": "K562",
            "coordinate_build": "GRCh37_original_liftover_required",
            "has_positive_pairs": True,
            "has_assayed_nonhit_pairs": True,
            "has_full_tested_denominator": True,
            "has_target_gene_label": True,
            "raw_required_or_not": "partial_small_processed_plus_supplement_required",
            "leakage_status": "no_prior_project_training_use_detected",
            "usable_for_training": True,
            "usable_for_external": True,
            "usable_for_diagnostic": True,
            "notes": (
                "Project already has TAP-seq reconstruction code. It can create "
                "assayed nonhits by crossing observed enhancers with assayed target "
                "genes, but exact supplement/status files must be frozen."
            ),
        },
        {
            "source_id": "morris_2023_sting_beesting_gse171452",
            "priority_rank": 4,
            "source_name": "Morris 2023 STING/beeSTING",
            "official_url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE171452",
            "discovery_url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE171nnn/GSE171452/suppl/",
            "discovery_kind": "ncbi_ftp_directory",
            "perturbation_unit": "variant_or_cCRE_region",
            "readout_type": "single_cell_gene_or_protein_expression",
            "cell_context": "erythroid_progenitor_K562_related",
            "coordinate_build": "requires_detection",
            "has_positive_pairs": True,
            "has_assayed_nonhit_pairs": True,
            "has_full_tested_denominator": "unknown_from_small_geo_files",
            "has_target_gene_label": True,
            "raw_required_or_not": "manual_raw_or_supplementary_table_rescue_required",
            "leakage_status": "prior_project_heldout_scaffold",
            "usable_for_training": False,
            "usable_for_external": True,
            "usable_for_diagnostic": True,
            "notes": (
                "Most task-matched to GWAS regulatory variants, but GEO small files "
                "do not expose a ready positive+nonhit pair table; RAW tar is manual-only."
            ),
        },
        {
            "source_id": "argschwind_encode4_crispr_data",
            "priority_rank": 5,
            "source_name": "ENCODE4 distal regulation CRISPR data reanalysis",
            "official_url": "https://github.com/argschwind/ENCODE_CRISPR_data",
            "discovery_url": (
                "https://api.github.com/repos/argschwind/ENCODE_CRISPR_data/"
                "contents/resources?ref=main"
            ),
            "discovery_kind": "github_contents_api",
            "perturbation_unit": "element",
            "readout_type": "gene_expression_crispri_reanalysis",
            "cell_context": "multi_context",
            "coordinate_build": "GRCh38_liftover_pipeline",
            "has_positive_pairs": True,
            "has_assayed_nonhit_pairs": True,
            "has_full_tested_denominator": "likely_but_requires_output_file_discovery",
            "has_target_gene_label": True,
            "raw_required_or_not": "pipeline_or_release_download_required",
            "leakage_status": "derived_from_known_crispri_benchmarks",
            "usable_for_training": True,
            "usable_for_external": False,
            "usable_for_diagnostic": True,
            "notes": (
                "Useful curated reanalysis route, but repository discovery must verify "
                "whether pair-level outputs are directly distributed."
            ),
        },
        {
            "source_id": "astroreg_primary_astrocyte_crispri",
            "priority_rank": 6,
            "source_name": "AstroREG primary astrocyte CRISPRi",
            "official_url": "https://www.nature.com/articles/s41593-025-02154-3",
            "discovery_url": "https://www.nature.com/articles/s41593-025-02154-3",
            "discovery_kind": "landing_page_only",
            "perturbation_unit": "element",
            "readout_type": "single_cell_gene_expression",
            "cell_context": "primary_human_astrocyte",
            "coordinate_build": "unknown_requires_detection",
            "has_positive_pairs": True,
            "has_assayed_nonhit_pairs": "unknown",
            "has_full_tested_denominator": "unknown",
            "has_target_gene_label": True,
            "raw_required_or_not": "manual_processed_table_discovery_required",
            "leakage_status": "no_prior_project_use_detected_context_mismatch",
            "usable_for_training": False,
            "usable_for_external": True,
            "usable_for_diagnostic": True,
            "notes": (
                "Potential independent denominator, but cell context is not blood/immune "
                "and processed denominator availability must be checked manually."
            ),
        },
        {
            "source_id": "mpra_mpravardb_variant_effect_only",
            "priority_rank": 7,
            "source_name": "MPRAVarDB / UCSC MPRA variant-effect denominator",
            "official_url": "https://hgdownload.soe.ucsc.edu/gbdb/hg38/mpra/mpravardb/",
            "discovery_url": "https://hgdownload.soe.ucsc.edu/gbdb/hg38/mpra/mpravardb/",
            "discovery_kind": "landing_page_only",
            "perturbation_unit": "variant",
            "readout_type": "reporter_activity_not_gene_expression",
            "cell_context": "multi_cell_line",
            "coordinate_build": "GRCh38",
            "has_positive_pairs": True,
            "has_assayed_nonhit_pairs": True,
            "has_full_tested_denominator": True,
            "has_target_gene_label": False,
            "raw_required_or_not": "already_frozen_in_v4_3",
            "leakage_status": "already_ingested_support_only",
            "usable_for_training": False,
            "usable_for_external": False,
            "usable_for_diagnostic": True,
            "notes": (
                "Variant-level denominator exists, but the readout is reporter activity "
                "and it has no target-gene expression label; support annotation only."
            ),
        },
        {
            "source_id": "eqtl_catalogue_susie_credible_sets",
            "priority_rank": 8,
            "source_name": "eQTL Catalogue SuSiE credible sets",
            "official_url": "https://www.ebi.ac.uk/eqtl/",
            "discovery_url": (
                "https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/sumstats/"
            ),
            "discovery_kind": "landing_page_only",
            "perturbation_unit": "genetic_association",
            "readout_type": "observational_expression_association",
            "cell_context": "blood_immune_contexts_frozen_in_v4_2c",
            "coordinate_build": "GRCh38_or_study_specific_requires_manifest",
            "has_positive_pairs": False,
            "has_assayed_nonhit_pairs": False,
            "has_full_tested_denominator": False,
            "has_target_gene_label": True,
            "raw_required_or_not": "already_frozen_in_v4_2c",
            "leakage_status": "already_ingested_support_only",
            "usable_for_training": False,
            "usable_for_external": False,
            "usable_for_diagnostic": True,
            "notes": (
                "Useful variant-gene support channel, but not perturbational and has "
                "no assayed nonhit denominator."
            ),
        },
    ]


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _is_unknown(value: object) -> bool:
    text = str(value).strip().lower()
    return text in {"unknown", "likely_but_requires_output_file_discovery", "unknown_from_small_geo_files"}


def _file_name_from_href(href: str) -> str:
    return href.rstrip("/").rsplit("/", maxsplit=1)[-1]


def _parse_size_token(value: str) -> int:
    text = value.strip()
    if not text or text == "-":
        return 0
    match = re.match(r"^([0-9]+(?:\.[0-9]+)?)([KMGT]?)$", text, flags=re.IGNORECASE)
    if not match:
        return 0
    number = float(match.group(1))
    suffix = match.group(2).upper()
    multiplier = {
        "": 1,
        "K": 1024,
        "M": 1024**2,
        "G": 1024**3,
        "T": 1024**4,
    }[suffix]
    return int(number * multiplier)


def _ncbi_ftp_size_map(body: str) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for line in body.splitlines():
        href_match = re.search(r'href="([^"]+)"', line)
        if not href_match:
            continue
        name = _file_name_from_href(href_match.group(1))
        size_match = re.search(
            r"</a>\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}\s+([0-9.]+[KMGT]?|-)",
            line,
            flags=re.IGNORECASE,
        )
        sizes[name] = _parse_size_token(size_match.group(1)) if size_match else 0
    return sizes


def _classify_file_candidate(source_id: str, name: str) -> dict[str, Any]:
    lowered = name.lower()
    pair_keywords = ("pair", "benchmark", "deg_results", "crispr")
    label_keywords = ("pair_table", "benchmark", "deg_results", "table")
    raw_large = lowered.endswith(".tar") or lowered.endswith(".bam") or lowered.endswith(".mtx.gz")
    is_pair = any(keyword in lowered for keyword in pair_keywords)
    if source_id == "gasperini_2019_crispri_perturbseq_gse120861":
        is_pair = (
            "gene_grnagroup_pair_table" in lowered
            or "all_deg_results" in lowered
            or "grna_groups" in lowered
        )
    if source_id == "engreitz_crispr_comparison_encode_re2g_benchmark":
        is_pair = lowered.startswith("epcrisprbenchmark") and lowered.endswith(".tsv.gz")
    if source_id == "morris_2023_sting_beesting_gse171452":
        is_pair = False
    if source_id == "schraivogel_2020_tapseq_gse135497":
        is_pair = "tasc_screen" in lowered or "perstatus" in lowered or lowered.endswith(".gtf.gz")
    return {
        "is_processed_pair_table_candidate": bool(is_pair and not raw_large),
        "is_large_raw_or_matrix": bool(raw_large),
        "candidate_role": (
            "processed_pair_or_denominator_component"
            if is_pair and not raw_large
            else "large_raw_or_full_matrix"
            if raw_large
            else "metadata_or_other"
        ),
        "label_evidence_hint": bool(any(keyword in lowered for keyword in label_keywords)),
    }


def _discover_files_for_source(
    source: dict[str, Any],
    probe: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not probe or probe.get("probe_status") != "OK":
        return []
    source_id = str(source["source_id"])
    url = str(source["discovery_url"])
    kind = str(source["discovery_kind"])
    body = str(probe.get("body_preview") or "")
    rows: list[dict[str, Any]] = []
    if kind == "ncbi_ftp_directory":
        parser = _HrefParser()
        parser.feed(body)
        size_map = _ncbi_ftp_size_map(body)
        for href in parser.hrefs:
            if href.startswith("/"):
                file_url = urllib.request.urljoin(url, href)
            else:
                file_url = urllib.request.urljoin(url, href)
            name = _file_name_from_href(href)
            if not name or name == "..":
                continue
            rows.append(
                {
                    "source_id": source_id,
                    "file_name": name,
                    "file_url": file_url,
                    "file_size_bytes": int(size_map.get(name, 0)),
                    "direct_download_url": file_url,
                    **_classify_file_candidate(source_id, name),
                }
            )
    elif kind == "github_contents_api":
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = []
        if isinstance(payload, dict):
            payload = [payload]
        if not isinstance(payload, list):
            return rows
        for item in payload:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", ""))
            file_url = str(item.get("html_url", ""))
            download_url = str(item.get("download_url") or "")
            rows.append(
                {
                    "source_id": source_id,
                    "file_name": name,
                    "file_url": file_url,
                    "file_size_bytes": int(item.get("size") or 0),
                    "direct_download_url": download_url,
                    **_classify_file_candidate(source_id, name),
                }
            )
    return rows


def _probe_sources(
    sources: list[dict[str, Any]],
    *,
    network_probe: bool,
    timeout_seconds: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    probe_rows: list[dict[str, Any]] = []
    file_rows: list[dict[str, Any]] = []
    for source in sources:
        url = str(source["discovery_url"])
        if not network_probe:
            probe = {
                "url": url,
                "method": "GET",
                "probe_status": "SKIPPED",
                "http_status": 0,
                "content_length": 0,
                "content_type": "",
                "fetched_at_utc": "",
                "body_preview": "",
                "error": "network_probe_disabled",
            }
        else:
            probe = _request_url(url, timeout_seconds=timeout_seconds)
        probe_rows.append({key: value for key, value in probe.items() if key != "body_preview"})
        file_rows.extend(_discover_files_for_source(source, probe))
    return pd.DataFrame(probe_rows), pd.DataFrame(file_rows)


def _source_decisions(
    source_frame: pd.DataFrame,
    file_frame: pd.DataFrame,
    *,
    max_auto_download_bytes: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    recommendations: list[dict[str, Any]] = []
    if file_frame.empty:
        counts = pd.DataFrame(
            columns=["source_id", "processed_file_count", "large_raw_file_count", "small_download_bytes"]
        )
    else:
        small = file_frame.loc[
            file_frame["is_processed_pair_table_candidate"].astype(bool)
            & file_frame["file_size_bytes"].fillna(0).astype(int).le(max_auto_download_bytes)
        ].copy()
        counts = (
            file_frame.groupby("source_id", dropna=False)
            .agg(
                processed_file_count=("is_processed_pair_table_candidate", "sum"),
                large_raw_file_count=("is_large_raw_or_matrix", "sum"),
                small_download_bytes=("file_size_bytes", "sum"),
            )
            .reset_index()
        )
        for item in small.itertuples(index=False):
            recommendations.append(
                {
                    "source_id": item.source_id,
                    "file_name": item.file_name,
                    "download_url": item.direct_download_url or item.file_url,
                    "bytes": int(item.file_size_bytes or 0),
                    "download_policy": "small_processed_candidate_manual_approval_recommended",
                    "use_case": "denominator_reconstruction_or_schema_inspection",
                }
            )
    merged = source_frame.merge(counts, on="source_id", how="left")
    for column in ["processed_file_count", "large_raw_file_count", "small_download_bytes"]:
        merged[column] = merged[column].fillna(0).astype(int)
    for row in merged.to_dict(orient="records"):
        processed_direct = row["processed_file_count"] > 0
        task_matched = (
            str(row["readout_type"]).find("gene_expression") >= 0
            or str(row["readout_type"]).find("targeted_gene_expression") >= 0
            or str(row["readout_type"]).find("crispri_benchmark") >= 0
        ) and _as_bool(row["has_target_gene_label"])
        denominator_claimed = (
            _as_bool(row["has_positive_pairs"])
            and _as_bool(row["has_assayed_nonhit_pairs"])
            and _as_bool(row["has_full_tested_denominator"])
        )
        exact_ready = bool(task_matched and denominator_claimed and processed_direct)
        source_id = str(row["source_id"])
        if source_id in {"mpra_mpravardb_variant_effect_only", "eqtl_catalogue_susie_credible_sets"}:
            decision = "EXCLUDE_AS_PRIMARY_TRUTH_DENOMINATOR"
            use_class = "support_or_diagnostic_only"
        elif exact_ready and str(row["leakage_status"]) == "no_prior_project_training_use_detected":
            decision = "READY_FOR_DENOMINATOR_FREEZE"
            use_class = "candidate_training_or_external_after_provenance_check"
        elif exact_ready:
            decision = "READY_WITH_LEAKAGE_OR_PROVENANCE_LIMITATIONS"
            use_class = "development_or_diagnostic_not_clean_heldout"
        elif task_matched and (_is_unknown(row["has_full_tested_denominator"]) or not processed_direct):
            decision = "MANUAL_RESCUE_REQUIRED"
            use_class = "manual_processed_table_or_raw_reanalysis_needed"
        else:
            decision = "DIAGNOSTIC_ONLY_NOT_IDENTIFIABLE"
            use_class = "not_primary"
        row["task_matched_expression_readout"] = bool(task_matched)
        row["processed_pair_table_directly_found"] = bool(processed_direct)
        row["denominator_claimed_by_source_metadata"] = bool(denominator_claimed)
        row["v4_6_source_decision"] = decision
        row["v4_6_use_class"] = use_class
        row["primary_truth_denominator_allowed"] = bool(
            decision
            in {
                "READY_FOR_DENOMINATOR_FREEZE",
                "READY_WITH_LEAKAGE_OR_PROVENANCE_LIMITATIONS",
            }
            and source_id
            not in {"mpra_mpravardb_variant_effect_only", "eqtl_catalogue_susie_credible_sets"}
        )
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(recommendations)


def _overall_decision(source_decisions: pd.DataFrame) -> dict[str, Any]:
    ready_clean = source_decisions[
        source_decisions["v4_6_source_decision"].eq("READY_FOR_DENOMINATOR_FREEZE")
    ]
    ready_limited = source_decisions[
        source_decisions["v4_6_source_decision"].eq("READY_WITH_LEAKAGE_OR_PROVENANCE_LIMITATIONS")
    ]
    manual = source_decisions[source_decisions["v4_6_source_decision"].eq("MANUAL_RESCUE_REQUIRED")]
    excluded = source_decisions[
        source_decisions["v4_6_source_decision"].eq("EXCLUDE_AS_PRIMARY_TRUTH_DENOMINATOR")
    ]
    if not ready_clean.empty:
        overall = "GO_FREEZE_CLEAN_TASK_MATCHED_DENOMINATOR"
    elif not ready_limited.empty:
        overall = "PARTIAL_GO_FREEZE_KNOWN_DENOMINATORS_NEW_HELDOUT_STILL_NEEDED"
    elif not manual.empty:
        overall = "PARTIAL_GO_MANUAL_RESCUE_REQUIRED"
    else:
        overall = "NO_GO_NO_DIRECT_TASK_MATCHED_DENOMINATOR_FOUND"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": overall,
        "performance_claim_allowed": False,
        "training_allowed_now": bool(not ready_clean.empty or not ready_limited.empty),
        "clean_external_heldout_ready": bool(not ready_clean.empty),
        "ready_clean_source_ids": sorted(ready_clean["source_id"].astype(str).tolist()),
        "ready_limited_source_ids": sorted(ready_limited["source_id"].astype(str).tolist()),
        "manual_rescue_source_ids": sorted(manual["source_id"].astype(str).tolist()),
        "excluded_primary_truth_source_ids": sorted(excluded["source_id"].astype(str).tolist()),
        "next_step_priority": [
            "freeze directly available pair-level denominators before any model changes",
            "inspect TAP-seq exact supplement/status files because project code can reconstruct assayed nonhits",
            "use Gasperini/Engreitz only with leakage-aware role labels",
            "do not treat MPRA, QTL, ABC, rE2G predictions, or missing support as gene-level truth",
            "keep STING/beeSTING as external/manual rescue unless full positive+nonhit table is recovered",
        ],
    }


def _write_report(
    output: Path,
    source_decisions: pd.DataFrame,
    file_candidates: pd.DataFrame,
    decision: dict[str, Any],
) -> None:
    ready = source_decisions[
        source_decisions["v4_6_source_decision"].str.startswith("READY", na=False)
    ]
    manual = source_decisions[source_decisions["v4_6_source_decision"].eq("MANUAL_RESCUE_REQUIRED")]
    lines = [
        "# 3D-RPFM V4.6 task-matched perturbation denominator discovery",
        "",
        "This sprint is a discovery/dry-run audit. It does not train, tune, or make a",
        "performance claim. The target resource type is:",
        "",
        "`variant/element perturbation -> gene expression readout` with explicit positive",
        "and assayed non-hit denominator.",
        "",
        "## Decision",
        "",
        f"`{decision['overall_decision']}`",
        "",
        f"- Performance claim allowed: `{decision['performance_claim_allowed']}`",
        f"- Training allowed now: `{decision['training_allowed_now']}`",
        f"- Clean external held-out ready: `{decision['clean_external_heldout_ready']}`",
        "",
        "## Directly actionable denominator candidates",
        "",
    ]
    if ready.empty:
        lines.append("No directly actionable denominator candidate was found.")
    else:
        for row in ready.sort_values("priority_rank").itertuples(index=False):
            lines.extend(
                [
                    f"- `{row.source_id}`: {row.v4_6_source_decision}; "
                    f"processed files found = {row.processed_file_count}; "
                    f"leakage = `{row.leakage_status}`.",
                ]
            )
    lines.extend(["", "## Manual rescue candidates", ""])
    if manual.empty:
        lines.append("No manual rescue candidate was required by the current probe.")
    else:
        for row in manual.sort_values("priority_rank").itertuples(index=False):
            lines.append(
                f"- `{row.source_id}`: {row.notes}"
            )
    processed_count = (
        int(file_candidates["is_processed_pair_table_candidate"].sum())
        if not file_candidates.empty
        else 0
    )
    lines.extend(
        [
            "",
            "## File discovery summary",
            "",
            f"- Candidate source count: {len(source_decisions)}",
            f"- Processed pair/denominator file candidates: {processed_count}",
            f"- Large raw/full-matrix candidates: "
            f"{int(file_candidates['is_large_raw_or_matrix'].sum()) if not file_candidates.empty else 0}",
            "",
            "## Interpretation boundary",
            "",
            "- MPRA and eQTL resources remain support annotations, not target-gene truth labels.",
            "- Missing support is not an assayed non-hit.",
            "- STING/beeSTING remains high-value but requires full pair-level denominator recovery.",
            "- Gasperini/Engreitz denominators are useful for development, but role labels must preserve",
            "  prior project exposure/leakage limits.",
            "",
        ]
    )
    (output / "v4_6_task_matched_denominator_discovery_report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _freeze_output_manifest(output: Path) -> None:
    freeze_path = output / "v4_6_freeze_manifest.json"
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


def run_v4_6_task_matched_denominator_discovery(
    config: V46TaskMatchedDiscoveryConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = _path(config.output_dir)
    if output is None:
        raise ValueError("V4.6 output_dir is required")
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    (output / "scripts").mkdir(exist_ok=True)

    sources = _candidate_sources()
    source_frame = pd.DataFrame(sources).sort_values("priority_rank", kind="stable")
    probe_frame, file_candidates = _probe_sources(
        sources,
        network_probe=config.network_probe,
        timeout_seconds=config.timeout_seconds,
    )
    source_decisions, download_recommendations = _source_decisions(
        source_frame,
        file_candidates,
        max_auto_download_bytes=config.max_auto_download_bytes,
    )
    decision = _overall_decision(source_decisions)

    source_decisions.to_csv(output / "v4_6_candidate_source_manifest.tsv", sep="\t", index=False)
    probe_frame.to_csv(output / "v4_6_url_probe_results.tsv", sep="\t", index=False)
    file_candidates.to_csv(output / "v4_6_processed_file_candidates.tsv", sep="\t", index=False)
    download_recommendations.to_csv(
        output / "v4_6_minimal_download_recommendations.tsv",
        sep="\t",
        index=False,
    )
    (output / "v4_6_task_matched_denominator_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_report(output, source_decisions, file_candidates, decision)
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "task_matched_perturbation_denominator_discovery",
                "output_dir": str(output),
                "network_probe": config.network_probe,
                "timeout_seconds": config.timeout_seconds,
                "max_auto_download_bytes": config.max_auto_download_bytes,
                "min_ready_positives": config.min_ready_positives,
                "min_ready_nonhits": config.min_ready_nonhits,
                "no_training": True,
                "no_tuning": True,
                "no_performance_claim": True,
            },
            input_paths=[],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    _freeze_output_manifest(output)
    return decision
