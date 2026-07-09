from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


UCSC_MPRAVARDB_BB_URL = "https://hgdownload.soe.ucsc.edu/gbdb/hg38/mpra/mpravardb/mpravardb.bb"
UCSC_BIGBEDTOBED_URL = "https://hgdownload.soe.ucsc.edu/admin/exe/linux.x86_64/bigBedToBed"
UCSC_SCHEMA_URL = (
    "https://genome.soe.ucsc.edu/cgi-bin/hgTables?"
    "db=hg38&hgta_doSchema=describe+table+schema&hgta_group=regulation&"
    "hgta_table=mpraVarDb&hgta_track=mpraVarDb"
)

BED_COLUMNS = [
    "chrom",
    "chrom_start",
    "chrom_end",
    "name",
    "score",
    "strand",
    "thick_start",
    "thick_end",
    "item_rgb",
    "ref",
    "alt",
    "rsid",
    "disease_or_trait",
    "cell_line",
    "experiment_description",
    "log2fc",
    "p_value",
    "fdr",
    "publication",
    "display_log2fc",
    "display_p_value",
    "display_fdr",
]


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
class V43MpraDenominatorConfig:
    output_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/"
        "v4_3_mpra_variant_effect_denominator_rescue_20260629"
    )
    raw_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/raw/variant_effect/mpra/ucsc_mpravardb/hg38"
    )
    tool_path: Path = Path("/mnt/d/3D_RPFM/storage/tools/ucsc/bigBedToBed")
    mpravardb_bigbed_url: str = UCSC_MPRAVARDB_BB_URL
    bigbedtobed_url: str = UCSC_BIGBEDTOBED_URL
    schema_url: str = UCSC_SCHEMA_URL
    random_seed: int = 20260629
    user_agent: str = "3D-RPFM-V4.3-MPRA-denominator-rescue/1.0"
    timeout_seconds: int = 90
    retries: int = 2
    chunk_size: int = 1024 * 1024
    max_auto_download_bytes: int = 100_000_000
    fdr_positive_threshold: float = 0.05
    nominal_p_threshold: float = 0.05


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _head(url: str, config: V43MpraDenominatorConfig) -> dict[str, Any]:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": config.user_agent})
    try:
        with urllib.request.urlopen(request, timeout=config.timeout_seconds) as response:
            length = response.headers.get("content-length")
            return {
                "url": url,
                "http_status": int(response.status),
                "content_length_bytes": int(length) if length and length.isdigit() else None,
                "probe_status": "HEAD_OK",
                "probe_error": "",
            }
    except Exception as exc:  # noqa: BLE001 - dry-run/provenance records all failures.
        return {
            "url": url,
            "http_status": None,
            "content_length_bytes": None,
            "probe_status": "HEAD_FAILED",
            "probe_error": repr(exc),
        }


def _download_file(
    url: str,
    target: Path,
    *,
    config: V43MpraDenominatorConfig,
    executable: bool = False,
) -> dict[str, Any]:
    probe = _head(url, config)
    expected = probe.get("content_length_bytes")
    if expected is not None and int(expected) > config.max_auto_download_bytes:
        return {
            **probe,
            "local_path": str(target),
            "download_status": "SKIPPED_EXCEEDS_GUARDRAIL",
            "download_error": "",
            "observed_bytes": target.stat().st_size if target.exists() else None,
            "sha256": _sha256(target) if target.exists() else "",
        }
    if target.exists() and expected is not None and target.stat().st_size == int(expected):
        if executable:
            target.chmod(target.stat().st_mode | stat.S_IXUSR)
        return {
            **probe,
            "local_path": str(target),
            "download_status": "ALREADY_PRESENT",
            "download_error": "",
            "observed_bytes": target.stat().st_size,
            "sha256": _sha256(target),
        }
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        partial.unlink()
    error = ""
    for attempt in range(max(1, config.retries + 1)):
        request = urllib.request.Request(url, headers={"User-Agent": config.user_agent})
        try:
            with urllib.request.urlopen(request, timeout=config.timeout_seconds) as response:
                with partial.open("wb") as handle:
                    shutil.copyfileobj(response, handle, length=config.chunk_size)
            os.replace(partial, target)
            if executable:
                target.chmod(target.stat().st_mode | stat.S_IXUSR)
            return {
                **probe,
                "local_path": str(target),
                "download_status": "DOWNLOADED",
                "download_error": "",
                "observed_bytes": target.stat().st_size,
                "sha256": _sha256(target),
            }
        except Exception as exc:  # noqa: BLE001 - downloader records network failures.
            error = repr(exc)
            if partial.exists():
                partial.unlink()
            if attempt < config.retries:
                time.sleep(0.5 * (attempt + 1))
                continue
    return {
        **probe,
        "local_path": str(target),
        "download_status": "DOWNLOAD_FAILED",
        "download_error": error,
        "observed_bytes": target.stat().st_size if target.exists() else None,
        "sha256": _sha256(target) if target.exists() else "",
    }


def _run_bigbed_to_bed(tool: Path, bigbed: Path, bed_output: Path) -> dict[str, Any]:
    bed_output.parent.mkdir(parents=True, exist_ok=True)
    temporary = bed_output.with_name(bed_output.name + ".partial")
    if temporary.exists():
        temporary.unlink()
    completed = subprocess.run(
        [str(tool), str(bigbed), str(temporary)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode == 0:
        os.replace(temporary, bed_output)
    elif temporary.exists():
        temporary.unlink()
    return {
        "conversion_status": "CONVERTED" if completed.returncode == 0 else "CONVERSION_FAILED",
        "returncode": int(completed.returncode),
        "stdout": completed.stdout[-2000:],
        "stderr": completed.stderr[-2000:],
        "bed_path": str(bed_output),
        "bed_bytes": bed_output.stat().st_size if bed_output.exists() else 0,
    }


def _read_mpravardb_bed(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        sep="\t",
        names=BED_COLUMNS,
        header=None,
        dtype=str,
        keep_default_na=False,
    )
    for column in ["chrom_start", "chrom_end", "score", "thick_start", "thick_end"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    for column in ["log2fc", "p_value", "fdr", "display_log2fc", "display_p_value", "display_fdr"]:
        frame[column] = pd.to_numeric(
            frame[column].replace({"NA": pd.NA, "nan": pd.NA, "": pd.NA}),
            errors="coerce",
        )
    frame["coordinate_build"] = "GRCh38/hg38"
    frame["pos_1based"] = frame["chrom_start"].astype("Int64") + 1
    frame["is_snv_interval"] = (frame["chrom_end"] - frame["chrom_start"]) == 1
    frame["is_single_alt"] = ~frame["alt"].astype(str).str.contains(",", regex=False)
    frame["allele_mapping_status"] = "single_alt"
    frame.loc[~frame["is_single_alt"], "allele_mapping_status"] = "multi_alt_not_split"
    frame.loc[frame["ref"].eq("") | frame["alt"].eq(""), "allele_mapping_status"] = (
        "missing_allele"
    )
    single = frame["allele_mapping_status"].eq("single_alt")
    frame["variant_id_grch38"] = ""
    frame.loc[single, "variant_id_grch38"] = (
        frame.loc[single, "chrom"].astype(str)
        + ":"
        + frame.loc[single, "pos_1based"].astype(str)
        + ":"
        + frame.loc[single, "ref"].astype(str)
        + ":"
        + frame.loc[single, "alt"].astype(str)
    )
    return frame


def _classify_variant_effect(
    frame: pd.DataFrame,
    *,
    config: V43MpraDenominatorConfig,
) -> pd.DataFrame:
    result = frame.copy()
    fdr = result["fdr"]
    p_value = result["p_value"]
    has_fdr = fdr.notna()
    has_p = p_value.notna()
    result["variant_effect_status"] = "unusable_no_pvalue"
    result.loc[has_fdr & (fdr < config.fdr_positive_threshold), "variant_effect_status"] = (
        "positive_fdr"
    )
    result.loc[
        (result["variant_effect_status"] != "positive_fdr")
        & has_p
        & (p_value < config.nominal_p_threshold),
        "variant_effect_status",
    ] = "nominal_only_ambiguous"
    result.loc[
        (result["variant_effect_status"] != "positive_fdr")
        & has_p
        & (p_value >= config.nominal_p_threshold),
        "variant_effect_status",
    ] = "assayed_nonhit"
    result["label_status"] = result["variant_effect_status"].map(
        {
            "positive_fdr": "positive",
            "assayed_nonhit": "assayed_nonhit",
            "nominal_only_ambiguous": "ambiguous",
            "unusable_no_pvalue": "unusable",
        }
    )
    result["evidence_level"] = "variant_regulatory_effect"
    result["heldout_status"] = "untouched"
    result["has_gene_label"] = False
    result["gene_id"] = ""
    result["gene_symbol"] = ""
    result["reason_codes"] = ""
    result.loc[result["label_status"].eq("ambiguous"), "reason_codes"] = (
        "nominal_p_without_fdr_significance"
    )
    result.loc[result["label_status"].eq("unusable"), "reason_codes"] = "missing_p_value"
    result.loc[
        result["allele_mapping_status"].ne("single_alt"), "reason_codes"
    ] = result.loc[
        result["allele_mapping_status"].ne("single_alt"), "reason_codes"
    ].where(
        result.loc[result["allele_mapping_status"].ne("single_alt"), "reason_codes"].eq(""),
        result.loc[result["allele_mapping_status"].ne("single_alt"), "reason_codes"] + ";",
    ) + result.loc[result["allele_mapping_status"].ne("single_alt"), "allele_mapping_status"]
    return result


def _summary_table(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    return (
        frame.groupby(group_cols, dropna=False)
        .agg(
            record_count=("name", "size"),
            unique_variant_id_count=("variant_id_grch38", lambda x: int((x != "").sum())),
            positive_count=("label_status", lambda x: int((x == "positive").sum())),
            assayed_nonhit_count=("label_status", lambda x: int((x == "assayed_nonhit").sum())),
            ambiguous_count=("label_status", lambda x: int((x == "ambiguous").sum())),
            unusable_count=("label_status", lambda x: int((x == "unusable").sum())),
            single_alt_fraction=("allele_mapping_status", lambda x: float((x == "single_alt").mean())),
        )
        .reset_index()
    )


def _freeze_output_manifest(output: Path, schema_version: str) -> None:
    freeze_path = output / "v4_3_freeze_manifest.json"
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


def run_v4_3_mpra_variant_effect_denominator_rescue(
    config: V43MpraDenominatorConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = _path(config.output_dir)
    raw_dir = _path(config.raw_dir)
    tool_path = _path(config.tool_path)
    if output is None or raw_dir is None or tool_path is None:
        raise ValueError("output_dir, raw_dir, and tool_path cannot be None")
    output.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    (output / "scripts").mkdir(exist_ok=True)

    bigbed_path = raw_dir / "mpravardb.hg38.bb"
    bed_path = raw_dir / "mpravardb.hg38.bed"
    bigbed_status = _download_file(config.mpravardb_bigbed_url, bigbed_path, config=config)
    tool_status = _download_file(
        config.bigbedtobed_url,
        tool_path,
        config=config,
        executable=True,
    )
    resource_manifest = pd.DataFrame(
        [
            {
                "resource_id": "ucsc_mpravardb_hg38_bigbed",
                "source": "UCSC Genome Browser",
                "url": config.mpravardb_bigbed_url,
                "schema_url": config.schema_url,
                "role": "variant_level_regulatory_effect_denominator",
                **bigbed_status,
            },
            {
                "resource_id": "ucsc_bigBedToBed_linux_x86_64",
                "source": "UCSC Genome Browser utilities",
                "url": config.bigbedtobed_url,
                "schema_url": "",
                "role": "conversion_utility",
                **tool_status,
            },
        ]
    )
    resource_manifest.to_csv(output / "v4_3_resource_manifest.tsv", sep="\t", index=False)
    if bigbed_status["download_status"] not in {"DOWNLOADED", "ALREADY_PRESENT"}:
        raise RuntimeError("MPRAVarDB bigBed was not available for conversion")
    if tool_status["download_status"] not in {"DOWNLOADED", "ALREADY_PRESENT"}:
        raise RuntimeError("bigBedToBed utility was not available for conversion")

    conversion = _run_bigbed_to_bed(tool_path, bigbed_path, bed_path)
    (output / "v4_3_conversion_status.json").write_text(
        json.dumps(conversion, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if conversion["conversion_status"] != "CONVERTED":
        raise RuntimeError("bigBedToBed conversion failed: " + conversion.get("stderr", ""))

    raw = _read_mpravardb_bed(bed_path)
    registry = _classify_variant_effect(raw, config=config)
    registry.to_parquet(output / "v4_3_mpravardb_variant_effect_registry.parquet", index=False)
    registry.head(1000).to_csv(
        output / "v4_3_mpravardb_variant_effect_registry_preview.tsv",
        sep="\t",
        index=False,
    )

    context_summary = _summary_table(registry, ["cell_line"])
    context_summary.to_csv(output / "v4_3_context_denominator_summary.tsv", sep="\t", index=False)
    study_summary = _summary_table(registry, ["publication"])
    study_summary.to_csv(output / "v4_3_publication_denominator_summary.tsv", sep="\t", index=False)
    status_summary = _summary_table(registry, ["variant_effect_status", "label_status"])
    status_summary.to_csv(output / "v4_3_label_status_summary.tsv", sep="\t", index=False)

    total_records = int(len(registry))
    unique_variants = int(registry.loc[registry["variant_id_grch38"].ne(""), "variant_id_grch38"].nunique())
    positives = int((registry["label_status"] == "positive").sum())
    nonhits = int((registry["label_status"] == "assayed_nonhit").sum())
    ambiguous = int((registry["label_status"] == "ambiguous").sum())
    unusable = int((registry["label_status"] == "unusable").sum())
    gene_level_ready = False
    decision = {
        "schema_version": "4.3.0",
        "overall_decision": "VARIANT_EFFECT_DENOMINATOR_RESCUED_GENE_LEVEL_STILL_BLOCKED",
        "variant_level_denominator_status": "PASS",
        "gene_level_denominator_status": "FAIL_NO_TARGET_GENE_LABELS",
        "performance_claim_allowed": False,
        "records": total_records,
        "unique_single_alt_variant_ids": unique_variants,
        "positive_fdr_records": positives,
        "assayed_nonhit_records": nonhits,
        "ambiguous_records": ambiguous,
        "unusable_records": unusable,
        "gene_level_ready": gene_level_ready,
        "allowed_next_use": [
            "variant-level regulatory-effect support annotation",
            "variant-effect denominator audit",
            "overlap with GWAS/credible-set variants",
        ],
        "forbidden_next_use": [
            "gene-level assayed nonhit benchmark without target-gene labels",
            "GWAS performance claim",
            "ABC/rE2G residual performance claim",
        ],
    }
    (output / "v4_3_mpra_denominator_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report = f"""# 3D-RPFM V4.3 MPRA / variant-effect denominator rescue

This run uses the UCSC hg38 `mpraVarDb` bigBed as an auditable processed
variant-level MPRA denominator.

## Source

- UCSC bigBed: {config.mpravardb_bigbed_url}
- UCSC schema page: {config.schema_url}
- Conversion utility: {config.bigbedtobed_url}

## Denominator status

- Total MPRA records: {total_records}
- Unique single-alt GRCh38 variant IDs: {unique_variants}
- FDR-positive regulatory-effect records: {positives}
- Assayed non-hit records: {nonhits}
- Nominal-only ambiguous records: {ambiguous}
- Unusable no-p-value records: {unusable}

## Decision

`{decision["overall_decision"]}`

V4.3 rescues a variant-level regulatory-effect denominator. It still does not
provide target-gene labels, therefore it cannot by itself create a gene-level
assayed non-hit denominator or a 3D-RPFM performance benchmark.
"""
    (output / "v4_3_mpra_denominator_rescue_report.md").write_text(report, encoding="utf-8")
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": "4.3.0",
                "analysis": "mpra_variant_effect_denominator_rescue",
                "mpravardb_bigbed_url": config.mpravardb_bigbed_url,
                "bigbedtobed_url": config.bigbedtobed_url,
                "schema_url": config.schema_url,
                "output_dir": str(output),
                "raw_dir": str(raw_dir),
            },
            input_paths=[],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    _freeze_output_manifest(output, "4.3.0")
    return decision
