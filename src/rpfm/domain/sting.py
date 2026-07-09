from __future__ import annotations

import gzip
import hashlib
import html.parser
import json
import math
import re
import shutil
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

from rpfm.errors import SchemaError
from rpfm.learning.crispr import (
    _liftover_factory,
    gencode_gene_map,
    hgnc_previous_symbol_map,
)


SCHEMA_VERSION = "2.0.0"
DEFAULT_GEO_URL = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE171452"
DEFAULT_SUPPLEMENT_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE171nnn/GSE171452/suppl/"
)
DEFAULT_PMC_ARTICLE_URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC10518238/"
DEFAULT_PMC_SUPPLEMENT_BASE_URL = "https://pmc.ncbi.nlm.nih.gov/articles/instance/10518238/bin/"
DEFAULT_PUBLICATION = "Morris et al. Science 2023 STING-seq/beeSTING-seq"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v2_sting_benchmark_20260625"
)
DEFAULT_NASSER_ABC_MANIFEST = Path(
    "/mnt/d/3D_RPFM/storage/raw/regulatory/nasser_2021/ABC-Output/download_manifest.json"
)
DEFAULT_STING_ABC_BIOSAMPLES = (
    "K562-Roadmap",
    "erythroblast-Corces2016",
    "megakaryocyte-erythroid_progenitor-Corces2016",
)
DEFAULT_SMALL_DOWNLOAD_LIMIT_BYTES = 50 * 1024 * 1024
RAW_TAR_NAME = "GSE171452_RAW.tar"
PMC_SUPPLEMENT_TABLES = [
    {
        "resource_id": "NIHMS1931649_supplementary_table_1",
        "resource_name": "NIHMS1931649-supplement-Supplementary_table_1.xlsx",
        "file_size": 16_604_439,
        "notes": "Official PMC/Science supplementary table with GWAS variant and targeting metadata.",
        "contains_positive_labels": "false",
        "contains_assayed_nonhits": "false",
        "contains_variant_mapping": "true",
        "contains_cCRE_mapping": "true",
        "contains_gene_ids": "unknown",
    },
    {
        "resource_id": "NIHMS1931649_supplementary_table_2",
        "resource_name": "NIHMS1931649-supplement-Supplementary_table_2.xlsx",
        "file_size": 23_768,
        "notes": "Official PMC/Science supplementary table with CRISPRi system validation.",
        "contains_positive_labels": "false",
        "contains_assayed_nonhits": "false",
        "contains_variant_mapping": "false",
        "contains_cCRE_mapping": "false",
        "contains_gene_ids": "unknown",
    },
    {
        "resource_id": "NIHMS1931649_supplementary_table_3",
        "resource_name": "NIHMS1931649-supplement-Supplementary_table_3.xlsx",
        "file_size": 10_699_398,
        "notes": (
            "Official PMC/Science supplementary table with processed STING-seq "
            "cis-regulatory element results and beeSTING grouped SNP-targeting results."
        ),
        "contains_positive_labels": "true",
        "contains_assayed_nonhits": "true",
        "contains_variant_mapping": "true",
        "contains_cCRE_mapping": "true",
        "contains_gene_ids": "true",
    },
    {
        "resource_id": "NIHMS1931649_supplementary_table_4",
        "resource_name": "NIHMS1931649-supplement-Supplementary_table_4.xlsx",
        "file_size": 11_069_237,
        "notes": "Official PMC/Science supplementary table with trans-network analyses.",
        "contains_positive_labels": "unknown",
        "contains_assayed_nonhits": "unknown",
        "contains_variant_mapping": "true",
        "contains_cCRE_mapping": "true",
        "contains_gene_ids": "true",
    },
]
_PMC_POW_COOKIE_CACHE: str | None = None

LABEL_COLUMNS = [
    "dataset",
    "subdataset",
    "query_id",
    "query_type",
    "chr",
    "start",
    "end",
    "variant_id",
    "rsid",
    "ref",
    "alt",
    "cCRE_id",
    "locus_id",
    "signal_id",
    "genome_build",
    "cell_context",
    "perturbation_unit",
    "readout_type",
    "candidate_gene_symbol",
    "candidate_gene_ensembl",
    "candidate_gene_tss_chr",
    "candidate_gene_tss",
    "distance_to_tss",
    "label_status",
    "effect_direction",
    "effect_size",
    "p_value",
    "fdr",
    "assayed_status",
    "evidence_level",
    "usable_for_ranking",
    "usable_for_abstention",
    "usable_for_calibration",
    "heldout_status",
    "notes",
]

ALLOWED_VALUES = {
    "query_type": {"cCRE", "variant", "locus", "signal", "ambiguous"},
    "perturbation_unit": {
        "CRISPRi_cCRE",
        "CRISPRi_variant_region",
        "base_editing_variant",
        "guide_region",
        "unknown",
    },
    "readout_type": {
        "scRNA",
        "CITE_seq",
        "protein",
        "targeted_expression",
        "bulk_expression",
        "unknown",
    },
    "label_status": {
        "positive",
        "assayed_nonhit",
        "masked_unassayed",
        "ambiguous",
        "unusable",
    },
    "assayed_status": {"assayed", "unassayed", "unknown"},
    "evidence_level": {
        "element_gene",
        "variant_gene",
        "locus_gene",
        "signal_gene",
        "unknown",
    },
    "heldout_status": {"untouched", "exposed", "train", "calibration", "unusable"},
}

MANIFEST_COLUMNS = [
    "resource_id",
    "resource_name",
    "source_url_or_local_path",
    "source_type",
    "publication",
    "download_status",
    "file_format",
    "file_size",
    "genome_build",
    "cell_context",
    "perturbation_unit",
    "readout_type",
    "contains_positive_labels",
    "contains_assayed_nonhits",
    "contains_variant_mapping",
    "contains_cCRE_mapping",
    "contains_gene_ids",
    "license_or_access_note",
    "md5_or_sha256",
    "notes",
]

QUERY_COLUMNS = [
    "dataset",
    "subdataset",
    "query_id",
    "query_type",
    "chr",
    "start",
    "end",
    "variant_id",
    "rsid",
    "cCRE_id",
    "locus_id",
    "signal_id",
    "genome_build",
    "cell_context",
    "perturbation_unit",
    "readout_type",
    "heldout_status",
    "liftover_status",
    "notes",
]

CANDIDATE_COLUMNS = [
    "dataset",
    "subdataset",
    "query_id",
    "candidate_window_bp",
    "candidate_gene_ensembl",
    "candidate_gene_symbol",
    "candidate_gene_tss_chr",
    "candidate_gene_tss",
    "distance_to_tss",
    "abs_distance_to_tss",
    "candidate_rank_by_distance",
    "label_status",
    "assayed_status",
    "candidate_tier",
    "tier_reason",
    "usable_for_ranking",
    "usable_for_abstention",
    "usable_for_calibration",
    "heldout_status",
    "notes",
]

BASELINE_COLUMNS = [
    "dataset",
    "subdataset",
    "query_id",
    "candidate_window_bp",
    "candidate_gene_ensembl",
    "nearest_tss",
    "inverse_distance",
    "promoter_overlap",
    "ABC",
    "PCHiC",
    "cS2G",
    "L2G",
    "PIP_x_ABC",
    "PIP_x_cS2G",
    "PIP_x_L2G",
    "TGFM",
    "cTWAS",
    "baseline_availability_notes",
]


@dataclass(frozen=True)
class StingPaths:
    output_dir: Path

    @property
    def downloads(self) -> Path:
        return self.output_dir / "downloads"

    @property
    def logs(self) -> Path:
        return self.output_dir / "logs"

    @property
    def qc(self) -> Path:
        return self.output_dir / "qc"

    @property
    def scripts(self) -> Path:
        return self.output_dir / "scripts"


class _HrefParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for name, value in attrs:
            if name.lower() == "href" and value:
                self.hrefs.append(value)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def now_utc() -> str:
    return datetime.now(UTC).isoformat()


def ensure_layout(output_dir: str | Path) -> StingPaths:
    paths = StingPaths(Path(output_dir))
    for path in (paths.output_dir, paths.downloads, paths.logs, paths.qc, paths.scripts):
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _empty_frame(columns: Iterable[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


def empty_label_registry() -> pd.DataFrame:
    frame = _empty_frame(LABEL_COLUMNS)
    for col in ("usable_for_ranking", "usable_for_abstention", "usable_for_calibration"):
        frame[col] = frame[col].astype("boolean")
    return frame


def validate_label_registry(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame.copy()
    for column in LABEL_COLUMNS:
        if column not in values.columns:
            values[column] = pd.NA
    values = values.loc[:, LABEL_COLUMNS]
    for column, allowed in ALLOWED_VALUES.items():
        invalid = values[column].dropna().astype(str)
        invalid = sorted(set(invalid).difference(allowed))
        if invalid:
            raise SchemaError(f"STING label registry has invalid {column}: {invalid[:5]}")
    for column in ("usable_for_ranking", "usable_for_abstention", "usable_for_calibration"):
        if len(values):
            values[column] = values[column].map(_to_bool_or_na).astype("boolean")
        else:
            values[column] = values[column].astype("boolean")
    return values


def _to_bool_or_na(value: object) -> bool | pd.NA:
    if pd.isna(value):
        return pd.NA
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return pd.NA


def _infer_format(name: str) -> str:
    lower = name.lower()
    for suffix in (".txt.gz", ".tsv.gz", ".csv.gz", ".tar", ".xlsx", ".tsv", ".csv", ".txt"):
        if lower.endswith(suffix):
            return suffix.lstrip(".")
    return Path(name).suffix.lstrip(".") or "unknown"


def _size_to_bytes(value: str) -> int | None:
    match = re.match(r"^\s*([0-9.]+)\s*([KMGTP]?)\s*$", value, flags=re.I)
    if not match:
        return None
    number = float(match.group(1))
    unit = match.group(2).upper()
    multiplier = {
        "": 1,
        "K": 1024,
        "M": 1024**2,
        "G": 1024**3,
        "T": 1024**4,
        "P": 1024**5,
    }[unit]
    return int(number * multiplier)


def fetch_supplement_index(supplement_url: str = DEFAULT_SUPPLEMENT_URL) -> list[dict[str, Any]]:
    with urllib.request.urlopen(supplement_url, timeout=60) as response:
        html = response.read().decode("utf-8", errors="replace")
    parser = _HrefParser()
    parser.feed(html)
    rows: list[dict[str, Any]] = []
    for href in parser.hrefs:
        if (
            href.endswith("/")
            or href.startswith("/")
            or href.startswith("http://")
            or href.startswith("https://")
        ):
            continue
        pattern = re.escape(href) + r"</a>\s+([0-9:-]+\s+[0-9:]+)\s+([0-9.]+[KMGTP]?)"
        match = re.search(pattern, html)
        size = _size_to_bytes(match.group(2)) if match else None
        rows.append(
            {
                "name": href,
                "url": supplement_url.rstrip("/") + "/" + href,
                "size_bytes": size,
            }
        )
    return rows


def build_resource_manifest(
    *,
    supplement_url: str = DEFAULT_SUPPLEMENT_URL,
    geo_url: str = DEFAULT_GEO_URL,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = [
        {
            "resource_id": "GSE171452_GEO_PAGE",
            "resource_name": "GEO GSE171452 study page",
            "source_url_or_local_path": geo_url,
            "source_type": "GEO_record",
            "publication": DEFAULT_PUBLICATION,
            "download_status": "not_downloaded_reference_url",
            "file_format": "html",
            "file_size": pd.NA,
            "genome_build": "unknown",
            "cell_context": "erythroid_progenitor_or_K562_related",
            "perturbation_unit": "mixed_STING_beeSTING",
            "readout_type": "scRNA_or_CITE_seq",
            "contains_positive_labels": "unknown",
            "contains_assayed_nonhits": "unknown",
            "contains_variant_mapping": "unknown",
            "contains_cCRE_mapping": "unknown",
            "contains_gene_ids": "unknown",
            "license_or_access_note": "public GEO record",
            "md5_or_sha256": pd.NA,
            "notes": "Seed source for STING-seq/beeSTING-seq discovery.",
        }
    ]
    for item in fetch_supplement_index(supplement_url):
        name = str(item["name"])
        is_raw = name == RAW_TAR_NAME
        records.append(
            {
                "resource_id": Path(name).name.replace(".", "_").replace("-", "_"),
                "resource_name": name,
                "source_url_or_local_path": item["url"],
                "source_type": "GEO_supplementary_file",
                "publication": DEFAULT_PUBLICATION,
                "download_status": (
                    "manual_only_large_raw_not_downloaded" if is_raw else "pending_download"
                ),
                "file_format": _infer_format(name),
                "file_size": item["size_bytes"],
                "genome_build": "unknown",
                "cell_context": "erythroid_progenitor_or_K562_related",
                "perturbation_unit": (
                    "base_editing_variant" if "BeeSTING" in name else "CRISPRi_cCRE"
                ),
                "readout_type": "unknown",
                "contains_positive_labels": "unknown",
                "contains_assayed_nonhits": "unknown",
                "contains_variant_mapping": str("BeeSTING" in name),
                "contains_cCRE_mapping": str(("GDO" in name) or ("barcode" in name.lower())),
                "contains_gene_ids": "unknown",
                "license_or_access_note": "public GEO supplementary file",
                "md5_or_sha256": pd.NA,
                "notes": (
                    "Skipped by policy because this is a large raw archive."
                    if is_raw
                    else "Small GEO supplementary/metadata candidate."
                ),
            }
        )
    for table in PMC_SUPPLEMENT_TABLES:
        records.append(
            {
                "resource_id": table["resource_id"],
                "resource_name": table["resource_name"],
                "source_url_or_local_path": DEFAULT_PMC_SUPPLEMENT_BASE_URL
                + table["resource_name"],
                "source_type": "PMC_supplementary_file",
                "publication": DEFAULT_PUBLICATION,
                "download_status": "pending_download",
                "file_format": "xlsx",
                "file_size": table["file_size"],
                "genome_build": "mixed_hg19_results_and_annotations",
                "cell_context": "K562_or_erythroid_progenitor",
                "perturbation_unit": "mixed_STING_beeSTING",
                "readout_type": "scRNA_or_CITE_seq",
                "contains_positive_labels": table["contains_positive_labels"],
                "contains_assayed_nonhits": table["contains_assayed_nonhits"],
                "contains_variant_mapping": table["contains_variant_mapping"],
                "contains_cCRE_mapping": table["contains_cCRE_mapping"],
                "contains_gene_ids": table["contains_gene_ids"],
                "license_or_access_note": "public PMC supplementary file; CloudPMC POW gate may be required",
                "md5_or_sha256": pd.NA,
                "notes": table["notes"],
            }
        )
    return pd.DataFrame(records, columns=MANIFEST_COLUMNS)


def _download_http_bytes(url: str) -> tuple[bytes, str]:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read(), str(response.headers.get("Content-Type", ""))


def _download_http_bytes_with_cookie(url: str, cookie: str) -> tuple[bytes, str]:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Cookie": cookie},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read(), str(response.headers.get("Content-Type", ""))


def _pmc_pow_cookie(html_text: str) -> str | None:
    challenge_match = re.search(r'POW_CHALLENGE\s*=\s*"([^"]+)"', html_text)
    difficulty_match = re.search(r'POW_DIFFICULTY\s*=\s*"(\d+)"', html_text)
    if challenge_match is None:
        return None
    challenge = challenge_match.group(1)
    difficulty = int(difficulty_match.group(1)) if difficulty_match else 4
    prefix = "0" * difficulty
    nonce = 0
    while True:
        digest = hashlib.sha256(f"{challenge}{nonce}".encode()).hexdigest()
        if digest.startswith(prefix):
            return f"cloudpmc-viewer-pow={challenge},{nonce}"
        nonce += 1


def _seed_pmc_pow_cookie() -> str | None:
    global _PMC_POW_COOKIE_CACHE  # noqa: PLW0603
    if _PMC_POW_COOKIE_CACHE is not None:
        return _PMC_POW_COOKIE_CACHE
    seed_url = DEFAULT_PMC_SUPPLEMENT_BASE_URL + PMC_SUPPLEMENT_TABLES[0]["resource_name"]
    data, _content_type = _download_http_bytes(seed_url)
    cookie = _pmc_pow_cookie(data.decode("utf-8", errors="replace"))
    _PMC_POW_COOKIE_CACHE = cookie
    return cookie


def _download_pmc_supplement_bytes(url: str) -> tuple[bytes, str]:
    global _PMC_POW_COOKIE_CACHE  # noqa: PLW0603
    if _PMC_POW_COOKIE_CACHE is not None:
        data, content_type = _download_http_bytes_with_cookie(url, _PMC_POW_COOKIE_CACHE)
        if data.startswith(b"PK\x03\x04"):
            return data, content_type
    data, content_type = _download_http_bytes(url)
    if data.startswith(b"PK\x03\x04"):
        return data, content_type
    text = data.decode("utf-8", errors="replace")
    cookie = _pmc_pow_cookie(text) or _seed_pmc_pow_cookie()
    if cookie is None:
        return data, content_type
    _PMC_POW_COOKIE_CACHE = cookie
    data, content_type = _download_http_bytes_with_cookie(url, cookie)
    if data.startswith(b"PK\x03\x04"):
        return data, content_type
    seed_cookie = _seed_pmc_pow_cookie()
    if seed_cookie and seed_cookie != cookie:
        data, content_type = _download_http_bytes_with_cookie(url, seed_cookie)
    return data, content_type


def _download_resource_to_path(url: str, destination: Path, *, source_type: str) -> None:
    if source_type == "PMC_supplementary_file":
        data, _content_type = _download_pmc_supplement_bytes(url)
        if not data.startswith(b"PK\x03\x04"):
            raise RuntimeError("PMC supplementary download did not return an xlsx payload")
        destination.write_bytes(data)
    else:
        urllib.request.urlretrieve(url, destination)


def download_manifest_small_files(
    manifest: pd.DataFrame,
    output_dir: str | Path,
    *,
    max_bytes: int = DEFAULT_SMALL_DOWNLOAD_LIMIT_BYTES,
) -> pd.DataFrame:
    paths = ensure_layout(output_dir)
    values = manifest.copy()
    for index, row in values.iterrows():
        status = str(row.download_status)
        url = str(row.source_url_or_local_path)
        size = row.file_size
        if status.startswith("manual_only") or not url.startswith("http"):
            continue
        if row.source_type not in {"GEO_supplementary_file", "PMC_supplementary_file"}:
            continue
        if pd.notna(size) and int(size) > max_bytes:
            values.at[index, "download_status"] = "skipped_exceeds_small_download_limit"
            values.at[index, "notes"] = f"{row.notes} Exceeds max_bytes={max_bytes}."
            continue
        destination = paths.downloads / str(row.resource_name)
        try:
            _download_resource_to_path(
                url,
                destination,
                source_type=str(row.source_type),
            )
        except Exception as exc:  # pragma: no cover - network-specific
            values.at[index, "download_status"] = "download_failed"
            values.at[index, "notes"] = f"{row.notes} Download failed: {exc!r}"
            continue
        values.at[index, "download_status"] = "downloaded"
        values.at[index, "source_url_or_local_path"] = str(destination)
        values.at[index, "file_size"] = destination.stat().st_size
        values.at[index, "md5_or_sha256"] = "sha256:" + sha256(destination)
    return values.loc[:, MANIFEST_COLUMNS]


def write_data_manifest(frame: pd.DataFrame, output_dir: str | Path) -> None:
    paths = ensure_layout(output_dir)
    frame.loc[:, MANIFEST_COLUMNS].to_csv(
        paths.output_dir / "data_manifest.tsv", sep="\t", index=False
    )


def default_label_files_from_manifest(manifest: pd.DataFrame) -> list[Path]:
    if manifest.empty:
        return []
    labels = manifest.loc[
        manifest.download_status.astype(str).eq("downloaded")
        & manifest.contains_positive_labels.astype(str).str.lower().eq("true")
        & manifest.contains_assayed_nonhits.astype(str).str.lower().eq("true")
    ].copy()
    return [
        Path(path)
        for path in labels.source_url_or_local_path.astype(str)
        if path and Path(path).exists()
    ]


def _read_table(path: Path) -> pd.DataFrame:
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".gz"):
        opener = gzip.open
        inner_name = path.name[:-3]
        sep = "\t" if inner_name.endswith((".txt", ".tsv")) else ","
        with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
            return pd.read_csv(handle, sep=sep, dtype=str)
    if path.suffix.lower() in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t", dtype=str)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype=str)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, dtype=str)
    raise SchemaError(f"unsupported STING label table format: {path}")


def _first_existing(frame: pd.DataFrame, names: Iterable[str]) -> pd.Series:
    for name in names:
        if name in frame.columns:
            return frame[name]
    return pd.Series([pd.NA] * len(frame), index=frame.index)


def _infer_label_status(frame: pd.DataFrame) -> pd.Series:
    if "label_status" in frame.columns:
        return frame.label_status
    explicit = _first_existing(frame, ["label", "hit", "is_hit", "significant", "positive"])
    result = pd.Series(["ambiguous"] * len(frame), index=frame.index, dtype=object)
    text = explicit.astype(str).str.lower()
    result[text.isin({"1", "true", "yes", "positive", "hit", "significant"})] = "positive"
    result[text.isin({"0", "false", "no", "nonhit", "non-hit", "negative"})] = "assayed_nonhit"
    fdr = pd.to_numeric(_first_existing(frame, ["fdr", "FDR", "q_value", "qval"]), errors="coerce")
    result[fdr.le(0.05)] = "positive"
    result[fdr.gt(0.05)] = "assayed_nonhit"
    return result


def _parse_hg19_position(value: object) -> tuple[pd._libs.missing.NAType | str, pd._libs.missing.NAType | int]:
    text = "" if pd.isna(value) else str(value)
    match = re.search(r"(?:chr)?([0-9XYM]+|MT):([0-9]+)", text, flags=re.I)
    if not match:
        return pd.NA, pd.NA
    chrom = match.group(1).upper().replace("M", "MT")
    return chrom, int(match.group(2))


def _parse_variant_alleles(value: object) -> tuple[pd._libs.missing.NAType | str, pd._libs.missing.NAType | str]:
    text = "" if pd.isna(value) else str(value)
    match = re.search(r"(?:chr)?[0-9XYM]+:[0-9]+_([^_]+)_([^_]+)", text, flags=re.I)
    if not match:
        return pd.NA, pd.NA
    return match.group(1), match.group(2)


def _label_from_fdr(fdr: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(fdr, errors="coerce")
    labels = pd.Series(["ambiguous"] * len(numeric), index=numeric.index, dtype=object)
    labels.loc[numeric.le(0.05)] = "positive"
    labels.loc[numeric.gt(0.05)] = "assayed_nonhit"
    return labels


def _direction_from_effect(effect: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(effect, errors="coerce")
    direction = pd.Series([pd.NA] * len(numeric), index=numeric.index, dtype=object)
    direction.loc[numeric.gt(0)] = "up"
    direction.loc[numeric.lt(0)] = "down"
    direction.loc[numeric.eq(0)] = "zero"
    return direction


def _build_query_id(prefix: str, *parts: object) -> pd.Series:
    strings = [pd.Series(part).astype(str).str.replace(r"\s+", "_", regex=True) for part in parts]
    result = pd.Series([prefix] * len(strings[0]), index=strings[0].index, dtype=object)
    for series in strings:
        result = result + "::" + series
    return result


def _sting_s3f_registry(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Table S3F", skiprows=2)
    if raw.empty:
        return empty_label_registry()
    parsed = raw["SNP Coordinates (hg19)"].map(_parse_hg19_position)
    chrom = parsed.map(lambda value: value[0])
    pos = parsed.map(lambda value: value[1])
    alleles = raw["SNP"].map(_parse_variant_alleles)
    ref = alleles.map(lambda value: value[0])
    alt = alleles.map(lambda value: value[1])
    fdr = pd.to_numeric(raw["Q-value (1 Mb)"], errors="coerce")
    effect = pd.to_numeric(raw["Log2 fold-change"], errors="coerce")
    tss_distance = pd.to_numeric(raw["TSS Distance"], errors="coerce").astype("Int64")
    tss = pd.Series([pd.NA] * len(raw), index=raw.index, dtype="Int64")
    valid_tss = pd.to_numeric(pos, errors="coerce").notna() & tss_distance.notna()
    tss.loc[valid_tss] = (
        pd.to_numeric(pos.loc[valid_tss], errors="coerce").astype("Int64")
        + tss_distance.loc[valid_tss]
    )
    status = _label_from_fdr(fdr)
    query_id = _build_query_id(
        "Morris2023_STING_TableS3F",
        raw["Library"],
        raw["SNP Coordinates (hg19)"],
        raw["SNP"],
    )
    gene_ids = raw["Ensembl ID"].where(raw["Ensembl ID"].notna(), pd.NA)
    gene_ids = gene_ids.astype("string").str.split(".").str[0]
    frame = pd.DataFrame(
        {
            "dataset": "Morris2023_STING_beeSTING",
            "subdataset": "Table_S3F_STING_cis_regulatory_element_results",
            "query_id": query_id,
            "query_type": "cCRE",
            "chr": chrom,
            "start": pd.to_numeric(pos, errors="coerce").astype("Int64"),
            "end": (pd.to_numeric(pos, errors="coerce") + 1).astype("Int64"),
            "variant_id": raw["SNP"],
            "rsid": raw["SNP"].where(raw["SNP"].astype(str).str.startswith("rs"), pd.NA),
            "ref": ref,
            "alt": alt,
            "cCRE_id": pd.NA,
            "locus_id": raw["Top GWAS fine-mapped"],
            "signal_id": pd.NA,
            "genome_build": "hg19",
            "cell_context": "K562_STING_seq",
            "perturbation_unit": "CRISPRi_cCRE",
            "readout_type": "scRNA",
            "candidate_gene_symbol": raw["HGNC Symbol"].fillna(raw["Gene"]),
            "candidate_gene_ensembl": gene_ids,
            "candidate_gene_tss_chr": chrom,
            "candidate_gene_tss": tss,
            "distance_to_tss": tss_distance,
            "label_status": status,
            "effect_direction": _direction_from_effect(effect),
            "effect_size": effect,
            "p_value": raw["Skew fit p-value"],
            "fdr": fdr,
            "assayed_status": np.where(status.isin(["positive", "assayed_nonhit"]), "assayed", "unknown"),
            "evidence_level": "element_gene",
            "usable_for_ranking": status.isin(["positive", "assayed_nonhit"]),
            "usable_for_abstention": status.isin(["positive", "assayed_nonhit"]),
            "usable_for_calibration": False,
            "heldout_status": "untouched",
            "notes": (
                "Parsed from Morris et al. Supplementary Table S3F. Coordinates are hg19 "
                "targeted GWAS SNP proxies for CRISPRi cCRE perturbations; labels use Q-value (1 Mb)."
            ),
        }
    )
    return validate_label_registry(frame)


def _sting_s3g_registry(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Table S3G", skiprows=2)
    if raw.empty:
        return empty_label_registry()
    parsed = raw["SNP"].map(_parse_hg19_position)
    chrom = parsed.map(lambda value: value[0])
    pos = parsed.map(lambda value: value[1])
    alleles = raw["SNP"].map(_parse_variant_alleles)
    fdr = pd.to_numeric(raw["Q-value (1 Mb)"], errors="coerce")
    effect = pd.to_numeric(raw["Log2 Fold Change"], errors="coerce")
    status = _label_from_fdr(fdr)
    frame = pd.DataFrame(
        {
            "dataset": "Morris2023_STING_beeSTING",
            "subdataset": "Table_S3G_no_biochemical_CRE_hallmark_controls",
            "query_id": _build_query_id("Morris2023_STING_TableS3G", raw["SNP"]),
            "query_type": "variant",
            "chr": chrom,
            "start": pd.to_numeric(pos, errors="coerce").astype("Int64"),
            "end": (pd.to_numeric(pos, errors="coerce") + 1).astype("Int64"),
            "variant_id": raw["SNP"],
            "rsid": pd.NA,
            "ref": alleles.map(lambda value: value[0]),
            "alt": alleles.map(lambda value: value[1]),
            "cCRE_id": pd.NA,
            "locus_id": raw["GWAS"],
            "signal_id": pd.NA,
            "genome_build": "hg19",
            "cell_context": "K562_STING_seq",
            "perturbation_unit": "CRISPRi_variant_region",
            "readout_type": "scRNA",
            "candidate_gene_symbol": raw["Gene"],
            "candidate_gene_ensembl": pd.NA,
            "candidate_gene_tss_chr": pd.NA,
            "candidate_gene_tss": pd.NA,
            "distance_to_tss": pd.NA,
            "label_status": status,
            "effect_direction": _direction_from_effect(effect),
            "effect_size": effect,
            "p_value": raw["Skew test P-value"],
            "fdr": fdr,
            "assayed_status": np.where(status.isin(["positive", "assayed_nonhit"]), "assayed", "unknown"),
            "evidence_level": "variant_gene",
            "usable_for_ranking": status.isin(["positive", "assayed_nonhit"]),
            "usable_for_abstention": status.isin(["positive", "assayed_nonhit"]),
            "usable_for_calibration": False,
            "heldout_status": "untouched",
            "notes": (
                "Parsed from Morris et al. Supplementary Table S3G no-biochemical-CRE "
                "control results; labels use Q-value (1 Mb)."
            ),
        }
    )
    return validate_label_registry(frame)


def _beesting_s3m_registry(path: Path) -> pd.DataFrame:
    guide_map = pd.read_excel(path, sheet_name="Table S3K", skiprows=2)
    grouped = pd.read_excel(path, sheet_name="Table S3M", skiprows=2)
    if grouped.empty:
        return empty_label_registry()
    guide_lookup = guide_map.set_index("gRNA")
    coords: list[object] = []
    variants: list[object] = []
    refs: list[object] = []
    alts: list[object] = []
    coordinate_status: list[str] = []
    for guides in grouped["gRNAs"].astype(str).str.split("__"):
        observed = guide_lookup.loc[[guide for guide in guides if guide in guide_lookup.index]]
        if isinstance(observed, pd.Series):
            observed = observed.to_frame().T
        unique_coords = sorted(set(observed["SNP Coordinates (hg19)"].dropna().astype(str)))
        unique_snps = sorted(set(observed["SNP"].dropna().astype(str)))
        if len(unique_coords) == 1:
            coords.append(unique_coords[0])
            coordinate_status.append("single_variant")
        elif unique_coords:
            coords.append("__".join(unique_coords))
            coordinate_status.append("multiple_variants")
        else:
            coords.append(pd.NA)
            coordinate_status.append("missing_variant")
        variants.append("__".join(unique_snps) if unique_snps else pd.NA)
        refs.append(
            observed["Reference Allele (hg19)"].dropna().astype(str).iloc[0]
            if "Reference Allele (hg19)" in observed and observed["Reference Allele (hg19)"].notna().any()
            else pd.NA
        )
        alts.append(
            observed["Alternate Allele (hg19)"].dropna().astype(str).iloc[0]
            if "Alternate Allele (hg19)" in observed and observed["Alternate Allele (hg19)"].notna().any()
            else pd.NA
        )
    coord_series = pd.Series(coords, index=grouped.index)
    parsed = coord_series.map(_parse_hg19_position)
    chrom = parsed.map(lambda value: value[0])
    pos = parsed.map(lambda value: value[1])
    fdr = pd.to_numeric(grouped["Q-value"], errors="coerce")
    effect = pd.to_numeric(grouped["Log2 Fold Change"], errors="coerce")
    status = _label_from_fdr(fdr)
    usable = status.isin(["positive", "assayed_nonhit"]) & pd.Series(coordinate_status).eq("single_variant")
    frame = pd.DataFrame(
        {
            "dataset": "Morris2023_STING_beeSTING",
            "subdataset": "Table_S3M_beeSTING_grouped_SNP_targeting_results",
            "query_id": _build_query_id("Morris2023_beeSTING_TableS3M", coord_series, grouped["Gene"]),
            "query_type": "variant",
            "chr": chrom,
            "start": pd.to_numeric(pos, errors="coerce").astype("Int64"),
            "end": (pd.to_numeric(pos, errors="coerce") + 1).astype("Int64"),
            "variant_id": pd.Series(variants, index=grouped.index),
            "rsid": pd.NA,
            "ref": pd.Series(refs, index=grouped.index),
            "alt": pd.Series(alts, index=grouped.index),
            "cCRE_id": pd.NA,
            "locus_id": pd.NA,
            "signal_id": pd.NA,
            "genome_build": "hg19",
            "cell_context": "K562_beeSTING_seq",
            "perturbation_unit": "base_editing_variant",
            "readout_type": "scRNA",
            "candidate_gene_symbol": grouped["Gene"],
            "candidate_gene_ensembl": pd.NA,
            "candidate_gene_tss_chr": pd.NA,
            "candidate_gene_tss": pd.NA,
            "distance_to_tss": pd.NA,
            "label_status": status,
            "effect_direction": _direction_from_effect(effect),
            "effect_size": effect,
            "p_value": grouped["Skew fit test p-value"],
            "fdr": fdr,
            "assayed_status": np.where(status.isin(["positive", "assayed_nonhit"]), "assayed", "unknown"),
            "evidence_level": "variant_gene",
            "usable_for_ranking": usable,
            "usable_for_abstention": usable,
            "usable_for_calibration": False,
            "heldout_status": "untouched",
            "notes": [
                "Parsed from Morris et al. Supplementary Table S3M grouped beeSTING results; "
                f"coordinate_status={status_value}; labels use grouped Q-value."
                for status_value in coordinate_status
            ],
        }
    )
    return validate_label_registry(frame)


def parse_morris_supplementary_table_3(path: str | Path) -> pd.DataFrame:
    workbook = Path(path)
    frames = [
        _sting_s3f_registry(workbook),
        _sting_s3g_registry(workbook),
        _beesting_s3m_registry(workbook),
    ]
    return validate_label_registry(pd.concat(frames, ignore_index=True))


def parse_label_tables(label_files: Iterable[str | Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for file in label_files:
        path = Path(file)
        if path.suffix.lower() in {".xlsx", ".xls"}:
            try:
                excel = pd.ExcelFile(path)
            except Exception:
                excel = None
            if excel is not None and {
                "Table S3F",
                "Table S3G",
                "Table S3K",
                "Table S3M",
            }.issubset(set(excel.sheet_names)):
                frames.append(parse_morris_supplementary_table_3(path))
                continue
        raw = _read_table(path)
        if raw.empty:
            continue
        label_status = _infer_label_status(raw)
        query_chr = _first_existing(raw, ["chr", "chrom", "chromosome", "target_chr"])
        start = _first_existing(raw, ["start", "chromStart", "target_start", "cCRE_start"])
        end = _first_existing(raw, ["end", "chromEnd", "target_end", "cCRE_end"])
        gene_symbol = _first_existing(
            raw,
            [
                "candidate_gene_symbol",
                "gene_symbol",
                "Gene",
                "gene",
                "target_gene",
                "TargetGene",
            ],
        )
        gene_id = _first_existing(
            raw,
            ["candidate_gene_ensembl", "gene_id", "Ensembl", "ensembl_gene_id", "ENSG"],
        )
        query_id = _first_existing(raw, ["query_id", "element_id", "cCRE_id", "guide_id"])
        missing_query = query_id.isna() | query_id.astype(str).eq("")
        query_id = query_id.astype(str)
        query_id.loc[missing_query] = [
            f"{chrom}:{s}-{e}:{path.stem}:{i}"
            for i, chrom, s, e in zip(
                raw.index, query_chr.astype(str), start.astype(str), end.astype(str), strict=True
            )
        ]
        frame = pd.DataFrame(
            {
                "dataset": "Morris2023_STING_beeSTING",
                "subdataset": path.stem,
                "query_id": query_id,
                "query_type": np.where(
                    path.name.lower().find("bee") >= 0, "variant", "cCRE"
                ),
                "chr": query_chr,
                "start": pd.to_numeric(start, errors="coerce").astype("Int64"),
                "end": pd.to_numeric(end, errors="coerce").astype("Int64"),
                "variant_id": _first_existing(raw, ["variant_id", "variant", "snp", "SNP"]),
                "rsid": _first_existing(raw, ["rsid", "rsID", "dbSNP"]),
                "ref": _first_existing(raw, ["ref", "REF"]),
                "alt": _first_existing(raw, ["alt", "ALT"]),
                "cCRE_id": _first_existing(raw, ["cCRE_id", "ccre", "element_id"]),
                "locus_id": _first_existing(raw, ["locus_id", "locus"]),
                "signal_id": _first_existing(raw, ["signal_id", "signal"]),
                "genome_build": _first_existing(raw, ["genome_build", "build", "assembly"]).fillna(
                    "unknown"
                ),
                "cell_context": _first_existing(raw, ["cell_context", "cell_type"]).fillna(
                    "erythroid_progenitor_or_K562_related"
                ),
                "perturbation_unit": np.where(
                    path.name.lower().find("bee") >= 0,
                    "base_editing_variant",
                    "CRISPRi_cCRE",
                ),
                "readout_type": _first_existing(raw, ["readout_type", "readout"]).fillna(
                    "unknown"
                ),
                "candidate_gene_symbol": gene_symbol,
                "candidate_gene_ensembl": gene_id.astype(str).str.split(".").str[0],
                "candidate_gene_tss_chr": pd.NA,
                "candidate_gene_tss": pd.NA,
                "distance_to_tss": pd.NA,
                "label_status": label_status,
                "effect_direction": _first_existing(raw, ["effect_direction", "direction"]),
                "effect_size": _first_existing(raw, ["effect_size", "beta", "logFC"]),
                "p_value": _first_existing(raw, ["p_value", "pval", "P"]),
                "fdr": _first_existing(raw, ["fdr", "FDR", "q_value", "qval"]),
                "assayed_status": np.where(
                    label_status.isin(["positive", "assayed_nonhit"]), "assayed", "unknown"
                ),
                "evidence_level": np.where(
                    path.name.lower().find("bee") >= 0, "variant_gene", "element_gene"
                ),
                "usable_for_ranking": label_status.isin(["positive", "assayed_nonhit"]),
                "usable_for_abstention": False,
                "usable_for_calibration": False,
                "heldout_status": "untouched",
                "notes": f"Parsed from {path.name}; generic parser, verify column semantics.",
            }
        )
        frames.append(frame)
    if not frames:
        return empty_label_registry()
    return validate_label_registry(pd.concat(frames, ignore_index=True))


def write_label_registry(frame: pd.DataFrame, output_dir: str | Path) -> None:
    paths = ensure_layout(output_dir)
    values = validate_label_registry(frame)
    values.to_csv(paths.output_dir / "label_registry_sting.tsv", sep="\t", index=False)
    values.to_parquet(paths.output_dir / "label_registry_sting.parquet", index=False)


def _normalize_chrom(value: object) -> str:
    text = str(value)
    if text.startswith("chr"):
        text = text[3:]
    return text


def harmonize_coordinates_and_genes(
    registry: pd.DataFrame,
    *,
    gencode_gtf: str | Path | None = None,
    hgnc_path: str | Path | None = None,
    chain_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    values = validate_label_registry(registry).copy()
    gene_qc_rows: list[dict[str, Any]] = []
    liftover_qc_rows: list[dict[str, Any]] = []
    symbol_map: dict[str, str] = {}
    symbol_conflicts: dict[str, tuple[str, ...]] = {}
    alias_map: dict[str, str] = {}
    alias_conflicts: dict[str, tuple[str, ...]] = {}
    if gencode_gtf is not None and Path(gencode_gtf).exists():
        symbol_map, symbol_conflicts = gencode_gene_map(gencode_gtf)
        valid = set(symbol_map.values()).union(
            gene for genes in symbol_conflicts.values() for gene in genes
        )
        if hgnc_path is not None and Path(hgnc_path).exists():
            alias_map, alias_conflicts = hgnc_previous_symbol_map(hgnc_path, valid_gene_ids=valid)
    for index, row in values.iterrows():
        gene_id = str(row.candidate_gene_ensembl) if pd.notna(row.candidate_gene_ensembl) else ""
        gene_id = gene_id.split(".", 1)[0]
        symbol = str(row.candidate_gene_symbol) if pd.notna(row.candidate_gene_symbol) else ""
        status = "existing_ensembl" if gene_id.startswith("ENSG") else "unresolved"
        mapped_id = gene_id if gene_id.startswith("ENSG") else pd.NA
        if not gene_id.startswith("ENSG") and symbol:
            if symbol in symbol_conflicts or symbol in alias_conflicts:
                status = "ambiguous_symbol"
            elif symbol in symbol_map:
                status = "gencode_symbol"
                mapped_id = symbol_map[symbol]
            elif symbol in alias_map:
                status = "hgnc_alias"
                mapped_id = alias_map[symbol]
        values.at[index, "candidate_gene_ensembl"] = mapped_id
        gene_qc_rows.append(
            {
                "row_index": index,
                "query_id": row.query_id,
                "candidate_gene_symbol": symbol,
                "mapped_ensembl": mapped_id,
                "mapping_status": status,
            }
        )

    converter = _liftover_factory(chain_path) if chain_path and Path(chain_path).exists() else None
    values["source_chr"] = values["chr"]
    values["source_start"] = values["start"]
    values["source_end"] = values["end"]
    values["liftover_status"] = "not_required_or_not_attempted"
    for index, row in values.iterrows():
        build = str(row.genome_build).lower()
        chrom = row.chr
        start = row.start
        end = row.end
        status = "missing_coordinates"
        if pd.notna(chrom) and pd.notna(start) and pd.notna(end):
            status = "source_grch38"
            if build in {"grch37", "hg19"}:
                if converter is None:
                    status = "requires_liftover_but_no_chain"
                else:
                    chrom_text = str(chrom)
                    chrom_inputs = [chrom_text]
                    if not chrom_text.startswith("chr"):
                        chrom_inputs.append(f"chr{chrom_text}")
                    lifted = None
                    for chrom_input in chrom_inputs:
                        try:
                            lifted = converter(chrom_input, int(start), int(end))
                        except (TypeError, ValueError):
                            lifted = None
                        if lifted is not None:
                            break
                    if lifted is None:
                        status = "liftover_failed_or_ambiguous"
                    else:
                        values.at[index, "chr"] = _normalize_chrom(lifted[0])
                        values.at[index, "start"] = int(lifted[1])
                        values.at[index, "end"] = int(lifted[2])
                        values.at[index, "genome_build"] = "GRCh38"
                        status = "lifted_to_grch38"
            elif build in {"grch38", "hg38"}:
                values.at[index, "chr"] = _normalize_chrom(chrom)
                values.at[index, "genome_build"] = "GRCh38"
            elif build in {"unknown", "", "nan", "<na>"}:
                status = "unknown_build_assumed_grch38_for_scaffold"
                values.at[index, "chr"] = _normalize_chrom(chrom)
                values.at[index, "genome_build"] = "GRCh38_assumed"
        values.at[index, "liftover_status"] = status
        liftover_qc_rows.append(
            {
                "row_index": index,
                "query_id": row.query_id,
                "source_build": row.genome_build,
                "source_chr": row.chr,
                "source_start": row.start,
                "source_end": row.end,
                "target_chr": values.at[index, "chr"],
                "target_start": values.at[index, "start"],
                "target_end": values.at[index, "end"],
                "liftover_status": status,
            }
        )
    return values, pd.DataFrame(gene_qc_rows), pd.DataFrame(liftover_qc_rows)


def write_harmonized_outputs(
    registry: pd.DataFrame,
    gene_qc: pd.DataFrame,
    liftover_qc: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    paths = ensure_layout(output_dir)
    write_label_registry(registry, output_dir)
    gene_qc.to_csv(paths.qc / "gene_id_mapping_qc.tsv", sep="\t", index=False)
    liftover_qc.to_csv(paths.qc / "liftover_qc.tsv", sep="\t", index=False)


def queries_from_registry(registry: pd.DataFrame) -> pd.DataFrame:
    values = validate_label_registry(registry)
    if values.empty:
        return _empty_frame(QUERY_COLUMNS)
    queries = (
        values.sort_values(["query_id", "candidate_gene_ensembl"], kind="stable")
        .drop_duplicates("query_id")
        .loc[:, [col for col in QUERY_COLUMNS if col in values.columns]]
        .copy()
    )
    for col in QUERY_COLUMNS:
        if col not in queries.columns:
            queries[col] = pd.NA
    return queries.loc[:, QUERY_COLUMNS]


def write_queries(queries: pd.DataFrame, output_dir: str | Path) -> None:
    ensure_layout(output_dir)
    queries.loc[:, QUERY_COLUMNS].to_parquet(
        Path(output_dir) / "sting_queries.parquet", index=False
    )


def build_candidate_universe(
    registry: pd.DataFrame,
    promoters: pd.DataFrame,
    *,
    windows: tuple[int, ...] = (500_000, 1_000_000),
    promoter_window_bp: int = 2_000,
    distance_rescue_top_k: int = 5,
) -> pd.DataFrame:
    values = validate_label_registry(registry)
    if values.empty:
        return _empty_frame(CANDIDATE_COLUMNS)
    required = {"chrom", "tss", "gene_id", "hgnc_symbol"}
    if missing := required.difference(promoters.columns):
        raise SchemaError(f"promoter table missing columns: {sorted(missing)}")
    prom = promoters.copy()
    prom["chrom"] = prom.chrom.astype(str).map(_normalize_chrom)
    prom["gene_id"] = prom.gene_id.astype(str).str.split(".", n=1).str[0]
    label_lookup = {
        (str(row.query_id), str(row.candidate_gene_ensembl)): row
        for row in values.itertuples(index=False)
    }
    records: list[dict[str, Any]] = []
    queries = queries_from_registry(values)
    for query in queries.itertuples(index=False):
        if pd.isna(query.chr) or pd.isna(query.start) or pd.isna(query.end):
            continue
        chrom = _normalize_chrom(query.chr)
        midpoint = (int(query.start) + int(query.end)) // 2
        chrom_prom = prom.loc[prom.chrom.eq(chrom)].copy()
        if chrom_prom.empty:
            continue
        chrom_prom["distance_to_tss"] = chrom_prom.tss.astype(int) - midpoint
        chrom_prom["abs_distance_to_tss"] = chrom_prom.distance_to_tss.abs()
        for window in windows:
            candidates = chrom_prom.loc[chrom_prom.abs_distance_to_tss.le(window)].copy()
            candidates = candidates.sort_values(
                ["abs_distance_to_tss", "gene_id"], kind="stable"
            )
            if candidates.empty:
                continue
            direct_gene_ids = set()
            has_direct = bool(direct_gene_ids)
            for rank, candidate in enumerate(candidates.itertuples(index=False), start=1):
                label_key = (str(query.query_id), str(candidate.gene_id))
                label_row = label_lookup.get(label_key)
                label_status = "masked_unassayed"
                assayed_status = "unassayed"
                usable_ranking = False
                usable_abstention = False
                usable_calibration = False
                if label_row is not None:
                    label_status = str(label_row.label_status)
                    assayed_status = str(label_row.assayed_status)
                    usable_ranking = bool(label_row.usable_for_ranking)
                    usable_abstention = bool(label_row.usable_for_abstention)
                    usable_calibration = bool(label_row.usable_for_calibration)
                promoter_rescue = int(candidate.abs_distance_to_tss) <= promoter_window_bp
                if str(candidate.gene_id) in direct_gene_ids:
                    tier = "direct_supported"
                    reason = "external_direct_evidence_available"
                elif promoter_rescue:
                    tier = "promoter_tss_rescue"
                    reason = f"abs_distance_to_tss<={promoter_window_bp}"
                elif (not has_direct) and rank <= distance_rescue_top_k:
                    tier = "distance_rescue"
                    reason = f"top_{distance_rescue_top_k}_nearest_when_no_direct_supported"
                else:
                    tier = "unsupported_or_unassayed"
                    reason = "broad_window_candidate_not_primary_tier"
                records.append(
                    {
                        "dataset": query.dataset,
                        "subdataset": query.subdataset,
                        "query_id": query.query_id,
                        "candidate_window_bp": window,
                        "candidate_gene_ensembl": candidate.gene_id,
                        "candidate_gene_symbol": candidate.hgnc_symbol,
                        "candidate_gene_tss_chr": candidate.chrom,
                        "candidate_gene_tss": int(candidate.tss),
                        "distance_to_tss": int(candidate.distance_to_tss),
                        "abs_distance_to_tss": int(candidate.abs_distance_to_tss),
                        "candidate_rank_by_distance": rank,
                        "label_status": label_status,
                        "assayed_status": assayed_status,
                        "candidate_tier": tier,
                        "tier_reason": reason,
                        "usable_for_ranking": usable_ranking,
                        "usable_for_abstention": usable_abstention,
                        "usable_for_calibration": usable_calibration,
                        "heldout_status": query.heldout_status,
                        "notes": "Candidate universe constructed without using STING labels as direct-tier evidence.",
                    }
                )
    return pd.DataFrame(records, columns=CANDIDATE_COLUMNS)


def build_candidate_universe_from_assayed_pairs(
    registry: pd.DataFrame,
    *,
    windows: tuple[int, ...] = (500_000, 1_000_000),
    promoter_window_bp: int = 2_000,
    distance_rescue_top_k: int = 5,
) -> pd.DataFrame:
    """Build a benchmark candidate table from already assayed STING rows.

    This fallback is intentionally limited to diagnostics and held-out benchmark
    scaffolding. It uses the assayed query-gene rows and signed TSS distances
    reported in the Morris et al. supplementary tables; it does not convert
    unassayed missing genes into negatives.
    """

    values = validate_label_registry(registry)
    usable = values.loc[
        values.assayed_status.astype(str).eq("assayed")
        & values.distance_to_tss.notna()
        & (
            values.candidate_gene_ensembl.notna()
            | values.candidate_gene_symbol.notna()
        )
    ].copy()
    if usable.empty:
        return _empty_frame(CANDIDATE_COLUMNS)
    usable["abs_distance_to_tss"] = pd.to_numeric(usable.distance_to_tss, errors="coerce").abs()
    usable = usable.loc[usable.abs_distance_to_tss.notna()].copy()
    records: list[dict[str, Any]] = []
    for window in windows:
        in_window = usable.loc[usable.abs_distance_to_tss.le(window)].copy()
        if in_window.empty:
            continue
        in_window = in_window.sort_values(
            ["query_id", "abs_distance_to_tss", "candidate_gene_ensembl", "candidate_gene_symbol"],
            kind="stable",
        )
        in_window["candidate_rank_by_distance"] = (
            in_window.groupby("query_id", sort=False).cumcount() + 1
        )
        for row in in_window.itertuples(index=False):
            abs_distance = int(row.abs_distance_to_tss)
            rank = int(row.candidate_rank_by_distance)
            if abs_distance <= promoter_window_bp:
                tier = "promoter_tss_rescue"
                reason = f"reported_abs_distance_to_tss<={promoter_window_bp}"
            elif rank <= distance_rescue_top_k:
                tier = "distance_rescue"
                reason = f"top_{distance_rescue_top_k}_nearest_assayed_pair_when_no_external_direct_supported"
            else:
                tier = "unsupported_or_unassayed"
                reason = "assayed_pair_outside_primary_rescue_tiers"
            records.append(
                {
                    "dataset": row.dataset,
                    "subdataset": row.subdataset,
                    "query_id": row.query_id,
                    "candidate_window_bp": window,
                    "candidate_gene_ensembl": row.candidate_gene_ensembl,
                    "candidate_gene_symbol": row.candidate_gene_symbol,
                    "candidate_gene_tss_chr": row.candidate_gene_tss_chr,
                    "candidate_gene_tss": row.candidate_gene_tss,
                    "distance_to_tss": row.distance_to_tss,
                    "abs_distance_to_tss": abs_distance,
                    "candidate_rank_by_distance": rank,
                    "label_status": row.label_status,
                    "assayed_status": row.assayed_status,
                    "candidate_tier": tier,
                    "tier_reason": reason,
                    "usable_for_ranking": row.usable_for_ranking,
                    "usable_for_abstention": row.usable_for_abstention,
                    "usable_for_calibration": row.usable_for_calibration,
                    "heldout_status": row.heldout_status,
                    "notes": (
                        "Candidate emitted from assayed STING/beeSTING processed result row; "
                        "missing/unassayed genes are not inferred as negatives."
                    ),
                }
            )
    return pd.DataFrame(records, columns=CANDIDATE_COLUMNS)


def write_candidate_universe(frame: pd.DataFrame, output_dir: str | Path) -> None:
    ensure_layout(output_dir)
    frame.loc[:, CANDIDATE_COLUMNS].to_parquet(
        Path(output_dir) / "sting_candidate_pairs.parquet", index=False
    )


def attach_baselines(candidate_pairs: pd.DataFrame) -> pd.DataFrame:
    if candidate_pairs.empty:
        return _empty_frame(BASELINE_COLUMNS)
    values = candidate_pairs.copy()
    values["nearest_tss"] = values.candidate_rank_by_distance.eq(1)
    values["inverse_distance"] = 1.0 / (1.0 + pd.to_numeric(values.abs_distance_to_tss))
    values["promoter_overlap"] = values.candidate_tier.eq("promoter_tss_rescue")
    for column in ("ABC", "PCHiC", "cS2G", "L2G", "PIP_x_ABC", "PIP_x_cS2G", "PIP_x_L2G", "TGFM", "cTWAS"):
        values[column] = np.nan
    values["baseline_availability_notes"] = (
        "distance/nearest/promoter baselines computed; ABC/PCHi-C/strong comparators unavailable "
        "until compatible external evidence is supplied."
    )
    return values.loc[:, BASELINE_COLUMNS]


def _read_liftover_source_points(path: str | Path) -> pd.DataFrame:
    qc = pd.read_csv(path, sep="\t")
    required = {"query_id", "source_chr", "source_start"}
    if missing := required.difference(qc.columns):
        raise SchemaError(f"STING liftover QC missing columns for ABC matching: {sorted(missing)}")
    values = qc.loc[:, ["query_id", "source_chr", "source_start"]].dropna().copy()
    values["source_chr"] = values.source_chr.astype(str).str.removeprefix("chr")
    values["source_pos0"] = pd.to_numeric(values.source_start, errors="coerce").astype("Int64") - 1
    return values.dropna(subset=["source_pos0"]).drop_duplicates()


def _abc_records_from_manifest(
    manifest_path: str | Path,
    biosamples: Iterable[str],
) -> list[dict[str, Any]]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    records = {str(record["biosample"]): record for record in payload.get("records", [])}
    selected: list[dict[str, Any]] = []
    for biosample in biosamples:
        record = records.get(str(biosample))
        if record is not None and Path(str(record["path"])).exists():
            selected.append(record)
    return selected


def attach_nasser_abc_baseline(
    baselines: pd.DataFrame,
    candidate_pairs: pd.DataFrame,
    *,
    liftover_qc_path: str | Path,
    abc_manifest_path: str | Path = DEFAULT_NASSER_ABC_MANIFEST,
    biosamples: Iterable[str] = DEFAULT_STING_ABC_BIOSAMPLES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach max Nasser ABC score to STING candidate pairs.

    Matching is deliberately conservative: the STING source hg19 query point
    must overlap a Nasser hg19 enhancer interval, and the candidate gene symbol
    must match Nasser TargetGene. Missing overlap remains NA, not zero.
    """

    if baselines.empty or candidate_pairs.empty:
        return baselines, {
            "status": "skipped_empty_candidates",
            "abc_nonmissing_pairs": 0,
            "biosamples_requested": list(biosamples),
            "biosamples_used": [],
        }
    if not Path(abc_manifest_path).exists() or not Path(liftover_qc_path).exists():
        return baselines, {
            "status": "missing_abc_manifest_or_liftover_qc",
            "abc_nonmissing_pairs": 0,
            "abc_manifest_path": str(abc_manifest_path),
            "liftover_qc_path": str(liftover_qc_path),
            "biosamples_requested": list(biosamples),
            "biosamples_used": [],
        }
    points = _read_liftover_source_points(liftover_qc_path)
    if points.empty:
        return baselines, {
            "status": "no_source_points_for_matching",
            "abc_nonmissing_pairs": 0,
            "biosamples_requested": list(biosamples),
            "biosamples_used": [],
        }
    candidates = candidate_pairs.loc[
        candidate_pairs.candidate_gene_symbol.notna(),
        ["query_id", "candidate_gene_symbol", "candidate_gene_ensembl"],
    ].drop_duplicates()
    query_gene_points = candidates.merge(points, on="query_id", how="inner")
    if query_gene_points.empty:
        return baselines, {
            "status": "no_query_gene_points_for_matching",
            "abc_nonmissing_pairs": 0,
            "biosamples_requested": list(biosamples),
            "biosamples_used": [],
        }
    records = _abc_records_from_manifest(abc_manifest_path, biosamples)
    match_frames: list[pd.DataFrame] = []
    audit_rows: list[dict[str, Any]] = []
    usecols = ["chr", "start", "end", "TargetGene", "ABC.Score", "CellType"]
    for record in records:
        source = Path(str(record["path"]))
        biosample = str(record["biosample"])
        source_rows = 0
        matched_rows = 0
        for chunk in pd.read_csv(
            source,
            sep="\t",
            usecols=usecols,
            chunksize=100_000,
            low_memory=False,
        ):
            source_rows += len(chunk)
            chunk = chunk.dropna(subset=["chr", "start", "end", "TargetGene", "ABC.Score"]).copy()
            if chunk.empty:
                continue
            chunk["source_chr"] = chunk.chr.astype(str).str.removeprefix("chr")
            chunk["start"] = pd.to_numeric(chunk.start, errors="coerce")
            chunk["end"] = pd.to_numeric(chunk.end, errors="coerce")
            chunk["ABC.Score"] = pd.to_numeric(chunk["ABC.Score"], errors="coerce")
            chunk = chunk.dropna(subset=["start", "end", "ABC.Score"])
            for chrom, interval_group in chunk.groupby("source_chr", sort=False):
                point_group = query_gene_points.loc[query_gene_points.source_chr.eq(str(chrom))]
                if point_group.empty:
                    continue
                interval_group = interval_group.sort_values(["start", "end", "TargetGene"], kind="stable")
                point_group = point_group.sort_values(["source_pos0", "query_id"], kind="stable")
                positions = point_group.source_pos0.astype(int).to_numpy()
                starts = interval_group.start.astype(int).to_numpy()
                ends = interval_group.end.astype(int).to_numpy()
                left = np.searchsorted(positions, starts, side="left")
                right = np.searchsorted(positions, ends, side="left")
                for offset in np.flatnonzero(right > left):
                    interval = interval_group.iloc[offset]
                    overlapping = point_group.iloc[left[offset] : right[offset]]
                    overlapping = overlapping.loc[
                        overlapping.candidate_gene_symbol.astype(str).eq(str(interval.TargetGene))
                    ]
                    if overlapping.empty:
                        continue
                    matched_rows += len(overlapping)
                    match_frames.append(
                        pd.DataFrame(
                            {
                                "query_id": overlapping.query_id.to_numpy(),
                                "candidate_gene_ensembl": overlapping.candidate_gene_ensembl.to_numpy(),
                                "ABC": float(interval["ABC.Score"]),
                                "abc_context": biosample,
                            }
                        )
                    )
        audit_rows.append(
            {
                "biosample": biosample,
                "source_rows": source_rows,
                "matched_query_gene_interval_rows": matched_rows,
                "source_path": str(source),
                "source_sha256": record.get("sha256", pd.NA),
            }
        )
    output = baselines.copy()
    if match_frames:
        matches = pd.concat(match_frames, ignore_index=True)
        max_scores = (
            matches.groupby(["query_id", "candidate_gene_ensembl"], dropna=False)
            .agg(ABC=("ABC", "max"), abc_contexts=("abc_context", lambda values: ";".join(sorted(set(values)))))
            .reset_index()
        )
        output = output.merge(
            max_scores,
            on=["query_id", "candidate_gene_ensembl"],
            how="left",
            suffixes=("", "_nasser"),
        )
        output["ABC"] = output["ABC_nasser"].combine_first(output["ABC"])
        output = output.drop(columns=["ABC_nasser"])
        output["baseline_availability_notes"] = np.where(
            output.ABC.notna(),
            "distance/nearest/promoter baselines computed; Nasser ABC baseline attached by hg19 query-point enhancer overlap and gene-symbol match.",
            output.baseline_availability_notes,
        )
        output = output.drop(columns=["abc_contexts"])
    abc_nonmissing = int(output.ABC.notna().sum())
    return output.loc[:, BASELINE_COLUMNS], {
        "status": "attached" if abc_nonmissing else "no_overlap",
        "abc_nonmissing_pairs": abc_nonmissing,
        "biosamples_requested": list(biosamples),
        "biosamples_used": [str(record["biosample"]) for record in records],
        "query_gene_points": int(len(query_gene_points)),
        "audits": audit_rows,
    }


def update_candidate_tiers_from_baselines(
    candidate_pairs: pd.DataFrame,
    baselines: pd.DataFrame,
    *,
    promoter_window_bp: int = 2_000,
    distance_rescue_top_k: int = 5,
) -> pd.DataFrame:
    if candidate_pairs.empty:
        return candidate_pairs.loc[:, CANDIDATE_COLUMNS]
    values = candidate_pairs.copy()
    support_columns = [
        column
        for column in ("ABC", "PCHiC", "cS2G", "L2G", "TGFM", "cTWAS")
        if column in baselines.columns
    ]
    if not support_columns:
        return values.loc[:, CANDIDATE_COLUMNS]
    support = baselines.loc[
        :,
        ["query_id", "candidate_gene_ensembl", "candidate_window_bp", *support_columns],
    ].copy()
    support["direct_supported"] = support[support_columns].notna().any(axis=1)
    values = values.merge(
        support[["query_id", "candidate_gene_ensembl", "candidate_window_bp", "direct_supported"]],
        on=["query_id", "candidate_gene_ensembl", "candidate_window_bp"],
        how="left",
        validate="one_to_one",
    )
    values["direct_supported"] = values.direct_supported.fillna(False).astype(bool)
    group_has_direct = values.groupby(["query_id", "candidate_window_bp"]).direct_supported.transform("any")
    promoter_rescue = pd.to_numeric(values.abs_distance_to_tss, errors="coerce").le(promoter_window_bp)
    distance_rescue = (
        ~group_has_direct
        & pd.to_numeric(values.candidate_rank_by_distance, errors="coerce").le(distance_rescue_top_k)
    )
    values["candidate_tier"] = "unsupported_or_unassayed"
    values["tier_reason"] = "broad_window_candidate_not_primary_tier"
    values.loc[distance_rescue, "candidate_tier"] = "distance_rescue"
    values.loc[distance_rescue, "tier_reason"] = (
        f"top_{distance_rescue_top_k}_nearest_when_no_direct_supported"
    )
    values.loc[promoter_rescue, "candidate_tier"] = "promoter_tss_rescue"
    values.loc[promoter_rescue, "tier_reason"] = f"abs_distance_to_tss<={promoter_window_bp}"
    values.loc[values.direct_supported, "candidate_tier"] = "direct_supported"
    values.loc[values.direct_supported, "tier_reason"] = "ABC_or_other_strong_baseline_support_available"
    values = values.drop(columns=["direct_supported"])
    return values.loc[:, CANDIDATE_COLUMNS]


def write_baselines(frame: pd.DataFrame, output_dir: str | Path) -> None:
    ensure_layout(output_dir)
    frame.loc[:, BASELINE_COLUMNS].to_parquet(
        Path(output_dir) / "sting_baseline_scores.parquet", index=False
    )


def candidate_universe_metrics(
    registry: pd.DataFrame,
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    labels = validate_label_registry(registry)
    if candidates.empty:
        counts = pd.Series(dtype=float)
        direct = pd.Series(dtype=float)
        distance = pd.Series(dtype=float)
    else:
        primary = candidates.loc[candidates.candidate_window_bp.eq(candidates.candidate_window_bp.max())]
        counts = primary.groupby("query_id").size()
        direct = (
            primary.loc[primary.candidate_tier.eq("direct_supported")]
            .groupby("query_id")
            .size()
        )
        distance = (
            primary.loc[primary.candidate_tier.eq("distance_rescue")]
            .groupby("query_id")
            .size()
        )
    positives = labels.label_status.eq("positive")
    nonhits = labels.label_status.eq("assayed_nonhit")
    masked = labels.label_status.eq("masked_unassayed")
    query_count = int(labels.query_id.nunique()) if not labels.empty else 0
    metrics = {
        "number_of_queries": query_count,
        "number_of_candidate_pairs": int(len(candidates)),
        "number_of_positive_pairs": int(positives.sum()),
        "number_of_assayed_nonhit_pairs": int(nonhits.sum()),
        "number_of_masked_unassayed_pairs": int(masked.sum()),
        "positive_rate": float(positives.sum() / max(1, positives.sum() + nonhits.sum())),
        "median_candidates_per_query": float(counts.median()) if len(counts) else math.nan,
        "p95_candidates_per_query": float(counts.quantile(0.95)) if len(counts) else math.nan,
        "p99_candidates_per_query": float(counts.quantile(0.99)) if len(counts) else math.nan,
        "median_direct_supported_candidates": float(direct.median()) if len(direct) else 0.0,
        "median_distance_rescue_candidates": float(distance.median()) if len(distance) else 0.0,
        "fraction_queries_with_direct_supported_candidate": float(
            direct.gt(0).sum() / max(1, query_count)
        ),
        "fraction_queries_with_no_positive_label": float(
            1.0
            - labels.loc[positives].query_id.nunique() / max(1, query_count)
            if query_count
            else 1.0
        ),
        "fraction_queries_with_no_assayed_nonhits": float(
            1.0
            - labels.loc[nonhits].query_id.nunique() / max(1, query_count)
            if query_count
            else 1.0
        ),
        "fraction_queries_usable_for_ranking": float(
            labels.loc[labels.usable_for_ranking.fillna(False)].query_id.nunique()
            / max(1, query_count)
        ),
        "fraction_queries_usable_for_abstention": float(
            labels.loc[labels.usable_for_abstention.fillna(False)].query_id.nunique()
            / max(1, query_count)
        ),
        "fraction_queries_usable_for_calibration": float(
            labels.loc[labels.usable_for_calibration.fillna(False)].query_id.nunique()
            / max(1, query_count)
        ),
        "has_complete_candidate_panel": False,
        "has_assayed_nonhits": bool(nonhits.sum() > 0),
        "has_variant_resolution": bool(labels.evidence_level.eq("variant_gene").any()),
        "has_context_match_to_blood_traits": bool(
            labels.cell_context.astype(str).str.contains("blood|eryth|immune|hemat", case=False).any()
        ),
        "has_expression_readout": bool(
            labels.readout_type.astype(str).isin(["scRNA", "targeted_expression", "bulk_expression"]).any()
        ),
        "has_protein_readout": bool(labels.readout_type.astype(str).eq("protein").any()),
        "has_base_editing_support": bool(labels.perturbation_unit.astype(str).eq("base_editing_variant").any()),
    }
    return pd.DataFrame([metrics])


def write_candidate_metrics(frame: pd.DataFrame, output_dir: str | Path) -> None:
    ensure_layout(output_dir)
    frame.to_parquet(Path(output_dir) / "sting_candidate_universe_metrics.parquet", index=False)


def gate_benchmark_readiness(
    registry: pd.DataFrame,
    candidates: pd.DataFrame,
    baselines: pd.DataFrame,
    *,
    min_positive_pairs: int = 20,
    min_nonhit_pairs: int = 200,
) -> dict[str, Any]:
    labels = validate_label_registry(registry)
    positive_count = int(labels.label_status.eq("positive").sum())
    nonhit_count = int(labels.label_status.eq("assayed_nonhit").sum())
    has_labels = positive_count > 0
    has_nonhits = nonhit_count > 0
    enough_labels = positive_count >= min_positive_pairs and nonhit_count >= min_nonhit_pairs
    candidate_ok = not candidates.empty
    distance_ok = (not baselines.empty) and baselines.inverse_distance.notna().any()
    abc_ok = (not baselines.empty) and ("ABC" in baselines) and baselines.ABC.notna().any()
    heldout = "untouched" if labels.empty or labels.heldout_status.astype(str).eq("untouched").all() else "uncertain"
    task1 = "GO" if enough_labels and candidate_ok and distance_ok and abc_ok else "NO_GO"
    task2 = (
        "GO"
        if task1 == "GO" and labels.evidence_level.astype(str).eq("variant_gene").any()
        else "NO_GO"
    )
    task3 = "NO_GO"
    abstention = "GO" if task1 == "GO" and labels.usable_for_abstention.fillna(False).any() else "NO_GO"
    calibration = "GO" if task1 == "GO" and labels.usable_for_calibration.fillna(False).any() else "NO_GO"
    reasons: list[str] = []
    if not has_labels:
        reasons.append("positive_labels_not_extracted")
    if not has_nonhits:
        reasons.append("assayed_nonhit_labels_absent_or_unusable")
    if has_labels and has_nonhits and not enough_labels:
        reasons.append("label_counts_below_default_20_positive_200_nonhit_gate")
    if not candidate_ok:
        reasons.append("candidate_universe_not_reconstructed")
    if not distance_ok:
        reasons.append("distance_baseline_unavailable")
    if not abc_ok:
        reasons.append("ABC_baseline_unavailable")
    if heldout != "untouched":
        reasons.append("heldout_status_uncertain")
    if not abc_ok:
        overall = "NO_GO"
    elif task1 == "GO" or task2 == "GO":
        overall = "GO" if abstention == "GO" or calibration == "GO" else "PARTIAL_GO"
    elif candidate_ok and distance_ok and has_labels and has_nonhits:
        overall = "PARTIAL_GO"
    else:
        overall = "NO_GO"
    return {
        "overall_decision": overall,
        "task1_cCRE_gene_ranking": task1,
        "task2_variant_gene_ranking": task2,
        "task3_signal_gene_ranking": task3,
        "abstention_evaluation": abstention,
        "calibration_evaluation": calibration,
        "heldout_status": heldout,
        "main_failure_reasons": reasons,
        "minimum_next_steps": minimum_next_steps(reasons),
        "label_counts": {
            "positive_pairs": positive_count,
            "assayed_nonhit_pairs": nonhit_count,
            "candidate_pairs": int(len(candidates)),
            "abc_nonmissing_pairs": int(baselines.ABC.notna().sum()) if not baselines.empty else 0,
        },
        "claim_boundary": {
            "no_training": True,
            "no_threshold_tuning": True,
            "no_performance_claim": True,
            "unresolved_not_biological_no_target_probability": True,
        },
    }


def minimum_next_steps(reasons: list[str]) -> list[str]:
    steps: list[str] = []
    if "positive_labels_not_extracted" in reasons or "assayed_nonhit_labels_absent_or_unusable" in reasons:
        steps.append("Locate processed STING/beeSTING positive and assayed non-hit pair tables from supplementary materials or author repository.")
    if "candidate_universe_not_reconstructed" in reasons:
        steps.append("Provide harmonized query coordinates and GENCODE promoter annotation for candidate construction.")
    if "ABC_baseline_unavailable" in reasons:
        steps.append("Attach compatible ABC/cCRE-gene evidence for STING query regions before benchmarking.")
    if "distance_baseline_unavailable" in reasons:
        steps.append("Attach GRCh38 TSS annotation to compute nearest and inverse-distance baselines.")
    if not steps:
        steps.append("Freeze the benchmark and run a pre-registered non-claiming evaluation sprint.")
    return steps


def write_gate_decision(decision: dict[str, Any], output_dir: str | Path) -> None:
    ensure_layout(output_dir)
    (Path(output_dir) / "sting_benchmark_gate_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def render_report(
    manifest: pd.DataFrame,
    registry: pd.DataFrame,
    metrics: pd.DataFrame,
    decision: dict[str, Any],
) -> str:
    downloaded = int(manifest.download_status.astype(str).eq("downloaded").sum())
    skipped_raw = int(
        manifest.download_status.astype(str).eq("manual_only_large_raw_not_downloaded").sum()
    )
    return f"""# STING/beeSTING held-out benchmark readiness report

## Executive decision

Decision: `{decision["overall_decision"]}`.

This sprint is a label feasibility audit and held-out benchmark scaffold. It did not train,
tune, recalibrate, threshold-select, or optimize 3D-RPFM on STING/beeSTING labels.

## Data sources found

- GEO accession: `GSE171452`.
- Manifest entries: {len(manifest)}.
- Downloaded small supplementary/metadata files: {downloaded}.
- Large raw archives skipped by policy: {skipped_raw}.

`GSE171452_RAW.tar` is not downloaded in this sprint. If processed labels are not available
from the downloaded small files, this is recorded as a data-access blocker rather than
fabricating labels.

## Label schema summary

- Candidate query-gene label rows: {len(registry)}.
- Positive pairs: {int(registry.label_status.eq("positive").sum()) if len(registry) else 0}.
- Assayed non-hit pairs: {int(registry.label_status.eq("assayed_nonhit").sum()) if len(registry) else 0}.
- Heldout status: `{decision["heldout_status"]}`.

## Candidate universe and baseline summary

```text
{metrics.to_string(index=False) if len(metrics) else "No candidate-universe metrics were available."}
```

## Feasible tasks

- cCRE-to-gene ranking: `{decision["task1_cCRE_gene_ranking"]}`.
- variant-to-gene ranking: `{decision["task2_variant_gene_ranking"]}`.
- signal-to-gene ranking: `{decision["task3_signal_gene_ranking"]}`.
- abstention evaluation: `{decision["abstention_evaluation"]}`.
- calibration evaluation: `{decision["calibration_evaluation"]}`.

## Main limitations

{chr(10).join(f"- {reason}" for reason in decision["main_failure_reasons"]) if decision["main_failure_reasons"] else "- None under the current gate."}

## Required claim boundaries

- Do not claim calibrated posterior probability.
- Do not claim high-confidence assignment.
- Do not claim superiority over ABC unless AUPRC and log loss both improve with grouped-bootstrap confidence intervals excluding zero.
- Do not interpret unresolved mass as biological no-target probability.
- Do not treat L2G, cS2G, TGFM, or cTWAS as truth labels.

## Concrete next steps

{chr(10).join(f"- {step}" for step in decision["minimum_next_steps"])}
"""


def write_report(
    manifest: pd.DataFrame,
    registry: pd.DataFrame,
    metrics: pd.DataFrame,
    decision: dict[str, Any],
    output_dir: str | Path,
) -> None:
    ensure_layout(output_dir)
    (Path(output_dir) / "sting_benchmark_readiness_report.md").write_text(
        render_report(manifest, registry, metrics, decision),
        encoding="utf-8",
    )


FREEZE_REQUIRED_FILES = (
    "README.md",
    "provenance.json",
    "data_manifest.tsv",
    "label_registry_sting.tsv",
    "label_registry_sting.parquet",
    "sting_queries.parquet",
    "sting_candidate_pairs.parquet",
    "sting_candidate_universe_metrics.parquet",
    "sting_baseline_scores.parquet",
    "sting_benchmark_readiness_report.md",
    "sting_benchmark_gate_decision.json",
    "qc/gene_id_mapping_qc.tsv",
    "qc/liftover_qc.tsv",
)

EVALUATION_METHODS = (
    "distance",
    "ABC",
    "tiered_direct",
    "gene_degree_control",
    "assay_depth_control",
)


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "relative_path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def freeze_benchmark_scaffold(
    output_dir: str | Path,
    *,
    freeze_id: str = "sting_beesting_v2_scaffold_20260625",
) -> dict[str, Any]:
    """Freeze the scaffold input state before a non-claiming evaluation sprint."""

    root = Path(output_dir)
    missing = [name for name in FREEZE_REQUIRED_FILES if not (root / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Cannot freeze incomplete STING benchmark scaffold; missing files: "
            f"{missing}"
        )
    files = [_file_record(root / name, root) for name in FREEZE_REQUIRED_FILES]
    freeze_manifest = {
        "schema_version": SCHEMA_VERSION,
        "freeze_id": freeze_id,
        "created_at_utc": now_utc(),
        "output_dir": str(root),
        "required_files": files,
        "policy": {
            "benchmark_status": "frozen_heldout_scaffold",
            "evaluation_status": "pre_registered_non_claiming_sprint",
            "no_training": True,
            "no_tuning": True,
            "no_recalibration": True,
            "no_threshold_selection": True,
            "no_paper_performance_claim": True,
            "allowed_methods": list(EVALUATION_METHODS),
            "abc_missing_policy": "missing_not_zero_overlap_mandatory",
            "labels": "assayed positive/non-hit pairs only for observed pair metrics",
        },
    }
    path = root / "sting_benchmark_freeze_manifest.json"
    path.write_text(
        json.dumps(freeze_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    copy_sting_workflow_script_snapshots(root)
    return freeze_manifest


def write_evaluation_preregistration(
    output_dir: str | Path,
    freeze_manifest: dict[str, Any],
) -> None:
    """Write the fixed evaluation rules before metrics are computed."""

    root = Path(output_dir)
    text = f"""# STING/beeSTING non-claiming evaluation preregistration

Freeze ID: `{freeze_manifest["freeze_id"]}`

Created UTC: `{now_utc()}`

## Scope

This sprint evaluates whether the frozen STING/beeSTING scaffold is worth using
for 3D-RPFM v2 method development. It is explicitly not a manuscript-level
performance evaluation.

## Locked inputs

- Candidate pairs: `sting_candidate_pairs.parquet`.
- Baseline scores: `sting_baseline_scores.parquet`.
- Labels: assayed positive and assayed non-hit rows from the frozen scaffold.
- ABC is evaluated only on overlap where ABC is observed; missing ABC is never
  converted to zero.

## Allowed methods

- distance: inverse genomic distance to TSS.
- ABC: Nasser ABC overlap score, overlap-mandatory.
- tiered direct ranking: deterministic direct-supported tier, then promoter
  rescue, then distance rescue, then unsupported diagnostics; ABC and distance
  are used only as fixed tie-breakers.
- gene-degree control: gene query-degree control.
- assay-depth control: observed ABC-assay availability control.

## Prohibited actions

- No model training.
- No hyperparameter tuning.
- No recalibration.
- No assignment-threshold selection.
- No paper performance conclusion.

## Metrics

- Pair-level AUPRC on assayed positive/non-hit pairs.
- Query-normalized log loss on assayed positive/non-hit pairs.
- Top-1 and top-3 recall are incomplete-label proxies, not true recall.
- Grouped bootstrap is by `query_id`.

## Stop/go gate

`GO` requires all of the following:

- tiered direct ranking beats distance, gene-degree control, and assay-depth
  control in AUPRC with grouped-bootstrap 95% CI lower bound above zero;
- tiered direct ranking is at least non-inferior to ABC on ABC-overlap AUPRC;
- the primary tiered universe reduces candidate explosion.

`PARTIAL_GO` means point estimates are encouraging but overlap, CI, or
candidate-explosion criteria are incomplete. `NO_GO` means the deterministic
direct-tier signal is not strong enough to justify method claims without a new
label/mathematical redesign.
"""
    (root / "sting_evaluation_preregistration.md").write_text(text, encoding="utf-8")


def _safe_average_precision(labels: pd.Series, scores: pd.Series) -> float:
    valid = pd.Series(scores).notna() & np.isfinite(pd.to_numeric(scores, errors="coerce"))
    y = pd.Series(labels).loc[valid].astype(int).to_numpy()
    x = pd.to_numeric(pd.Series(scores).loc[valid], errors="coerce").to_numpy(float)
    if y.size == 0 or np.unique(y).size < 2:
        return math.nan
    return float(average_precision_score(y, x))


def _safe_log_loss(labels: pd.Series, probabilities: pd.Series) -> float:
    valid = pd.Series(probabilities).notna() & np.isfinite(
        pd.to_numeric(probabilities, errors="coerce")
    )
    y = pd.Series(labels).loc[valid].astype(int).to_numpy()
    p = pd.to_numeric(pd.Series(probabilities).loc[valid], errors="coerce").to_numpy(float)
    if y.size == 0 or np.unique(y).size < 2:
        return math.nan
    return float(log_loss(y, np.clip(p, 1e-12, 1.0 - 1e-12), labels=[0, 1]))


def _normalize_by_query(frame: pd.DataFrame, score_column: str) -> pd.Series:
    probabilities = pd.Series(np.nan, index=frame.index, dtype=float)
    scores = pd.to_numeric(frame[score_column], errors="coerce")
    for _, index in frame.groupby("query_id", sort=False).groups.items():
        idx = list(index)
        raw = scores.loc[idx].to_numpy(dtype=float)
        finite = np.isfinite(raw)
        if not finite.any():
            continue
        shifted = raw[finite] - np.max(raw[finite])
        weights = np.exp(shifted)
        weights = weights / weights.sum()
        block = np.zeros(len(idx), dtype=float)
        block[finite] = weights
        probabilities.loc[idx] = block
    return probabilities


def score_frozen_sting_methods(
    candidate_pairs: pd.DataFrame,
    baselines: pd.DataFrame,
) -> pd.DataFrame:
    """Attach fixed, deterministic scores for the non-claiming evaluation sprint."""

    keys = ["dataset", "subdataset", "query_id", "candidate_window_bp", "candidate_gene_ensembl"]
    missing_candidates = set(CANDIDATE_COLUMNS).difference(candidate_pairs.columns)
    missing_baselines = set(BASELINE_COLUMNS).difference(baselines.columns)
    if missing_candidates:
        raise SchemaError(f"candidate pairs missing required columns: {sorted(missing_candidates)}")
    if missing_baselines:
        raise SchemaError(f"baselines missing required columns: {sorted(missing_baselines)}")
    values = candidate_pairs.merge(
        baselines,
        on=keys,
        how="left",
        validate="one_to_one",
    )
    values["label"] = values.label_status.astype(str).eq("positive").astype(int)
    values["assayed_for_metric"] = values.label_status.astype(str).isin(
        ["positive", "assayed_nonhit"]
    )
    degree = (
        values.groupby("candidate_gene_ensembl", dropna=False).query_id.nunique()
        if len(values)
        else pd.Series(dtype=float)
    )
    values["gene_degree_control_score"] = np.log1p(
        values.candidate_gene_ensembl.map(degree).fillna(0).astype(float)
    )
    values["assay_depth_control_score"] = values.ABC.notna().astype(float)
    values["distance_score"] = pd.to_numeric(values.inverse_distance, errors="coerce")
    values["abc_score"] = pd.to_numeric(values.ABC, errors="coerce")
    tier_base = {
        "direct_supported": 3.0,
        "promoter_tss_rescue": 2.0,
        "distance_rescue": 1.0,
        "unsupported_or_unassayed": 0.0,
    }
    values["tiered_direct_score"] = (
        values.candidate_tier.astype(str).map(tier_base).fillna(0.0)
        + 0.01 * values.abc_score.fillna(0.0)
        + 0.001 * values.distance_score.fillna(0.0)
    )
    score_columns = {
        "distance": "distance_score",
        "ABC": "abc_score",
        "tiered_direct": "tiered_direct_score",
        "gene_degree_control": "gene_degree_control_score",
        "assay_depth_control": "assay_depth_control_score",
    }
    for method, score_column in score_columns.items():
        values[f"{method}_probability"] = _normalize_by_query(values, score_column)
    return values


def _topk_recall_proxy(frame: pd.DataFrame, score_column: str, k: int) -> float:
    positive_queries = frame.groupby("query_id", sort=False).label.max()
    positive_queries = positive_queries.loc[positive_queries.eq(1)].index
    if len(positive_queries) == 0:
        return math.nan
    hits = 0
    evaluated = 0
    for query_id, group in frame.loc[frame.query_id.isin(positive_queries)].groupby(
        "query_id", sort=False
    ):
        scored = group.loc[pd.to_numeric(group[score_column], errors="coerce").notna()]
        if scored.empty:
            continue
        evaluated += 1
        top = scored.sort_values(score_column, ascending=False, kind="stable").head(k)
        hits += int(top.label.max() == 1)
    if evaluated == 0:
        return math.nan
    return hits / evaluated


def _metric_rows(scored: pd.DataFrame) -> pd.DataFrame:
    methods = {
        "distance": ("distance_score", "distance_probability"),
        "ABC": ("abc_score", "ABC_probability"),
        "tiered_direct": ("tiered_direct_score", "tiered_direct_probability"),
        "gene_degree_control": (
            "gene_degree_control_score",
            "gene_degree_control_probability",
        ),
        "assay_depth_control": (
            "assay_depth_control_score",
            "assay_depth_control_probability",
        ),
    }
    subsets = {
        "assayed_all": scored.assayed_for_metric,
        "assayed_abc_overlap": scored.assayed_for_metric & scored.abc_score.notna(),
    }
    rows: list[dict[str, Any]] = []
    for subset_name, mask in subsets.items():
        subset = scored.loc[mask].copy()
        if subset.empty:
            continue
        for method, (score_column, probability_column) in methods.items():
            if method == "ABC" and subset_name != "assayed_abc_overlap":
                continue
            valid = subset.loc[pd.to_numeric(subset[score_column], errors="coerce").notna()]
            rows.append(
                {
                    "subset": subset_name,
                    "method": method,
                    "pair_count": int(len(valid)),
                    "query_count": int(valid.query_id.nunique()),
                    "positive_pair_count": int(valid.label.sum()),
                    "assayed_nonhit_pair_count": int(
                        valid.label_status.astype(str).eq("assayed_nonhit").sum()
                    ),
                    "auprc": _safe_average_precision(valid.label, valid[score_column]),
                    "log_loss": _safe_log_loss(valid.label, valid[probability_column]),
                    "top1_recall_proxy": _topk_recall_proxy(valid, score_column, 1),
                    "top3_recall_proxy": _topk_recall_proxy(valid, score_column, 3),
                    "interpretation": (
                        "observed assayed pair metric"
                        if subset_name == "assayed_all"
                        else "ABC-overlap-only observed assayed pair metric"
                    ),
                }
            )
    return pd.DataFrame(rows)


def _bootstrap_delta_auprc(
    scored: pd.DataFrame,
    *,
    subset_mask: pd.Series,
    comparisons: Iterable[tuple[str, str, str]],
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    subset = scored.loc[subset_mask].copy()
    if subset.empty:
        return pd.DataFrame()
    groups = subset.query_id.astype(str).unique()
    if len(groups) == 0:
        return pd.DataFrame()
    group_indices = {
        group: np.flatnonzero(subset.query_id.astype(str).to_numpy() == group)
        for group in groups
    }
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for name, left_col, right_col in comparisons:
        valid = subset.loc[
            pd.to_numeric(subset[left_col], errors="coerce").notna()
            & pd.to_numeric(subset[right_col], errors="coerce").notna()
        ].copy()
        if valid.empty:
            rows.append(
                {
                    "comparison": name,
                    "point_delta_auprc": math.nan,
                    "ci95_low": math.nan,
                    "ci95_high": math.nan,
                    "valid_bootstrap_replicates": 0,
                    "query_count": 0,
                    "pair_count": 0,
                }
            )
            continue
        labels = valid.label.astype(int)
        point = _safe_average_precision(labels, valid[left_col]) - _safe_average_precision(
            labels, valid[right_col]
        )
        valid_groups = valid.query_id.astype(str).unique()
        valid_group_indices = {
            group: np.flatnonzero(valid.query_id.astype(str).to_numpy() == group)
            for group in valid_groups
        }
        left = pd.to_numeric(valid[left_col], errors="coerce").to_numpy(float)
        right = pd.to_numeric(valid[right_col], errors="coerce").to_numpy(float)
        y = valid.label.astype(int).to_numpy()
        deltas: list[float] = []
        for _ in range(replicates):
            sampled = rng.choice(valid_groups, size=len(valid_groups), replace=True)
            index = np.concatenate([valid_group_indices[group] for group in sampled])
            sampled_labels = pd.Series(y[index])
            if sampled_labels.nunique() < 2:
                continue
            delta = _safe_average_precision(
                sampled_labels,
                pd.Series(left[index]),
            ) - _safe_average_precision(
                sampled_labels,
                pd.Series(right[index]),
            )
            if np.isfinite(delta):
                deltas.append(float(delta))
        if deltas:
            ci_low, ci_high = np.quantile(np.asarray(deltas), [0.025, 0.975])
        else:
            ci_low = math.nan
            ci_high = math.nan
        rows.append(
            {
                "comparison": name,
                "point_delta_auprc": point,
                "ci95_low": float(ci_low) if np.isfinite(ci_low) else math.nan,
                "ci95_high": float(ci_high) if np.isfinite(ci_high) else math.nan,
                "valid_bootstrap_replicates": len(deltas),
                "query_count": int(valid.query_id.nunique()),
                "pair_count": int(len(valid)),
            }
        )
    # Keep variables referenced so static checks do not treat them as accidental.
    _ = group_indices
    return pd.DataFrame(rows)


def _candidate_explosion_summary(scored: pd.DataFrame) -> dict[str, Any]:
    if scored.empty:
        return {
            "candidate_explosion_mitigated": False,
            "reason": "empty_scored_table",
        }
    max_window = int(pd.to_numeric(scored.candidate_window_bp, errors="coerce").max())
    primary = scored.loc[scored.candidate_window_bp.eq(max_window)].copy()
    if primary.empty:
        primary = scored.copy()
    counts = primary.groupby("query_id", sort=False).candidate_gene_ensembl.nunique()
    retained = primary.loc[
        primary.candidate_tier.astype(str).isin(
            ["direct_supported", "promoter_tss_rescue", "distance_rescue"]
        )
    ]
    retained_counts = retained.groupby("query_id", sort=False).candidate_gene_ensembl.nunique()
    retained_counts = retained_counts.reindex(counts.index, fill_value=0)
    reduction = 1.0 - (retained_counts / counts.replace(0, np.nan))
    median_reduction = float(reduction.median()) if len(reduction) else math.nan
    direct_counts = primary.loc[
        primary.candidate_tier.astype(str).eq("direct_supported")
    ].groupby("query_id", sort=False).candidate_gene_ensembl.nunique()
    direct_counts = direct_counts.reindex(counts.index, fill_value=0)
    return {
        "primary_window_bp": max_window,
        "query_count": int(counts.size),
        "median_full_candidates_per_query": float(counts.median()),
        "median_retained_primary_candidates_per_query": float(retained_counts.median()),
        "median_direct_supported_candidates_per_query": float(direct_counts.median()),
        "median_candidate_reduction_fraction": median_reduction,
        "candidate_explosion_mitigated": bool(
            np.isfinite(median_reduction) and median_reduction >= 0.50
        ),
    }


def stop_go_from_evaluation(
    metrics: pd.DataFrame,
    bootstrap: pd.DataFrame,
    explosion: dict[str, Any],
) -> dict[str, Any]:
    def auprc(subset: str, method: str) -> float:
        rows = metrics.loc[metrics.subset.eq(subset) & metrics.method.eq(method), "auprc"]
        return float(rows.iloc[0]) if len(rows) else math.nan

    tiered = auprc("assayed_all", "tiered_direct")
    distance = auprc("assayed_all", "distance")
    degree = auprc("assayed_all", "gene_degree_control")
    depth = auprc("assayed_all", "assay_depth_control")
    tiered_abc = auprc("assayed_abc_overlap", "tiered_direct")
    abc = auprc("assayed_abc_overlap", "ABC")
    point_pass_controls = all(
        np.isfinite(value) and tiered > value for value in (distance, degree, depth)
    )
    abc_noninferior = (
        np.isfinite(tiered_abc)
        and np.isfinite(abc)
        and (tiered_abc - abc) >= -0.005
    )
    control_comparisons = {
        "tiered_direct_vs_distance",
        "tiered_direct_vs_gene_degree_control",
        "tiered_direct_vs_assay_depth_control",
    }
    ci_rows = bootstrap.loc[bootstrap.comparison.isin(control_comparisons)].copy()
    ci_pass_controls = (
        len(ci_rows) == len(control_comparisons)
        and ci_rows.ci95_low.notna().all()
        and bool(ci_rows.ci95_low.gt(0.0).all())
    )
    explosion_pass = bool(explosion.get("candidate_explosion_mitigated", False))
    if point_pass_controls and ci_pass_controls and abc_noninferior and explosion_pass:
        decision = "GO"
    elif point_pass_controls and explosion_pass:
        decision = "PARTIAL_GO"
    else:
        decision = "NO_GO"
    reasons: list[str] = []
    if not point_pass_controls:
        reasons.append("tiered_direct_does_not_beat_all_distance_degree_depth_controls")
    if not ci_pass_controls:
        reasons.append("grouped_bootstrap_ci_does_not_exclude_zero_for_all_controls")
    if not abc_noninferior:
        reasons.append("tiered_direct_not_noninferior_to_ABC_on_overlap")
    if not explosion_pass:
        reasons.append("candidate_explosion_not_sufficiently_mitigated")
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": now_utc(),
        "overall_decision": decision,
        "decision_scope": "pre_registered_non_claiming_feasibility_sprint",
        "point_estimates": {
            "assayed_all_tiered_direct_auprc": tiered,
            "assayed_all_distance_auprc": distance,
            "assayed_all_gene_degree_control_auprc": degree,
            "assayed_all_assay_depth_control_auprc": depth,
            "abc_overlap_tiered_direct_auprc": tiered_abc,
            "abc_overlap_ABC_auprc": abc,
        },
        "criteria": {
            "point_pass_controls": point_pass_controls,
            "ci_pass_controls": ci_pass_controls,
            "abc_noninferior_margin": -0.005,
            "abc_noninferior": abc_noninferior,
            "candidate_explosion_mitigated": explosion_pass,
        },
        "main_failure_reasons": reasons,
        "candidate_explosion": explosion,
        "global_softmax_comparator_status": "not_evaluated_no_training_by_design",
        "claim_boundary": {
            "no_training": True,
            "no_tuning": True,
            "no_recalibration": True,
            "no_threshold_selection": True,
            "no_paper_performance_claim": True,
            "false_assignment_interpretation": "not_evaluated_in_incomplete_label_setting",
        },
    }


def write_sting_evaluation_report(
    metrics: pd.DataFrame,
    bootstrap: pd.DataFrame,
    decision: dict[str, Any],
    output_dir: str | Path,
) -> None:
    root = Path(output_dir)
    metric_text = metrics.to_string(index=False) if len(metrics) else "No metrics computed."
    bootstrap_text = (
        bootstrap.to_string(index=False) if len(bootstrap) else "No bootstrap comparisons computed."
    )
    reasons = decision.get("main_failure_reasons", [])
    reason_text = "\n".join(f"- {reason}" for reason in reasons) if reasons else "- None."
    text = f"""# STING/beeSTING non-claiming evaluation sprint report

Decision: `{decision["overall_decision"]}`

Scope: `{decision["decision_scope"]}`

## Claim boundary

- No model training.
- No tuning or recalibration.
- No threshold selection.
- No paper-level performance conclusion.

## Metric table

```text
{metric_text}
```

## Grouped-bootstrap AUPRC deltas

```text
{bootstrap_text}
```

## Candidate explosion

```json
{json.dumps(decision["candidate_explosion"], indent=2, sort_keys=True)}
```

## Gate failure reasons

{reason_text}
"""
    (root / "sting_evaluation_report.md").write_text(text, encoding="utf-8")


def run_frozen_sting_evaluation(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    bootstrap_replicates: int = 500,
    seed: int = 20260625,
    freeze_id: str = "sting_beesting_v2_scaffold_20260625",
) -> dict[str, Any]:
    """Freeze the scaffold and run the locked non-claiming evaluation sprint."""

    root = Path(output_dir)
    freeze_manifest = freeze_benchmark_scaffold(root, freeze_id=freeze_id)
    write_evaluation_preregistration(root, freeze_manifest)
    candidates = pd.read_parquet(root / "sting_candidate_pairs.parquet")
    baselines = pd.read_parquet(root / "sting_baseline_scores.parquet")
    scored = score_frozen_sting_methods(candidates, baselines)
    scored.to_parquet(root / "sting_evaluation_scores.parquet", index=False)
    metrics = _metric_rows(scored)
    metrics.to_parquet(root / "sting_evaluation_metric_by_method.parquet", index=False)
    comparisons_all = (
        ("tiered_direct_vs_distance", "tiered_direct_score", "distance_score"),
        (
            "tiered_direct_vs_gene_degree_control",
            "tiered_direct_score",
            "gene_degree_control_score",
        ),
        (
            "tiered_direct_vs_assay_depth_control",
            "tiered_direct_score",
            "assay_depth_control_score",
        ),
    )
    comparisons_abc = (
        ("tiered_direct_vs_ABC", "tiered_direct_score", "abc_score"),
    )
    bootstrap_all = _bootstrap_delta_auprc(
        scored,
        subset_mask=scored.assayed_for_metric,
        comparisons=comparisons_all,
        replicates=bootstrap_replicates,
        seed=seed,
    )
    bootstrap_abc = _bootstrap_delta_auprc(
        scored,
        subset_mask=scored.assayed_for_metric & scored.abc_score.notna(),
        comparisons=comparisons_abc,
        replicates=bootstrap_replicates,
        seed=seed + 1,
    )
    bootstrap = pd.concat([bootstrap_all, bootstrap_abc], ignore_index=True)
    bootstrap.to_parquet(root / "sting_evaluation_grouped_bootstrap.parquet", index=False)
    explosion = _candidate_explosion_summary(scored)
    decision = stop_go_from_evaluation(metrics, bootstrap, explosion)
    decision["freeze_id"] = freeze_id
    decision["bootstrap_replicates_requested"] = bootstrap_replicates
    decision["random_seed"] = seed
    (root / "sting_evaluation_stop_go_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_sting_evaluation_report(metrics, bootstrap, decision, root)
    write_script_log(
        root,
        "08_run_sting_nonclaiming_evaluation",
        {
            "created_at_utc": now_utc(),
            "bootstrap_replicates": bootstrap_replicates,
            "seed": seed,
            "freeze_id": freeze_id,
            "decision": decision["overall_decision"],
            "no_training": True,
            "no_tuning": True,
        },
    )
    return decision


def write_readme(output_dir: str | Path) -> None:
    ensure_layout(output_dir)
    (Path(output_dir) / "README.md").write_text(
        "# 3D-RPFM v2 STING/beeSTING benchmark scaffold\n\n"
        "This directory contains a label feasibility audit and held-out benchmark scaffold. "
        "It is not a model-training or performance-claiming run.\n",
        encoding="utf-8",
    )


def write_provenance(output_dir: str | Path, *, command: list[str], inputs: dict[str, str]) -> None:
    ensure_layout(output_dir)
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": now_utc(),
        "command": command,
        "inputs": inputs,
        "no_training": True,
        "no_tuning": True,
        "no_threshold_selection": True,
        "raw_tar_download_policy": "forbidden_without_future_explicit_approval",
    }
    (Path(output_dir) / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_script_log(output_dir: str | Path, name: str, payload: dict[str, Any]) -> None:
    paths = ensure_layout(output_dir)
    (paths.logs / f"{name}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def copy_script_snapshot(output_dir: str | Path, script_path: str | Path) -> None:
    paths = ensure_layout(output_dir)
    source = Path(script_path)
    if source.exists():
        shutil.copy2(source, paths.scripts / source.name)


def copy_sting_workflow_script_snapshots(output_dir: str | Path) -> None:
    """Copy the STING benchmark wrapper scripts into the run output directory.

    These copies are provenance artifacts only. They make an emitted benchmark
    scaffold auditable without requiring the working tree to remain unchanged.
    """

    repo_root = Path(__file__).resolve().parents[3]
    scripts_dir = repo_root / "workflow" / "scripts"
    for script_name in (
        "00_discover_sting_resources.py",
        "01_parse_sting_labels.py",
        "02_harmonize_sting_coordinates_and_genes.py",
        "03_build_sting_candidate_universe.py",
        "04_attach_sting_baselines.py",
        "05_compute_sting_qc_metrics.py",
        "06_gate_sting_benchmark_readiness.py",
        "07_freeze_sting_benchmark.py",
        "08_run_sting_nonclaiming_evaluation.py",
        "run_sting_benchmark_scaffold.py",
    ):
        copy_script_snapshot(output_dir, scripts_dir / script_name)


def run_scaffold(
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    label_files: Iterable[str | Path] = (),
    promoters_path: str | Path | None = None,
    gencode_gtf: str | Path | None = None,
    hgnc_path: str | Path | None = None,
    chain_path: str | Path | None = None,
    abc_manifest_path: str | Path | None = DEFAULT_NASSER_ABC_MANIFEST,
    abc_biosamples: Iterable[str] = DEFAULT_STING_ABC_BIOSAMPLES,
    command: list[str] | None = None,
) -> dict[str, Any]:
    paths = ensure_layout(output_dir)
    if any(paths.output_dir.iterdir()):
        allowed = {"downloads", "logs", "qc", "scripts"}
        existing = {path.name for path in paths.output_dir.iterdir()}
        if not existing.issubset(allowed):
            raise FileExistsError(f"STING benchmark output already exists: {paths.output_dir}")
    write_readme(paths.output_dir)
    manifest = build_resource_manifest()
    manifest = download_manifest_small_files(manifest, paths.output_dir)
    write_data_manifest(manifest, paths.output_dir)
    effective_label_files = list(label_files)
    if not effective_label_files:
        effective_label_files = default_label_files_from_manifest(manifest)
    registry = parse_label_tables(effective_label_files)
    registry, gene_qc, liftover_qc = harmonize_coordinates_and_genes(
        registry,
        gencode_gtf=gencode_gtf,
        hgnc_path=hgnc_path,
        chain_path=chain_path,
    )
    write_harmonized_outputs(registry, gene_qc, liftover_qc, paths.output_dir)
    queries = queries_from_registry(registry)
    write_queries(queries, paths.output_dir)
    if promoters_path is not None and Path(promoters_path).exists():
        promoters = pd.read_parquet(promoters_path)
    else:
        promoters = _empty_frame(["chrom", "tss", "gene_id", "hgnc_symbol"])
    if promoters.empty:
        candidates = build_candidate_universe_from_assayed_pairs(registry)
    else:
        candidates = build_candidate_universe(registry, promoters)
    write_candidate_universe(candidates, paths.output_dir)
    baselines = attach_baselines(candidates)
    if abc_manifest_path is not None and Path(abc_manifest_path).exists():
        baselines, abc_audit = attach_nasser_abc_baseline(
            baselines,
            candidates,
            liftover_qc_path=paths.qc / "liftover_qc.tsv",
            abc_manifest_path=abc_manifest_path,
            biosamples=abc_biosamples,
        )
    else:
        abc_audit = {
            "status": "missing_abc_manifest",
            "abc_manifest_path": str(abc_manifest_path) if abc_manifest_path else "",
            "abc_nonmissing_pairs": 0,
        }
    candidates = update_candidate_tiers_from_baselines(candidates, baselines)
    write_candidate_universe(candidates, paths.output_dir)
    write_baselines(baselines, paths.output_dir)
    metrics = candidate_universe_metrics(registry, candidates)
    write_candidate_metrics(metrics, paths.output_dir)
    decision = gate_benchmark_readiness(registry, candidates, baselines)
    write_gate_decision(decision, paths.output_dir)
    write_report(manifest, registry, metrics, decision, paths.output_dir)
    write_provenance(
        paths.output_dir,
        command=command or [],
        inputs={
            "GSE171452_supplementary_ftp": DEFAULT_SUPPLEMENT_URL,
            "PMC_article": DEFAULT_PMC_ARTICLE_URL,
            "label_files": ";".join(str(path) for path in effective_label_files),
            "promoters_path": str(promoters_path) if promoters_path else "",
            "gencode_gtf": str(gencode_gtf) if gencode_gtf else "",
            "hgnc_path": str(hgnc_path) if hgnc_path else "",
            "chain_path": str(chain_path) if chain_path else "",
            "abc_manifest_path": str(abc_manifest_path) if abc_manifest_path else "",
            "abc_biosamples": ";".join(str(value) for value in abc_biosamples),
            "abc_audit_status": str(abc_audit.get("status")),
        },
    )
    copy_sting_workflow_script_snapshots(paths.output_dir)
    return decision
