from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import norm

from rpfm.contracts.schema import SCHEMA_VERSION


@dataclass(frozen=True)
class SumstatsProfile:
    accession: str
    sample_size: int
    ancestry: str
    chromosome: str
    position: str
    effect_allele: str
    other_allele: str
    effect_allele_frequency: str
    beta: str
    standard_error: str
    p_value: str
    variant_id: str | None = None
    source_variant: str | None = None
    info: str | None = None
    source_r2: str | None = None
    source_neglog10p: str | None = None

    @property
    def required_columns(self) -> tuple[str, ...]:
        values = (
            self.chromosome,
            self.position,
            self.effect_allele,
            self.other_allele,
            self.effect_allele_frequency,
            self.beta,
            self.standard_error,
            self.p_value,
            self.variant_id,
            self.source_variant,
            self.info,
            self.source_r2,
            self.source_neglog10p,
        )
        return tuple(value for value in values if value is not None)


PROFILES: dict[str, SumstatsProfile] = {
    "GCST90002316": SumstatsProfile(
        accession="GCST90002316",
        sample_size=524_923,
        ancestry="EUR",
        chromosome="chromosome",
        position="base_pair_location",
        effect_allele="effect_allele",
        other_allele="other_allele",
        effect_allele_frequency="effect_allele_frequency",
        beta="beta",
        standard_error="standard_error",
        p_value="p_value",
    ),
    "GCST90002357": SumstatsProfile(
        accession="GCST90002357",
        sample_size=542_827,
        ancestry="EUR",
        chromosome="chromosome",
        position="base_pair_location",
        effect_allele="effect_allele",
        other_allele="other_allele",
        effect_allele_frequency="effect_allele_frequency",
        beta="beta",
        standard_error="standard_error",
        p_value="p_value",
    ),
    "GCST90002388": SumstatsProfile(
        accession="GCST90002388",
        sample_size=408_112,
        ancestry="British",
        chromosome="chromosome",
        position="base_pair_location",
        effect_allele="effect_allele",
        other_allele="other_allele",
        effect_allele_frequency="effect_allele_frequency",
        beta="beta",
        standard_error="standard_error",
        p_value="p_value",
        variant_id="variant_id",
        source_variant="VARIANT",
        info="INFO",
        source_r2="R2",
        source_neglog10p="MLOG10P",
    ),
    "GCST90002402": SumstatsProfile(
        accession="GCST90002402",
        sample_size=408_112,
        ancestry="British",
        chromosome="chromosome",
        position="base_pair_location",
        effect_allele="effect_allele",
        other_allele="other_allele",
        effect_allele_frequency="effect_allele_frequency",
        beta="beta",
        standard_error="standard_error",
        p_value="p_value",
        variant_id="variant_id",
        source_variant="VARIANT",
        info="INFO",
        source_r2="R2",
        source_neglog10p="MLOG10P",
    ),
}


CANONICAL_SCHEMA = pa.schema(
    [
        pa.field("accession", pa.string(), nullable=False),
        pa.field("source_variant_id", pa.string()),
        pa.field("source_variant_label", pa.string()),
        pa.field("source_ref", pa.string()),
        pa.field("source_alt", pa.string()),
        pa.field("source_ref_alt_status", pa.string(), nullable=False),
        pa.field("source_variant_key", pa.string(), nullable=False),
        pa.field("chrom", pa.string(), nullable=False),
        pa.field("pos", pa.int64()),
        pa.field("effect_allele", pa.string()),
        pa.field("other_allele", pa.string()),
        pa.field("effect_allele_frequency", pa.float64()),
        pa.field("minor_allele_frequency", pa.float64()),
        pa.field("beta", pa.float64()),
        pa.field("standard_error", pa.float64()),
        pa.field("z", pa.float64()),
        pa.field("p_value", pa.float64()),
        pa.field("neglog10p", pa.float64()),
        pa.field("pz_delta_log10", pa.float64()),
        pa.field("source_info", pa.float64()),
        pa.field("source_r2_variance_explained", pa.float64()),
        pa.field("info_status", pa.string(), nullable=False),
        pa.field("sample_size", pa.int64(), nullable=False),
        pa.field("ancestry", pa.string(), nullable=False),
        pa.field("genome_build", pa.string(), nullable=False),
        pa.field("is_autosomal", pa.bool_(), nullable=False),
        pa.field("is_mhc", pa.bool_(), nullable=False),
        pa.field("is_palindromic", pa.bool_(), nullable=False),
        pa.field("is_indel", pa.bool_(), nullable=False),
        pa.field("source_duplicate", pa.bool_(), nullable=False),
        pa.field("stage1_pass", pa.bool_(), nullable=False),
        pa.field("primary_analysis_pass", pa.bool_(), nullable=False),
        pa.field("qc_reasons", pa.string(), nullable=False),
    ],
    metadata={
        b"rpfm_table": b"stage1_sumstats_qc",
        b"rpfm_schema_version": SCHEMA_VERSION.encode("utf-8"),
        b"source_genome_build": b"GRCh37",
    },
)


def get_profile(accession: str) -> SumstatsProfile:
    try:
        return PROFILES[accession]
    except KeyError as exc:
        raise ValueError(f"unsupported sumstats accession: {accession}") from exc


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _normalize_chromosome(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip().str.replace(r"^chr", "", regex=True).str.upper()
    return values.replace({"M": "MT", "23": "X", "24": "Y"}).fillna("NA")


def _canonicalize(frame: pd.DataFrame, profile: SumstatsProfile) -> pd.DataFrame:
    chrom = _normalize_chromosome(frame[profile.chromosome])
    pos = _numeric(frame, profile.position).round().astype("Int64")
    effect = frame[profile.effect_allele].astype("string").str.strip().str.upper()
    other = frame[profile.other_allele].astype("string").str.strip().str.upper()
    eaf = _numeric(frame, profile.effect_allele_frequency)
    beta = _numeric(frame, profile.beta)
    se = _numeric(frame, profile.standard_error)
    p_value = _numeric(frame, profile.p_value)
    source_id = (
        frame[profile.variant_id].astype("string").replace({"": pd.NA})
        if profile.variant_id
        else pd.Series(pd.array([pd.NA] * len(frame), dtype="string"), index=frame.index)
    )
    source_label = (
        frame[profile.source_variant].astype("string").replace({"": pd.NA})
        if profile.source_variant
        else pd.Series(pd.array([pd.NA] * len(frame), dtype="string"), index=frame.index)
    )
    if profile.source_variant:
        parsed = source_label.str.extract(
            r"^[^:]+:\d+(?:_|:)([ACGT]+)(?:_|:)([ACGT]+)$", expand=True
        )
        source_ref = parsed[0].astype("string")
        source_alt = parsed[1].astype("string")
        source_ref_alt_status = pd.Series(
            np.where(source_ref.notna() & source_alt.notna(), "provided", "parse_failed"),
            index=frame.index,
            dtype="string",
        )
    else:
        source_ref = pd.Series(pd.array([pd.NA] * len(frame), dtype="string"), index=frame.index)
        source_alt = pd.Series(pd.array([pd.NA] * len(frame), dtype="string"), index=frame.index)
        source_ref_alt_status = pd.Series("not_provided", index=frame.index, dtype="string")
    info = (
        _numeric(frame, profile.info)
        if profile.info
        else pd.Series(np.nan, index=frame.index, dtype="float64")
    )
    source_r2 = (
        _numeric(frame, profile.source_r2)
        if profile.source_r2
        else pd.Series(np.nan, index=frame.index, dtype="float64")
    )
    source_neglog10p = (
        _numeric(frame, profile.source_neglog10p)
        if profile.source_neglog10p
        else pd.Series(np.nan, index=frame.index, dtype="float64")
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        z = beta / se
        calculated_neglog10p = -math.log10(2.0) - norm.logsf(np.abs(z)) / math.log(10.0)
        p_neglog10 = -np.log10(p_value.where(p_value > 0.0))
    neglog10p = source_neglog10p.where(source_neglog10p.notna(), p_neglog10)
    neglog10p = neglog10p.where(neglog10p.notna(), calculated_neglog10p)
    pz_delta = (neglog10p - calculated_neglog10p).abs()
    maf = np.minimum(eaf, 1.0 - eaf)

    key = (
        chrom.astype("string")
        + ":"
        + pos.astype("string")
        + ":"
        + other.fillna("NA")
        + ":"
        + effect.fillna("NA")
    )

    return pd.DataFrame(
        {
            "accession": profile.accession,
            "source_variant_id": source_id,
            "source_variant_label": source_label,
            "source_ref": source_ref,
            "source_alt": source_alt,
            "source_ref_alt_status": source_ref_alt_status,
            "source_variant_key": key,
            "chrom": chrom,
            "pos": pos,
            "effect_allele": effect,
            "other_allele": other,
            "effect_allele_frequency": eaf,
            "minor_allele_frequency": maf,
            "beta": beta,
            "standard_error": se,
            "z": z,
            "p_value": p_value,
            "neglog10p": neglog10p,
            "pz_delta_log10": pz_delta,
            "source_info": info,
            "source_r2_variance_explained": source_r2,
            "info_status": "measured" if profile.info else "source_qc_only",
            "sample_size": profile.sample_size,
            "ancestry": profile.ancestry,
            "genome_build": "GRCh37",
        }
    )


def _iter_canonical_chunks(
    input_path: Path, profile: SumstatsProfile, chunk_size: int
) -> Iterator[pd.DataFrame]:
    reader = pd.read_csv(
        input_path,
        sep="\t",
        compression="infer",
        usecols=list(profile.required_columns),
        chunksize=chunk_size,
        low_memory=False,
    )
    pending: pd.DataFrame | None = None
    for raw in reader:
        canonical = _canonicalize(raw, profile)
        if pending is not None:
            canonical = pd.concat([pending, canonical], ignore_index=True)
        if canonical.empty:
            continue
        last_key = canonical["source_variant_key"].iloc[-1]
        trailing_values = canonical["source_variant_key"].eq(last_key).to_numpy(dtype=bool)
        trailing_count = 0
        for value in trailing_values[::-1]:
            if not value:
                break
            trailing_count += 1
        trailing_start = len(canonical) - trailing_count
        pending = canonical.iloc[trailing_start:].copy()
        ready = canonical.iloc[:trailing_start].copy()
        if not ready.empty:
            yield ready
    if pending is not None and not pending.empty:
        yield pending


def _apply_qc(
    frame: pd.DataFrame,
    *,
    maf_threshold: float,
    info_threshold: float,
    max_pz_delta_log10: float,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    autosomes = {str(value) for value in range(1, 23)}
    is_autosomal = frame["chrom"].isin(autosomes)
    valid_position = frame["pos"].notna() & frame["pos"].gt(0)
    valid_sequence_alleles = (
        frame["effect_allele"].str.fullmatch(r"[ACGT]+", na=False)
        & frame["other_allele"].str.fullmatch(r"[ACGT]+", na=False)
        & frame["effect_allele"].ne(frame["other_allele"])
    )
    allele_pair = frame["effect_allele"] + frame["other_allele"]
    is_symbolic_indel = allele_pair.isin(["ID", "DI"])
    source_ref_alt_provided = frame["source_ref_alt_status"].eq("provided")
    source_pair_matches = (
        (
            frame["source_ref"].eq(frame["effect_allele"])
            & frame["source_alt"].eq(frame["other_allele"])
        )
        | (
            frame["source_ref"].eq(frame["other_allele"])
            & frame["source_alt"].eq(frame["effect_allele"])
        )
    )
    valid_effect = (
        np.isfinite(frame["beta"])
        & np.isfinite(frame["standard_error"])
        & frame["standard_error"].gt(0.0)
        & np.isfinite(frame["z"])
    )
    valid_p = frame["p_value"].between(0.0, 1.0, inclusive="both") & np.isfinite(
        frame["neglog10p"]
    )
    valid_frequency = frame["effect_allele_frequency"].between(
        0.0, 1.0, inclusive="both"
    )
    maf_pass = frame["minor_allele_frequency"].ge(maf_threshold)
    info_measured = frame["info_status"].eq("measured")
    info_pass = (~info_measured) | (
        np.isfinite(frame["source_info"])
        & frame["source_info"].ge(info_threshold)
        & frame["source_info"].le(1.0)
    )
    pz_pass = np.isfinite(frame["pz_delta_log10"]) & frame["pz_delta_log10"].le(
        max_pz_delta_log10
    )
    duplicate = frame["source_variant_key"].duplicated(keep=False)

    is_palindromic = allele_pair.isin(["AT", "TA", "CG", "GC"])
    is_indel = (
        is_symbolic_indel
        | frame["effect_allele"].str.len().ne(1)
        | frame["other_allele"].str.len().ne(1)
    )
    is_mhc = frame["chrom"].eq("6") & frame["pos"].between(25_000_000, 34_000_000)

    failures = {
        "non_autosomal": ~is_autosomal,
        "invalid_position": ~valid_position,
        "invalid_allele": ~(valid_sequence_alleles | is_symbolic_indel),
        "unresolvable_symbolic_indel": is_symbolic_indel,
        "source_ref_alt_parse_failed": frame["source_ref_alt_status"].eq("parse_failed"),
        "source_ref_alt_allele_mismatch": source_ref_alt_provided & ~source_pair_matches,
        "invalid_effect_or_se": ~valid_effect,
        "invalid_p_value": ~valid_p,
        "invalid_frequency": ~valid_frequency,
        "maf_below_threshold": ~maf_pass,
        "info_below_threshold": ~info_pass,
        "p_z_mismatch": ~pz_pass,
        "duplicate_source_key": duplicate,
    }
    stage1_pass = ~np.logical_or.reduce([values.to_numpy() for values in failures.values()])
    primary_pass = stage1_pass & ~is_mhc.to_numpy()

    reason_names = np.full(len(frame), "", dtype=object)
    for name, failed in failures.items():
        mask = failed.to_numpy()
        reason_names[mask] = np.where(
            reason_names[mask] == "", name, reason_names[mask] + ";" + name
        )

    result = frame.copy()
    result["is_autosomal"] = is_autosomal.to_numpy(dtype=bool)
    result["is_mhc"] = is_mhc.to_numpy(dtype=bool)
    result["is_palindromic"] = is_palindromic.to_numpy(dtype=bool)
    result["is_indel"] = is_indel.to_numpy(dtype=bool)
    result["source_duplicate"] = duplicate.to_numpy(dtype=bool)
    result["stage1_pass"] = stage1_pass
    result["primary_analysis_pass"] = primary_pass
    result["qc_reasons"] = reason_names
    return result, failures


def qc_sumstats_file(
    input_path: str | Path,
    output_path: str | Path,
    report_path: str | Path,
    *,
    accession: str,
    maf_threshold: float = 0.01,
    info_threshold: float = 0.80,
    max_pz_delta_log10: float = 1.0,
    pz_warning_delta_log10: float = 0.20,
    chunk_size: int = 500_000,
) -> dict[str, object]:
    profile = get_profile(accession)
    source = Path(input_path)
    output = Path(output_path)
    report = Path(report_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite QC output: {output}")
    if report.exists():
        raise FileExistsError(f"refusing to overwrite QC report: {report}")

    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    if partial.exists():
        partial.unlink()

    writer = pq.ParquetWriter(partial, CANONICAL_SCHEMA, compression="zstd")
    totals: Counter[str] = Counter()
    exclusions: Counter[str] = Counter()
    by_chromosome: defaultdict[str, Counter[str]] = defaultdict(Counter)
    try:
        for canonical in _iter_canonical_chunks(source, profile, chunk_size):
            checked, failures = _apply_qc(
                canonical,
                maf_threshold=maf_threshold,
                info_threshold=info_threshold,
                max_pz_delta_log10=max_pz_delta_log10,
            )
            totals["rows"] += len(checked)
            totals["stage1_pass"] += int(checked["stage1_pass"].sum())
            totals["primary_analysis_pass"] += int(checked["primary_analysis_pass"].sum())
            totals["mhc"] += int(checked["is_mhc"].sum())
            totals["palindromic"] += int(checked["is_palindromic"].sum())
            totals["indel"] += int(checked["is_indel"].sum())
            totals["pz_warning"] += int(
                checked["pz_delta_log10"].gt(pz_warning_delta_log10).sum()
            )
            for name, values in failures.items():
                exclusions[name] += int(values.sum())
            for chrom, group in checked.groupby("chrom", dropna=False):
                by_chromosome[str(chrom)]["rows"] += len(group)
                by_chromosome[str(chrom)]["stage1_pass"] += int(group["stage1_pass"].sum())
                by_chromosome[str(chrom)]["primary_analysis_pass"] += int(
                    group["primary_analysis_pass"].sum()
                )
            table = pa.Table.from_pandas(checked, schema=CANONICAL_SCHEMA, preserve_index=False)
            writer.write_table(table)
    except Exception:
        writer.close()
        if partial.exists():
            partial.unlink()
        raise
    else:
        writer.close()
        os.replace(partial, output)

    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "accession": accession,
        "input_path": str(source.resolve()),
        "input_size_bytes": source.stat().st_size,
        "output_path": str(output.resolve()),
        "profile": asdict(profile),
        "thresholds": {
            "maf": maf_threshold,
            "info": info_threshold if profile.info else None,
            "max_pz_delta_log10": max_pz_delta_log10,
            "pz_warning_delta_log10": pz_warning_delta_log10,
            "mhc_grch37": "chr6:25000000-34000000",
        },
        "totals": dict(totals),
        "exclusion_counts_nonexclusive": dict(exclusions),
        "by_chromosome": {key: dict(value) for key, value in sorted(by_chromosome.items())},
        "notes": [
            "source_r2_variance_explained is not an imputation quality metric",
            "reason counts are nonexclusive",
            "MHC is retained in stage1_pass but excluded from primary_analysis_pass",
            "palindromic variants await LD allele-frequency resolution",
            "sequence-resolved indels await reference normalization and liftover",
            "I/D symbolic indels without sequence alleles are excluded as unresolvable",
        ],
    }
    report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
