from __future__ import annotations

import json
import os
import re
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
class V44MpraOverlapConfig:
    mpra_registry: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/"
        "v4_3_mpra_variant_effect_denominator_rescue_20260629/"
        "v4_3_mpravardb_variant_effect_registry.parquet"
    )
    signal_alpha: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/finemap/"
        "polyfun_ukbb_schema2/pilot_20260623/signal_alpha.parquet"
    )
    candidate_universe: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629/"
        "v4_candidate_universe.parquet"
    )
    abc_overlap_registry: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/v4_1_identifiability_data_rescue_20260629/"
        "v4_1_abc_overlap_pair_registry.parquet"
    )
    sting_queries: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/v2_sting_benchmark_20260625/"
        "sting_queries.parquet"
    )
    sting_pairs: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/v2_sting_benchmark_20260625/"
        "sting_candidate_pairs.parquet"
    )
    output_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/v4_4_mpra_overlap_audit_20260629"
    )
    random_seed: int = 20260629
    min_direct_supported_positive_delta: int = 50
    min_direct_supported_nonhit_delta: int = 200
    min_candidate_query_fraction_delta: float = 0.05


def _read_frame(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    separator = "\t" if path.suffix in {".tsv", ".txt"} else ","
    return pd.read_csv(path, sep=separator)


def _norm_chrom(value: object) -> str:
    text = str(value)
    return text if text.startswith("chr") else f"chr{text}"


def _normalize_variant_id(value: object) -> str:
    text = str(value)
    if not text or text == "nan":
        return ""
    text = text.replace("_", ":")
    parts = text.split(":")
    if len(parts) == 4 and not parts[0].startswith("chr"):
        parts[0] = f"chr{parts[0]}"
        return ":".join(parts)
    if len(parts) == 4:
        return text
    return text


def _parse_interval_id(value: object) -> tuple[str, int, int] | None:
    text = str(value)
    match = re.match(r"^(chr[0-9XYM]+):(\d+)-(\d+)$", text)
    if not match:
        return None
    start = int(match.group(2))
    end = int(match.group(3))
    return match.group(1), start, end


def _interval_frame_from_columns(
    frame: pd.DataFrame,
    *,
    id_col: str,
    chrom_col: str | None = None,
    start_col: str | None = None,
    end_col: str | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if chrom_col and start_col and end_col and {chrom_col, start_col, end_col}.issubset(frame.columns):
        for row in frame[[id_col, chrom_col, start_col, end_col]].drop_duplicates().itertuples(index=False):
            rows.append(
                {
                    "query_id": getattr(row, id_col),
                    "chrom": _norm_chrom(getattr(row, chrom_col)),
                    "start": int(getattr(row, start_col)),
                    "end": int(getattr(row, end_col)),
                }
            )
    else:
        for value in frame[id_col].dropna().drop_duplicates():
            parsed = _parse_interval_id(value)
            if parsed is None:
                continue
            chrom, start, end = parsed
            rows.append({"query_id": value, "chrom": chrom, "start": start, "end": end})
    return pd.DataFrame(rows)


def _prepare_mpra(mpra: pd.DataFrame) -> pd.DataFrame:
    required = {"chrom", "pos_1based", "variant_id_grch38", "label_status", "cell_line"}
    missing = sorted(required.difference(mpra.columns))
    if missing:
        raise ValueError("MPRA registry missing required columns: " + ", ".join(missing))
    out = mpra.loc[
        mpra["variant_id_grch38"].astype(str).ne("")
        & mpra["label_status"].isin(["positive", "assayed_nonhit"])
    ].copy()
    out["chrom_norm"] = out["chrom"].map(_norm_chrom)
    out["pos_1based"] = pd.to_numeric(out["pos_1based"], errors="coerce").astype("Int64")
    out["variant_id_norm"] = out["variant_id_grch38"].map(_normalize_variant_id)
    return out.dropna(subset=["pos_1based"])


def _overlap_intervals_with_mpra(
    intervals: pd.DataFrame,
    mpra: pd.DataFrame,
    *,
    query_prefix: str,
) -> pd.DataFrame:
    if intervals.empty or mpra.empty:
        return pd.DataFrame(
            columns=[
                "query_id",
                "mpra_record_count",
                "mpra_unique_variant_count",
                "mpra_positive_record_count",
                "mpra_nonhit_record_count",
                "mpra_cell_lines",
            ]
        )
    rows: list[pd.DataFrame] = []
    mpra_small = mpra.loc[
        :,
        ["chrom_norm", "pos_1based", "variant_id_norm", "label_status", "cell_line"],
    ].copy()
    for chrom, sub_intervals in intervals.groupby("chrom", dropna=False):
        mpra_chrom = mpra_small.loc[mpra_small["chrom_norm"] == chrom].copy()
        if mpra_chrom.empty:
            continue
        merged = sub_intervals.merge(mpra_chrom, left_on="chrom", right_on="chrom_norm", how="inner")
        merged = merged.loc[
            (merged["pos_1based"].astype(int) >= merged["start"].astype(int))
            & (merged["pos_1based"].astype(int) <= merged["end"].astype(int))
        ]
        if not merged.empty:
            rows.append(merged)
    if not rows:
        return pd.DataFrame(
            columns=[
                "query_id",
                "mpra_record_count",
                "mpra_unique_variant_count",
                "mpra_positive_record_count",
                "mpra_nonhit_record_count",
                "mpra_cell_lines",
            ]
        )
    hits = pd.concat(rows, ignore_index=True)
    summary = (
        hits.groupby("query_id", dropna=False)
        .agg(
            mpra_record_count=("variant_id_norm", "size"),
            mpra_unique_variant_count=("variant_id_norm", "nunique"),
            mpra_positive_record_count=("label_status", lambda x: int((x == "positive").sum())),
            mpra_nonhit_record_count=("label_status", lambda x: int((x == "assayed_nonhit").sum())),
            mpra_cell_lines=("cell_line", lambda x: ";".join(sorted(set(map(str, x)))[:20])),
        )
        .reset_index()
    )
    summary["query_source"] = query_prefix
    return summary


def _signal_overlap(signal_alpha: pd.DataFrame, mpra: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    signal = signal_alpha.loc[
        :,
        [
            "locus_id",
            "signal_id",
            "variant_id_grch38",
            "alpha_retained_norm",
            "variant_pip",
            "cs_member",
        ],
    ].copy()
    signal["variant_id_norm"] = signal["variant_id_grch38"].map(_normalize_variant_id)
    mpra_variant = (
        mpra.groupby("variant_id_norm", dropna=False)
        .agg(
            mpra_record_count=("variant_id_norm", "size"),
            mpra_positive_record_count=("label_status", lambda x: int((x == "positive").sum())),
            mpra_nonhit_record_count=("label_status", lambda x: int((x == "assayed_nonhit").sum())),
            mpra_cell_lines=("cell_line", lambda x: ";".join(sorted(set(map(str, x)))[:20])),
        )
        .reset_index()
    )
    hits = signal.merge(mpra_variant, on="variant_id_norm", how="inner")
    by_signal = (
        signal.groupby(["locus_id", "signal_id"], dropna=False)
        .agg(
            signal_variant_count=("variant_id_norm", "nunique"),
            retained_alpha_mass_total=("alpha_retained_norm", "sum"),
            max_variant_pip=("variant_pip", "max"),
        )
        .reset_index()
    )
    hit_summary = (
        hits.groupby(["locus_id", "signal_id"], dropna=False)
        .agg(
            mpra_exact_variant_count=("variant_id_norm", "nunique"),
            mpra_exact_alpha_mass=("alpha_retained_norm", "sum"),
            mpra_exact_max_pip=("variant_pip", "max"),
            mpra_positive_record_count=("mpra_positive_record_count", "sum"),
            mpra_nonhit_record_count=("mpra_nonhit_record_count", "sum"),
        )
        .reset_index()
    )
    by_signal = by_signal.merge(hit_summary, on=["locus_id", "signal_id"], how="left").fillna(
        {
            "mpra_exact_variant_count": 0,
            "mpra_exact_alpha_mass": 0.0,
            "mpra_exact_max_pip": 0.0,
            "mpra_positive_record_count": 0,
            "mpra_nonhit_record_count": 0,
        }
    )
    by_signal["mpra_exact_variant_fraction"] = (
        by_signal["mpra_exact_variant_count"] / by_signal["signal_variant_count"]
    )
    return hits, by_signal


def _coverage_summary(
    *,
    candidate: pd.DataFrame,
    abc: pd.DataFrame,
    candidate_hits: pd.DataFrame,
    sting_pairs: pd.DataFrame,
    sting_hits: pd.DataFrame,
) -> pd.DataFrame:
    candidate_queries = candidate[["variant_id"]].drop_duplicates().rename(columns={"variant_id": "query_id"})
    support_mask = pd.Series(False, index=candidate.index)
    for column in ["abc_available", "re2g_available", "contact_available", "variant_effect_available"]:
        if column in candidate.columns:
            support_mask = support_mask | candidate[column].fillna(False).astype(bool)
    candidate_supported_before = set(candidate.loc[support_mask, "variant_id"].astype(str))
    candidate_abc = abc.loc[abc["abc_available"].astype(bool), "query_id"].drop_duplicates()
    candidate_re2g = candidate.loc[
        candidate.get("re2g_available", False).fillna(False).astype(bool), "variant_id"
    ].drop_duplicates()
    candidate_supported_before = candidate_supported_before.union(set(candidate_abc.astype(str)))
    candidate_supported_before = candidate_supported_before.union(set(candidate_re2g.astype(str)))
    mpra_candidate_queries = set(candidate_hits["query_id"].astype(str))
    candidate_rows = [
        {
            "scope": "v4_candidate_queries",
            "query_count": int(len(candidate_queries)),
            "direct_supported_before_count": int(len(candidate_supported_before)),
            "abc_supported_query_count": int(candidate_abc.nunique()),
            "re2g_supported_query_count": int(candidate_re2g.nunique()),
            "mpra_overlap_query_count": int(len(mpra_candidate_queries)),
        }
    ]
    candidate_rows[0]["direct_supported_after_mpra_count"] = int(
        len(candidate_supported_before.union(mpra_candidate_queries))
    )
    candidate_rows[0]["mpra_delta_count"] = (
        candidate_rows[0]["direct_supported_after_mpra_count"]
        - candidate_rows[0]["direct_supported_before_count"]
    )
    candidate_rows[0]["mpra_delta_fraction"] = (
        candidate_rows[0]["mpra_delta_count"] / candidate_rows[0]["query_count"]
        if candidate_rows[0]["query_count"]
        else 0.0
    )

    sting_supervised = sting_pairs.loc[
        sting_pairs["label_status"].isin(["positive", "assayed_nonhit"])
    ].copy()
    sting_query_label = (
        sting_supervised.groupby("query_id", dropna=False)
        .agg(
            has_positive=("label_status", lambda x: bool((x == "positive").any())),
            has_nonhit=("label_status", lambda x: bool((x == "assayed_nonhit").any())),
        )
        .reset_index()
    )
    mpra_sting = set(sting_hits["query_id"].astype(str))
    sting_direct_before = set(
        sting_pairs.loc[sting_pairs["candidate_tier"].eq("direct_supported"), "query_id"].astype(str)
    )
    positives_added = int(
        sting_query_label.loc[
            sting_query_label["query_id"].astype(str).isin(mpra_sting)
            & sting_query_label["has_positive"],
            "query_id",
        ].nunique()
    )
    nonhits_added = int(
        sting_query_label.loc[
            sting_query_label["query_id"].astype(str).isin(mpra_sting)
            & sting_query_label["has_nonhit"],
            "query_id",
        ].nunique()
    )
    candidate_rows.append(
        {
            "scope": "sting_queries",
            "query_count": int(sting_pairs["query_id"].nunique()),
            "direct_supported_before_count": int(len(sting_direct_before)),
            "abc_supported_query_count": pd.NA,
            "re2g_supported_query_count": pd.NA,
            "mpra_overlap_query_count": int(len(mpra_sting)),
            "direct_supported_after_mpra_count": int(len(sting_direct_before.union(mpra_sting))),
            "mpra_delta_count": int(len(sting_direct_before.union(mpra_sting)) - len(sting_direct_before)),
            "mpra_delta_fraction": float(
                (len(sting_direct_before.union(mpra_sting)) - len(sting_direct_before))
                / max(1, sting_pairs["query_id"].nunique())
            ),
            "mpra_overlap_positive_query_count": positives_added,
            "mpra_overlap_nonhit_query_count": nonhits_added,
        }
    )
    return pd.DataFrame(candidate_rows)


def _freeze_output_manifest(output: Path, schema_version: str) -> None:
    freeze_path = output / "v4_4_freeze_manifest.json"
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


def run_v4_4_mpra_overlap_audit(
    config: V44MpraOverlapConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    paths = {
        "mpra_registry": _path(config.mpra_registry),
        "signal_alpha": _path(config.signal_alpha),
        "candidate_universe": _path(config.candidate_universe),
        "abc_overlap_registry": _path(config.abc_overlap_registry),
        "sting_queries": _path(config.sting_queries),
        "sting_pairs": _path(config.sting_pairs),
        "output_dir": _path(config.output_dir),
    }
    missing = [name for name, path in paths.items() if path is None or (name != "output_dir" and not path.exists())]
    if missing:
        raise FileNotFoundError("missing required V4.4 input(s): " + ", ".join(missing))
    output = paths["output_dir"]
    assert output is not None
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    (output / "scripts").mkdir(exist_ok=True)

    mpra = _prepare_mpra(_read_frame(paths["mpra_registry"]))
    signal_alpha = _read_frame(paths["signal_alpha"])
    candidate = _read_frame(paths["candidate_universe"])
    abc = _read_frame(paths["abc_overlap_registry"])
    sting_queries = _read_frame(paths["sting_queries"])
    sting_pairs = _read_frame(paths["sting_pairs"])

    signal_hits, signal_summary = _signal_overlap(signal_alpha, mpra)
    signal_hits.to_parquet(output / "v4_4_mpra_susie_variant_exact_hits.parquet", index=False)
    signal_summary.to_csv(output / "v4_4_mpra_susie_signal_overlap.tsv", sep="\t", index=False)

    candidate_intervals = _interval_frame_from_columns(candidate, id_col="variant_id")
    candidate_hits = _overlap_intervals_with_mpra(
        candidate_intervals,
        mpra,
        query_prefix="v4_candidate_universe",
    )
    candidate_hits.to_csv(output / "v4_4_mpra_candidate_query_overlap.tsv", sep="\t", index=False)

    sting_intervals = _interval_frame_from_columns(
        sting_queries,
        id_col="query_id",
        chrom_col="chr",
        start_col="start",
        end_col="end",
    )
    sting_hits = _overlap_intervals_with_mpra(
        sting_intervals,
        mpra,
        query_prefix="sting_query",
    )
    sting_hits.to_csv(output / "v4_4_mpra_sting_query_overlap.tsv", sep="\t", index=False)

    coverage = _coverage_summary(
        candidate=candidate,
        abc=abc,
        candidate_hits=candidate_hits,
        sting_pairs=sting_pairs,
        sting_hits=sting_hits,
    )
    coverage.to_csv(output / "v4_4_direct_supported_coverage_delta.tsv", sep="\t", index=False)

    signal_hit_count = int(signal_summary.loc[signal_summary["mpra_exact_variant_count"] > 0].shape[0])
    total_signals = int(signal_summary.shape[0])
    candidate_delta = coverage.loc[coverage["scope"].eq("v4_candidate_queries"), "mpra_delta_count"].iloc[0]
    candidate_delta_fraction = coverage.loc[
        coverage["scope"].eq("v4_candidate_queries"), "mpra_delta_fraction"
    ].iloc[0]
    sting_positive_delta = int(
        coverage.loc[coverage["scope"].eq("sting_queries"), "mpra_overlap_positive_query_count"].iloc[0]
    )
    sting_nonhit_delta = int(
        coverage.loc[coverage["scope"].eq("sting_queries"), "mpra_overlap_nonhit_query_count"].iloc[0]
    )
    direct_coverage_pass = bool(
        candidate_delta_fraction >= config.min_candidate_query_fraction_delta
        and sting_positive_delta >= config.min_direct_supported_positive_delta
        and sting_nonhit_delta >= config.min_direct_supported_nonhit_delta
    )
    failure_reasons: list[str] = []
    if candidate_delta_fraction < config.min_candidate_query_fraction_delta:
        failure_reasons.append(
            "candidate_query_mpra_delta_fraction_below_threshold"
        )
    if sting_positive_delta < config.min_direct_supported_positive_delta:
        failure_reasons.append("sting_mpra_positive_query_count_below_threshold")
    if sting_nonhit_delta < config.min_direct_supported_nonhit_delta:
        failure_reasons.append("sting_mpra_nonhit_query_count_below_threshold")
    failure_reasons.extend(
        [
            "MPRA variant-effect overlap does not by itself provide target-gene labels",
            "coverage is diagnostic until overlap is joined to gene-level candidate labels",
        ]
    )
    decision = {
        "schema_version": "4.4.0",
        "overall_decision": "MPRA_OVERLAP_AUDITED",
        "performance_claim_allowed": False,
        "signal_with_exact_mpra_variant_count": signal_hit_count,
        "total_signal_count": total_signals,
        "signal_exact_mpra_fraction": signal_hit_count / max(1, total_signals),
        "candidate_mpra_delta_count": int(candidate_delta),
        "candidate_mpra_delta_fraction": float(candidate_delta_fraction),
        "sting_mpra_overlap_positive_query_count": sting_positive_delta,
        "sting_mpra_overlap_nonhit_query_count": sting_nonhit_delta,
        "direct_supported_coverage_gate": "PASS" if direct_coverage_pass else "FAIL",
        "direct_supported_coverage_gate_reason": [] if direct_coverage_pass else failure_reasons,
        "allowed_next_use": [
            "annotate SuSiE variants with MPRA regulatory-effect support",
            "audit candidate/query intervals for MPRA variant-effect coverage",
            "prioritize loci/queries for gene-level denominator rescue",
        ],
        "forbidden_next_use": [
            "treat MPRA variant-effect as gene-level direct-supported evidence",
            "claim ABC/rE2G residual performance gain",
            "claim GWAS assignment performance",
        ],
    }
    (output / "v4_4_mpra_overlap_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report = f"""# 3D-RPFM V4.4 MPRA overlap audit

This audit intersects the V4.3 UCSC MPRAVarDB variant-level denominator with
current SuSiE variants, V4 candidate/query intervals, ABC/rE2G candidate
coverage, and STING/beeSTING queries.

## Results

- SuSiE signals with exact MPRA variant overlap: {signal_hit_count}/{total_signals}
- V4 candidate query MPRA delta count: {int(candidate_delta)}
- V4 candidate query MPRA delta fraction: {float(candidate_delta_fraction):.4f}
- STING MPRA-overlap positive query count: {sting_positive_delta}
- STING MPRA-overlap nonhit query count: {sting_nonhit_delta}
- Direct-supported coverage gate: `{decision["direct_supported_coverage_gate"]}`

## Interpretation

MPRA variant-effect evidence can annotate variants and query intervals, but it
does not carry target-gene labels. Therefore overlap improves variant-level
support coverage, not gene-level direct-supported benchmark eligibility by
itself.
"""
    (output / "v4_4_mpra_overlap_report.md").write_text(report, encoding="utf-8")
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": "4.4.0",
                "analysis": "mpra_overlap_audit",
                **{key: str(value) for key, value in paths.items() if value is not None},
            },
            input_paths=[value for key, value in paths.items() if key != "output_dir" and value is not None],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    _freeze_output_manifest(output, "4.4.0")
    return decision
