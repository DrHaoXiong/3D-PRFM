from __future__ import annotations

import gzip
import json
import math
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.10.0"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_10_tapseq_specific_candidate_graph_20260630"
)
DEFAULT_V48_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_8_tapseq_denominator_reconstruction_20260630"
)
DEFAULT_NASSER_ROOT = Path("/mnt/d/3D_RPFM/storage/raw/regulatory/nasser_2021/ABC-Output")
DEFAULT_ENCODE_CONTACT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/raw/regulatory/encode_k562_contact_v3_2b"
)
DEFAULT_ENGREITZ_LABEL_FILE = Path(
    "/mnt/d/3D_RPFM/storage/raw/perturbation_denominator/v4_7_20260630/"
    "engreitz_crispr_comparison/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz"
)
DEFAULT_NASSER_CONTEXTS = (
    "K562-Roadmap",
    "erythroblast-Corces2016",
    "megakaryocyte-erythroid_progenitor-Corces2016",
    "CD34-positive_mobilized-Roadmap",
    "GM12878-Roadmap",
    "B_cell-ENCODE",
    "CD19-positive_B_cell-Roadmap",
)
LABEL_STATUSES = ("positive", "assayed_nonhit", "masked_unassayed", "ambiguous", "unusable")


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


def _interval_overlap(left_start: int, left_end: int, right_start: int, right_end: int) -> bool:
    return int(left_start) < int(right_end) and int(right_start) < int(left_end)


def _series_upper(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.upper()


def _format_contexts(contexts: tuple[str, ...]) -> str:
    return ";".join(contexts)


@dataclass(frozen=True)
class V410TapseqSpecificGraphConfig:
    v48_output_dir: Path = DEFAULT_V48_DIR
    nasser_root: Path = DEFAULT_NASSER_ROOT
    encode_contact_dir: Path = DEFAULT_ENCODE_CONTACT_DIR
    engreitz_k562_label_file: Path = DEFAULT_ENGREITZ_LABEL_FILE
    output_dir: Path = DEFAULT_OUTPUT_DIR
    nasser_contexts: tuple[str, ...] = field(default_factory=lambda: DEFAULT_NASSER_CONTEXTS)
    promoter_window_bp: int = 2_000
    min_positive_pairs: int = 20
    min_assayed_nonhit_pairs: int = 200
    min_direct_supported_positive_pairs: int = 50
    min_direct_supported_nonhit_pairs: int = 200
    min_direct_supported_query_fraction: float = 0.05
    min_distal_direct_supported_positives: int = 20
    min_multigene_direct_supported_queries: int = 20
    random_seed: int = 20260630


def _read_label_registry(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    labels = pd.read_parquet(path)
    required = {
        "query_id",
        "pair_id",
        "chrom_grch38",
        "start_grch38",
        "end_grch38",
        "gene_id",
        "gene_symbol",
        "label_status",
        "candidate_gene_count",
    }
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f"TAP-seq label registry missing required columns: {sorted(missing)}")
    out = labels.copy()
    out["gene_symbol_upper"] = _series_upper(out["gene_symbol"])
    out["chrom_grch38"] = out["chrom_grch38"].astype(str)
    out["start_grch38"] = pd.to_numeric(out["start_grch38"], errors="raise").astype(int)
    out["end_grch38"] = pd.to_numeric(out["end_grch38"], errors="raise").astype(int)
    out["label_status"] = out["label_status"].astype(str)
    invalid = sorted(set(out.label_status).difference(LABEL_STATUSES))
    if invalid:
        raise ValueError(f"unexpected TAP-seq label_status values: {invalid}")
    return out


def build_tapseq_candidate_graph(label_registry: pd.DataFrame) -> pd.DataFrame:
    graph = label_registry.copy()
    graph["candidate_graph_source"] = "v4_8_tapseq_assayed_denominator"
    graph["variant_effect_available"] = False
    graph["re2g_available"] = False
    graph["re2g_source_status"] = "missing_real_encode_re2g_prediction_file"
    graph["abc_available"] = False
    graph["abc_score_max"] = np.nan
    graph["abc_contexts"] = ""
    graph["nasser_abc_pair_count"] = 0
    graph["nasser_hic_contact_available"] = False
    graph["nasser_hic_contact_max"] = np.nan
    graph["nasser_hic_contact_contexts"] = ""
    graph["encode_contact_available"] = False
    graph["encode_contact_file_count"] = 0
    graph["encode_contact_max_score"] = np.nan
    graph["encode_contact_sources"] = ""
    graph["contact_available"] = False
    graph["contact_source_count"] = 0
    graph["direct_supported_candidate"] = False
    graph["abc_or_re2g_supported_candidate"] = False
    graph["any_real_evidence"] = False
    graph["candidate_tier"] = "assayed_baseline_only"
    graph["candidate_tier_reason"] = "tap_seq_pair_without_attached_external_evidence"
    return graph


def _load_nasser_context(path: Path, context: str, chroms: set[str]) -> pd.DataFrame:
    columns = [
        "chr",
        "start",
        "end",
        "TargetGene",
        "TargetGeneTSS",
        "activity_base",
        "TargetGenePromoterActivityQuantile",
        "distance",
        "isSelfPromoter",
        "hic_contact",
        "ABC.Score",
        "CellType",
    ]
    frame = pd.read_csv(path, sep="\t", usecols=columns, low_memory=False)
    frame = frame.loc[frame["chr"].astype(str).isin(chroms)].copy()
    if frame.empty:
        return frame
    numeric = [
        "start",
        "end",
        "TargetGeneTSS",
        "activity_base",
        "TargetGenePromoterActivityQuantile",
        "distance",
        "hic_contact",
        "ABC.Score",
    ]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["start", "end", "TargetGene", "ABC.Score"]).copy()
    frame["start"] = frame["start"].astype(int)
    frame["end"] = frame["end"].astype(int)
    frame["context_id"] = context
    frame["target_gene_upper"] = _series_upper(frame["TargetGene"])
    frame["source_path"] = str(path)
    return frame


def _load_nasser_tables(
    root: Path,
    contexts: tuple[str, ...],
    chroms: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    frames: list[pd.DataFrame] = []
    manifest: list[dict[str, Any]] = []
    for context in contexts:
        path = root / context / "EnhancerPredictionsFull.txt"
        row: dict[str, Any] = {
            "source_kind": "nasser_abc_avghic",
            "context_id": context,
            "path": str(path),
            "exists": path.exists(),
            "bytes": path.stat().st_size if path.exists() else 0,
            "sha256": sha256_file(path) if path.exists() else "",
            "status": "missing",
        }
        if path.exists():
            table = _load_nasser_context(path, context, chroms)
            row["status"] = "loaded"
            row["rows_loaded_chr_filtered"] = int(len(table))
            frames.append(table)
        manifest.append(row)
    if frames:
        nasser = pd.concat(frames, ignore_index=True)
        gene_tss = (
            nasser.dropna(subset=["TargetGeneTSS"])
            .groupby(["chr", "target_gene_upper"], dropna=False)
            .agg(
                target_gene_tss=("TargetGeneTSS", "median"),
                target_gene_symbol=("TargetGene", "first"),
                nasser_tss_contexts=("context_id", lambda values: _format_contexts(tuple(sorted(set(values))))),
            )
            .reset_index()
        )
        gene_tss["target_gene_tss"] = gene_tss["target_gene_tss"].round().astype(int)
    else:
        nasser = pd.DataFrame()
        gene_tss = pd.DataFrame(
            columns=["chr", "target_gene_upper", "target_gene_tss", "target_gene_symbol", "nasser_tss_contexts"]
        )
    return nasser, gene_tss, manifest


def _match_nasser_to_tapseq(labels: pd.DataFrame, nasser: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "query_id",
        "gene_symbol_upper",
        "context_id",
        "abc_score",
        "hic_contact",
        "activity_base",
        "promoter_activity_quantile",
        "distance_to_tss",
        "is_self_promoter",
        "source_path",
    ]
    if labels.empty or nasser.empty:
        return pd.DataFrame(columns=columns)
    query_intervals = (
        labels[["query_id", "chrom_grch38", "start_grch38", "end_grch38"]]
        .drop_duplicates()
        .sort_values(["chrom_grch38", "start_grch38", "end_grch38"], kind="stable")
    )
    chunks: list[pd.DataFrame] = []
    nasser_by_chrom = {
        chrom: group.sort_values("start", kind="stable").reset_index(drop=True)
        for chrom, group in nasser.groupby("chr", sort=False)
    }
    for query in query_intervals.itertuples(index=False):
        evidence = nasser_by_chrom.get(str(query.chrom_grch38))
        if evidence is None or evidence.empty:
            continue
        stop = int(np.searchsorted(evidence["start"].to_numpy(), int(query.end_grch38), side="left"))
        candidates = evidence.iloc[:stop]
        overlapping = candidates.loc[candidates["end"].gt(int(query.start_grch38))].copy()
        if overlapping.empty:
            continue
        overlapping["query_id"] = query.query_id
        chunks.append(overlapping)
    if not chunks:
        return pd.DataFrame(columns=columns)
    interval_matches = pd.concat(chunks, ignore_index=True)
    pair_keys = labels[["query_id", "gene_symbol_upper"]].drop_duplicates()
    matched = interval_matches.merge(
        pair_keys,
        left_on=["query_id", "target_gene_upper"],
        right_on=["query_id", "gene_symbol_upper"],
        how="inner",
        validate="many_to_one",
    )
    if matched.empty:
        return pd.DataFrame(columns=columns)
    matched = matched.rename(
        columns={
            "ABC.Score": "abc_score",
            "TargetGenePromoterActivityQuantile": "promoter_activity_quantile",
            "distance": "distance_to_tss",
            "isSelfPromoter": "is_self_promoter",
        }
    )
    return matched.loc[:, columns].copy()


def attach_nasser_abc_contact(
    graph: pd.DataFrame,
    nasser_matches: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = graph.copy()
    if nasser_matches.empty:
        audit = _label_support_audit(out, support_column="abc_available").assign(source="nasser_abc")
        return out, audit
    summary = (
        nasser_matches.groupby(["query_id", "gene_symbol_upper"], dropna=False)
        .agg(
            abc_score_max=("abc_score", "max"),
            abc_contexts=("context_id", lambda values: _format_contexts(tuple(sorted(set(map(str, values)))))),
            nasser_abc_pair_count=("abc_score", "size"),
            nasser_hic_contact_max=("hic_contact", "max"),
            nasser_hic_contact_contexts=(
                "context_id",
                lambda values: _format_contexts(tuple(sorted(set(map(str, values))))),
            ),
            enhancer_activity_max=("activity_base", "max"),
            promoter_activity_quantile_max=("promoter_activity_quantile", "max"),
            nasser_abs_distance_min=("distance_to_tss", lambda values: float(np.nanmin(np.abs(values)))),
            nasser_self_promoter_any=("is_self_promoter", lambda values: bool(pd.Series(values).astype(str).eq("True").any())),
        )
        .reset_index()
    )
    out = out.merge(summary, on=["query_id", "gene_symbol_upper"], how="left", suffixes=("", "_nasser"))
    for column in [
        "abc_score_max",
        "abc_contexts",
        "nasser_abc_pair_count",
        "nasser_hic_contact_max",
        "nasser_hic_contact_contexts",
    ]:
        right = f"{column}_nasser"
        if right in out.columns:
            out[column] = out[right].combine_first(out[column])
            out = out.drop(columns=[right])
    for column in [
        "enhancer_activity_max",
        "promoter_activity_quantile_max",
        "nasser_abs_distance_min",
        "nasser_self_promoter_any",
    ]:
        if column not in out.columns:
            out[column] = np.nan
    out["nasser_abc_pair_count"] = pd.to_numeric(out["nasser_abc_pair_count"], errors="coerce").fillna(0).astype(int)
    out["abc_available"] = pd.to_numeric(out["abc_score_max"], errors="coerce").fillna(0).gt(0)
    out["nasser_hic_contact_available"] = (
        pd.to_numeric(out["nasser_hic_contact_max"], errors="coerce").fillna(0).gt(0)
    )
    audit = _label_support_audit(out, support_column="abc_available").assign(source="nasser_abc")
    return out, audit


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def _read_contact_file(path: Path, chroms: set[str]) -> pd.DataFrame:
    with _open_text(path) as handle:
        first = ""
        for line in handle:
            if line.strip():
                first = line.rstrip("\n")
                break
    if not first:
        return pd.DataFrame(columns=["chrom1", "start1", "end1", "chrom2", "start2", "end2", "score", "source_file"])
    if first.startswith("chrom1"):
        frame = pd.read_csv(path, sep="\t")
        rename = {
            "stop1": "end1",
            "stop2": "end2",
        }
        frame = frame.rename(columns=rename)
    else:
        frame = pd.read_csv(path, sep="\t", comment="#", header=None)
        if frame.shape[1] < 6:
            return pd.DataFrame(columns=["chrom1", "start1", "end1", "chrom2", "start2", "end2", "score", "source_file"])
        names = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
        extra = [f"extra_{idx}" for idx in range(frame.shape[1] - 6)]
        frame.columns = names + extra
    required = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
    if any(column not in frame.columns for column in required):
        return pd.DataFrame(columns=["chrom1", "start1", "end1", "chrom2", "start2", "end2", "score", "source_file"])
    frame = frame.loc[
        frame["chrom1"].astype(str).isin(chroms) & frame["chrom2"].astype(str).isin(chroms)
    ].copy()
    if frame.empty:
        return pd.DataFrame(columns=["chrom1", "start1", "end1", "chrom2", "start2", "end2", "score", "source_file"])
    for column in ["start1", "end1", "start2", "end2"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=required).copy()
    score_column = None
    for candidate in ["Z", "score", "observed", "extra_0"]:
        if candidate in frame.columns:
            score_column = candidate
            break
    if score_column is None:
        frame["score"] = 1.0
    else:
        frame["score"] = pd.to_numeric(frame[score_column], errors="coerce").fillna(1.0)
    frame["source_file"] = path.name
    return frame.loc[:, ["chrom1", "start1", "end1", "chrom2", "start2", "end2", "score", "source_file"]].copy()


def _load_encode_contacts(contact_dir: Path, chroms: set[str]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    files = sorted(
        [
            *contact_dir.glob("*.bedpe"),
            *contact_dir.glob("*.bedpe.gz"),
            *contact_dir.glob("*.tsv"),
            *contact_dir.glob("*.tsv.gz"),
        ]
    )
    manifest: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []
    for path in files:
        row: dict[str, Any] = {
            "source_kind": "encode_k562_contact",
            "path": str(path),
            "exists": path.exists(),
            "bytes": path.stat().st_size if path.exists() else 0,
            "sha256": sha256_file(path) if path.exists() else "",
            "status": "loaded",
        }
        table = _read_contact_file(path, chroms)
        row["rows_loaded_chr_filtered"] = int(len(table))
        if not table.empty:
            frames.append(table)
        manifest.append(row)
    contacts = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["chrom1", "start1", "end1", "chrom2", "start2", "end2", "score", "source_file"]
    )
    return contacts, manifest


def _build_gene_promoters(
    labels: pd.DataFrame,
    gene_tss: pd.DataFrame,
    promoter_window_bp: int,
) -> pd.DataFrame:
    if gene_tss.empty:
        return pd.DataFrame(
            columns=[
                "gene_symbol_upper",
                "gene_id",
                "promoter_chrom",
                "promoter_start",
                "promoter_end",
                "target_gene_tss",
                "nasser_tss_contexts",
            ]
        )
    label_genes = labels[["gene_id", "gene_symbol_upper"]].drop_duplicates()
    promoters = label_genes.merge(
        gene_tss,
        left_on="gene_symbol_upper",
        right_on="target_gene_upper",
        how="left",
        validate="many_to_many",
    )
    promoters = promoters.dropna(subset=["target_gene_tss", "chr"]).copy()
    promoters["promoter_chrom"] = promoters["chr"].astype(str)
    promoters["target_gene_tss"] = promoters["target_gene_tss"].astype(int)
    promoters["promoter_start"] = (promoters["target_gene_tss"] - promoter_window_bp).clip(lower=0).astype(int)
    promoters["promoter_end"] = (promoters["target_gene_tss"] + promoter_window_bp).astype(int)
    return promoters[
        [
            "gene_symbol_upper",
            "gene_id",
            "promoter_chrom",
            "promoter_start",
            "promoter_end",
            "target_gene_tss",
            "nasser_tss_contexts",
        ]
    ].drop_duplicates()


def _genes_overlapping_anchor(anchor: pd.Series, promoters: pd.DataFrame) -> pd.DataFrame:
    if promoters.empty:
        return promoters
    return promoters.loc[
        promoters["promoter_chrom"].astype(str).eq(str(anchor["chrom"]))
        & promoters["promoter_start"].lt(int(anchor["end"]))
        & promoters["promoter_end"].gt(int(anchor["start"]))
    ].copy()


def _match_encode_contacts_to_tapseq(
    labels: pd.DataFrame,
    contacts: pd.DataFrame,
    promoters: pd.DataFrame,
) -> pd.DataFrame:
    columns = ["query_id", "gene_id", "gene_symbol_upper", "source_file", "score"]
    if labels.empty or contacts.empty or promoters.empty:
        return pd.DataFrame(columns=columns)
    queries = labels[["query_id", "chrom_grch38", "start_grch38", "end_grch38"]].drop_duplicates()
    contacts_by_chrom = {
        chrom: group.reset_index(drop=True)
        for chrom, group in contacts.loc[contacts.chrom1.eq(contacts.chrom2)].groupby("chrom1", sort=False)
    }
    rows: list[dict[str, Any]] = []
    for query in queries.itertuples(index=False):
        chrom = str(query.chrom_grch38)
        loops = contacts_by_chrom.get(chrom)
        if loops is None or loops.empty:
            continue
        q_start = int(query.start_grch38)
        q_end = int(query.end_grch38)
        anchor1_query = loops.loc[loops.start1.lt(q_end) & loops.end1.gt(q_start)]
        anchor2_query = loops.loc[loops.start2.lt(q_end) & loops.end2.gt(q_start)]
        for loop in anchor1_query.itertuples(index=False):
            anchor = pd.Series({"chrom": loop.chrom2, "start": int(loop.start2), "end": int(loop.end2)})
            genes = _genes_overlapping_anchor(anchor, promoters)
            for gene in genes.itertuples(index=False):
                rows.append(
                    {
                        "query_id": query.query_id,
                        "gene_id": gene.gene_id,
                        "gene_symbol_upper": gene.gene_symbol_upper,
                        "source_file": loop.source_file,
                        "score": float(loop.score),
                    }
                )
        for loop in anchor2_query.itertuples(index=False):
            anchor = pd.Series({"chrom": loop.chrom1, "start": int(loop.start1), "end": int(loop.end1)})
            genes = _genes_overlapping_anchor(anchor, promoters)
            for gene in genes.itertuples(index=False):
                rows.append(
                    {
                        "query_id": query.query_id,
                        "gene_id": gene.gene_id,
                        "gene_symbol_upper": gene.gene_symbol_upper,
                        "source_file": loop.source_file,
                        "score": float(loop.score),
                    }
                )
    if not rows:
        return pd.DataFrame(columns=columns)
    matches = pd.DataFrame(rows)
    pair_keys = labels[["query_id", "gene_id"]].drop_duplicates()
    matches = matches.merge(pair_keys, on=["query_id", "gene_id"], how="inner", validate="many_to_one")
    return matches.loc[:, columns].copy()


def attach_encode_contact(
    graph: pd.DataFrame,
    contact_matches: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = graph.copy()
    if contact_matches.empty:
        audit = _label_support_audit(out, support_column="encode_contact_available").assign(source="encode_contact")
        return out, audit
    summary = (
        contact_matches.groupby(["query_id", "gene_id"], dropna=False)
        .agg(
            encode_contact_file_count=("source_file", "nunique"),
            encode_contact_sources=("source_file", lambda values: _format_contexts(tuple(sorted(set(map(str, values)))))),
            encode_contact_max_score=("score", "max"),
            encode_contact_match_count=("score", "size"),
        )
        .reset_index()
    )
    out = out.merge(summary, on=["query_id", "gene_id"], how="left", suffixes=("", "_encode"))
    for column in ["encode_contact_file_count", "encode_contact_sources", "encode_contact_max_score"]:
        right = f"{column}_encode"
        if right in out.columns:
            out[column] = out[right].combine_first(out[column])
            out = out.drop(columns=[right])
    if "encode_contact_match_count" not in out.columns:
        out["encode_contact_match_count"] = 0
    out["encode_contact_file_count"] = (
        pd.to_numeric(out["encode_contact_file_count"], errors="coerce").fillna(0).astype(int)
    )
    out["encode_contact_match_count"] = (
        pd.to_numeric(out["encode_contact_match_count"], errors="coerce").fillna(0).astype(int)
    )
    out["encode_contact_available"] = out["encode_contact_file_count"].gt(0)
    audit = _label_support_audit(out, support_column="encode_contact_available").assign(source="encode_contact")
    return out, audit


def finalize_support_flags(graph: pd.DataFrame) -> pd.DataFrame:
    out = graph.copy()
    out["contact_available"] = out["nasser_hic_contact_available"] | out["encode_contact_available"]
    out["contact_source_count"] = (
        out["nasser_hic_contact_available"].astype(int) + out["encode_contact_available"].astype(int)
    )
    out["direct_supported_candidate"] = (
        out["contact_available"] | out["variant_effect_available"] | out["re2g_available"]
    )
    out["abc_or_re2g_supported_candidate"] = out["abc_available"] | out["re2g_available"]
    out["any_real_evidence"] = out["direct_supported_candidate"] | out["abc_available"]
    out["candidate_tier"] = "assayed_baseline_only"
    out["candidate_tier_reason"] = "tap_seq_assayed_pair_without_external_support"
    out.loc[out["abc_available"], "candidate_tier"] = "abc_supported"
    out.loc[out["abc_available"], "candidate_tier_reason"] = "tap_seq_pair_has_k562_or_hematopoietic_abc"
    out.loc[out["direct_supported_candidate"], "candidate_tier"] = "direct_supported"
    out.loc[out["direct_supported_candidate"], "candidate_tier_reason"] = (
        "tap_seq_pair_has_contact_or_re2g_or_variant_effect_support"
    )
    return out


def _label_support_audit(frame: pd.DataFrame, support_column: str) -> pd.DataFrame:
    if support_column not in frame.columns:
        values = frame.copy()
        values[support_column] = False
    else:
        values = frame.copy()
        values[support_column] = values[support_column].fillna(False).astype(bool)
    rows: list[dict[str, Any]] = []
    total_queries = values.query_id.nunique() if "query_id" in values.columns else 0
    for status in LABEL_STATUSES:
        group = values.loc[values.label_status.eq(status)]
        supported = group[support_column] if not group.empty else pd.Series(dtype=bool)
        rows.append(
            {
                "label_status": status,
                "support_column": support_column,
                "pair_count": int(len(group)),
                "query_count": int(group.query_id.nunique()) if not group.empty else 0,
                "supported_pair_count": int(supported.sum()) if not group.empty else 0,
                "supported_query_count": int(group.loc[supported, "query_id"].nunique()) if not group.empty else 0,
                "supported_pair_fraction": float(supported.mean()) if len(group) else 0.0,
                "supported_query_fraction": float(group.loc[supported, "query_id"].nunique() / total_queries)
                if total_queries and not group.empty
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


def build_evidence_attachment_audit(graph: pd.DataFrame, resource_manifest: pd.DataFrame) -> pd.DataFrame:
    support_columns = [
        "abc_available",
        "nasser_hic_contact_available",
        "encode_contact_available",
        "contact_available",
        "re2g_available",
        "variant_effect_available",
        "direct_supported_candidate",
        "any_real_evidence",
    ]
    audits = [_label_support_audit(graph, column).assign(source="candidate_graph") for column in support_columns]
    support_audit = pd.concat(audits, ignore_index=True)
    loaded_sources = resource_manifest.groupby("source_kind", dropna=False).agg(
        source_file_count=("path", "nunique"),
        loaded_rows=("rows_loaded_chr_filtered", "sum"),
        total_bytes=("bytes", "sum"),
    )
    loaded_sources = loaded_sources.reset_index()
    support_audit = support_audit.merge(
        loaded_sources,
        how="left",
        left_on="source",
        right_on="source_kind",
    )
    return support_audit


def build_context_coverage(graph: pd.DataFrame, nasser_matches: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not nasser_matches.empty:
        pair_keys = graph[["query_id", "gene_symbol_upper", "label_status"]].drop_duplicates()
        matched = nasser_matches.merge(pair_keys, on=["query_id", "gene_symbol_upper"], how="inner")
        for context, group in matched.groupby("context_id", sort=True):
            rows.append(
                {
                    "source_kind": "nasser_abc_avghic",
                    "context_id": context,
                    "matched_pair_count": int(
                        group[["query_id", "gene_symbol_upper"]].drop_duplicates().shape[0]
                    ),
                    "matched_query_count": int(group.query_id.nunique()),
                    "positive_pair_count": int(
                        group.loc[group.label_status.eq("positive"), ["query_id", "gene_symbol_upper"]]
                        .drop_duplicates()
                        .shape[0]
                    ),
                    "assayed_nonhit_pair_count": int(
                        group.loc[group.label_status.eq("assayed_nonhit"), ["query_id", "gene_symbol_upper"]]
                        .drop_duplicates()
                        .shape[0]
                    ),
                    "abc_score_max": float(pd.to_numeric(group.abc_score, errors="coerce").max()),
                    "hic_contact_max": float(pd.to_numeric(group.hic_contact, errors="coerce").max()),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "source_kind",
                "context_id",
                "matched_pair_count",
                "matched_query_count",
                "positive_pair_count",
                "assayed_nonhit_pair_count",
                "abc_score_max",
                "hic_contact_max",
            ]
        )
    return pd.DataFrame(rows)


def build_distance_strata(graph: pd.DataFrame) -> pd.DataFrame:
    out = graph.copy()
    if "nasser_abs_distance_min" not in out.columns:
        out["nasser_abs_distance_min"] = np.nan
    distance = pd.to_numeric(out["nasser_abs_distance_min"], errors="coerce")
    out["distal_by_nasser_distance"] = distance.ge(10_000)
    out["promoter_proximal_by_nasser_distance"] = distance.le(2_000)
    out["abc_missing_contact_covered"] = ~out["abc_available"] & out["contact_available"]
    return out


def gate_tapseq_specific_graph(
    graph: pd.DataFrame,
    config: V410TapseqSpecificGraphConfig,
    resource_manifest: pd.DataFrame,
) -> dict[str, Any]:
    labels = graph.loc[graph.label_status.isin(["positive", "assayed_nonhit"])].copy()
    positive = labels.label_status.eq("positive")
    nonhit = labels.label_status.eq("assayed_nonhit")
    direct = labels.direct_supported_candidate.fillna(False).astype(bool)
    contact = labels.contact_available.fillna(False).astype(bool)
    abc = labels.abc_available.fillna(False).astype(bool)
    direct_query_fraction = (
        labels.loc[direct, "query_id"].nunique() / max(1, labels.query_id.nunique())
    )
    distal_direct_positives = int(
        (
            positive
            & direct
            & labels["distal_by_nasser_distance"].fillna(False).astype(bool)
        ).sum()
    )
    direct_multigene_queries = int(
        labels.loc[
            direct & pd.to_numeric(labels.candidate_gene_count, errors="coerce").gt(1),
            "query_id",
        ].nunique()
    )
    label_pass = int(positive.sum()) >= config.min_positive_pairs and int(nonhit.sum()) >= config.min_assayed_nonhit_pairs
    direct_pass = (
        int((positive & direct).sum()) >= config.min_direct_supported_positive_pairs
        and int((nonhit & direct).sum()) >= config.min_direct_supported_nonhit_pairs
        and direct_query_fraction >= config.min_direct_supported_query_fraction
        and distal_direct_positives >= config.min_distal_direct_supported_positives
        and direct_multigene_queries >= config.min_multigene_direct_supported_queries
    )
    abc_present = int((positive & abc).sum()) > 0 and int((nonhit & abc).sum()) > 0
    re2g_rows = resource_manifest.loc[resource_manifest.source_kind.eq("encode_re2g_prediction")]
    re2g_status = str(re2g_rows.status.iloc[0]) if not re2g_rows.empty else "missing_real_encode_re2g_prediction_file"
    failures: list[str] = []
    if not label_pass:
        failures.append("label_denominator_insufficient")
    if not direct_pass:
        failures.append("direct_contact_or_re2g_or_variant_effect_coverage_below_gate")
    if not abc_present:
        failures.append("abc_overlap_absent_or_one_class_only")
    if re2g_status != "loaded":
        failures.append("real_encode_re2g_prediction_file_not_available")
    if not label_pass:
        decision = "TAPSEQ_SPECIFIC_GRAPH_LABEL_DENOMINATOR_FAILED"
    elif direct_pass:
        decision = "TAPSEQ_SPECIFIC_GRAPH_IDENTIFIABLE_FOR_DIRECT_RESIDUAL_EVALUATION"
    elif abc_present or int(contact.sum()) > 0:
        decision = "TAPSEQ_SPECIFIC_GRAPH_PARTIAL_GO_EVIDENCE_ATTACHED_DIRECT_GATE_FAILED"
    else:
        decision = "TAPSEQ_SPECIFIC_GRAPH_COVERAGE_FAILED_NOT_IDENTIFIABLE"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": decision,
        "performance_claim_allowed": False,
        "training_allowed": False,
        "formal_residual_evaluation_allowed": bool(decision.endswith("DIRECT_RESIDUAL_EVALUATION")),
        "label_denominator_pass": bool(label_pass),
        "direct_coverage_pass": bool(direct_pass),
        "abc_present_in_positive_and_nonhit": bool(abc_present),
        "re2g_source_status": re2g_status,
        "thresholds": {
            "min_positive_pairs": config.min_positive_pairs,
            "min_assayed_nonhit_pairs": config.min_assayed_nonhit_pairs,
            "min_direct_supported_positive_pairs": config.min_direct_supported_positive_pairs,
            "min_direct_supported_nonhit_pairs": config.min_direct_supported_nonhit_pairs,
            "min_direct_supported_query_fraction": config.min_direct_supported_query_fraction,
            "min_distal_direct_supported_positives": config.min_distal_direct_supported_positives,
            "min_multigene_direct_supported_queries": config.min_multigene_direct_supported_queries,
        },
        "counts": {
            "candidate_pair_count": int(len(graph)),
            "query_count": int(graph.query_id.nunique()),
            "positive_pair_count": int(positive.sum()),
            "assayed_nonhit_pair_count": int(nonhit.sum()),
            "abc_positive_pair_count": int((positive & abc).sum()),
            "abc_nonhit_pair_count": int((nonhit & abc).sum()),
            "contact_positive_pair_count": int((positive & contact).sum()),
            "contact_nonhit_pair_count": int((nonhit & contact).sum()),
            "direct_supported_positive_pair_count": int((positive & direct).sum()),
            "direct_supported_nonhit_pair_count": int((nonhit & direct).sum()),
            "direct_supported_query_count": int(labels.loc[direct, "query_id"].nunique()),
            "direct_supported_query_fraction": float(direct_query_fraction),
            "distal_direct_supported_positive_count": distal_direct_positives,
            "multi_gene_direct_supported_query_count": direct_multigene_queries,
            "abc_missing_contact_covered_positive_count": int(
                (positive & labels.abc_missing_contact_covered.fillna(False).astype(bool)).sum()
            ),
        },
        "failure_reasons": failures,
        "claim_boundary": [
            "V4.10 is an identifiability and evidence-attachment gate, not a performance evaluation.",
            "TAP-seq labels are not used for training or tuning in this run.",
            "Engreitz/Gasperini EPCrisprBenchmark rows are labels, not ENCODE-rE2G prediction evidence.",
            "ABC/AvgHiC overlap can support candidate graph construction but does not by itself prove residual utility.",
        ],
    }


def _resource_manifest_frame(
    nasser_manifest: list[dict[str, Any]],
    contact_manifest: list[dict[str, Any]],
    engreitz_file: Path,
) -> pd.DataFrame:
    rows = [*nasser_manifest, *contact_manifest]
    rows.append(
        {
            "source_kind": "encode_re2g_prediction",
            "context_id": "K562",
            "path": "",
            "exists": False,
            "bytes": 0,
            "sha256": "",
            "status": "missing_real_encode_re2g_prediction_file",
            "rows_loaded_chr_filtered": 0,
            "notes": "No true ENCODE-rE2G prediction score file is frozen locally; label benchmarks are not reused as evidence.",
        }
    )
    rows.append(
        {
            "source_kind": "engreitz_epcrispr_label_denominator_not_prediction",
            "context_id": "K562",
            "path": str(engreitz_file),
            "exists": engreitz_file.exists(),
            "bytes": engreitz_file.stat().st_size if engreitz_file.exists() else 0,
            "sha256": sha256_file(engreitz_file) if engreitz_file.exists() else "",
            "status": "label_resource_excluded_from_evidence_features",
            "rows_loaded_chr_filtered": 0,
            "notes": "This file can be used as a denominator/label benchmark, not as rE2G prediction evidence.",
        }
    )
    return pd.DataFrame(rows)


def _write_report(
    output_dir: Path,
    decision: dict[str, Any],
    graph: pd.DataFrame,
    resource_manifest: pd.DataFrame,
    context_coverage: pd.DataFrame,
) -> None:
    counts = decision["counts"]
    top_context = (
        context_coverage.sort_values(["positive_pair_count", "matched_pair_count"], ascending=False)
        .head(12)
        .to_string(index=False)
        if not context_coverage.empty
        else "No Nasser context produced pair-level overlap."
    )
    supported = graph.loc[graph.any_real_evidence].head(20)
    preview = (
        supported[
            [
                "query_id",
                "gene_symbol",
                "label_status",
                "candidate_tier",
                "abc_score_max",
                "nasser_hic_contact_max",
                "encode_contact_file_count",
            ]
        ].to_string(index=False)
        if not supported.empty
        else "No supported TAP-seq pairs."
    )
    resource_summary = (
        resource_manifest.groupby(["source_kind", "status"], dropna=False)
        .agg(file_count=("path", "size"), loaded_rows=("rows_loaded_chr_filtered", "sum"))
        .reset_index()
        .to_string(index=False)
    )
    report = f"""# V4.10 TAP-seq-specific candidate graph report

Schema version: `{SCHEMA_VERSION}`

## Decision

`{decision["overall_decision"]}`

Performance claim allowed: `{decision["performance_claim_allowed"]}`

Formal residual evaluation allowed: `{decision["formal_residual_evaluation_allowed"]}`

## Counts

```json
{json.dumps(_json_safe(counts), indent=2, sort_keys=True)}
```

## Failure reasons

{chr(10).join(f"- {reason}" for reason in decision["failure_reasons"]) or "- none"}

## Resource summary

```text
{resource_summary}
```

## Nasser K562/hematopoietic context coverage

```text
{top_context}
```

## Supported pair preview

```text
{preview}
```

## Interpretation boundary

- This run rebuilds the candidate graph from the TAP-seq assayed denominator itself.
- K562/hematopoietic Nasser ABC and AvgHiC are attached by GRCh38 element-interval overlap plus gene-symbol match.
- ENCODE K562 contact loops are attached by element-anchor overlap plus gene promoter-anchor overlap using Nasser-derived TSS.
- No real ENCODE-rE2G prediction-score file is currently frozen locally; Engreitz/Gasperini benchmark labels are explicitly excluded from evidence features.
- This is still an identifiability gate. It does not train, tune, recalibrate, or make a method-performance claim.
"""
    (output_dir / "v4_10_tapseq_specific_graph_report.md").write_text(report, encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_10_freeze_manifest.json"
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


def run_v4_10_tapseq_specific_graph(
    config: V410TapseqSpecificGraphConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    labels = _read_label_registry(config.v48_output_dir / "v4_8_tapseq_label_registry.parquet")
    chroms = set(labels.chrom_grch38.astype(str))
    graph = build_tapseq_candidate_graph(labels)

    nasser, gene_tss, nasser_manifest = _load_nasser_tables(
        config.nasser_root,
        config.nasser_contexts,
        chroms,
    )
    nasser_matches = _match_nasser_to_tapseq(labels, nasser)
    graph, nasser_audit = attach_nasser_abc_contact(graph, nasser_matches)

    contacts, contact_manifest = _load_encode_contacts(config.encode_contact_dir, chroms)
    promoters = _build_gene_promoters(labels, gene_tss, config.promoter_window_bp)
    contact_matches = _match_encode_contacts_to_tapseq(labels, contacts, promoters)
    graph, contact_audit = attach_encode_contact(graph, contact_matches)

    graph = finalize_support_flags(graph)
    graph = build_distance_strata(graph)
    resource_manifest = _resource_manifest_frame(
        nasser_manifest,
        contact_manifest,
        config.engreitz_k562_label_file,
    )
    attachment_audit = build_evidence_attachment_audit(graph, resource_manifest)
    context_coverage = build_context_coverage(graph, nasser_matches)
    gate = gate_tapseq_specific_graph(graph, config, resource_manifest)

    graph.to_parquet(output / "v4_10_tapseq_candidate_graph.parquet", index=False)
    graph.head(500).to_csv(output / "v4_10_tapseq_candidate_graph_preview.tsv", sep="\t", index=False)
    nasser_matches.to_parquet(output / "v4_10_nasser_pair_matches.parquet", index=False)
    contact_matches.to_parquet(output / "v4_10_encode_contact_pair_matches.parquet", index=False)
    promoters.to_csv(output / "v4_10_gene_promoter_registry.tsv", sep="\t", index=False)
    resource_manifest.to_csv(output / "v4_10_resource_manifest.tsv", sep="\t", index=False)
    pd.concat([nasser_audit, contact_audit], ignore_index=True).to_csv(
        output / "v4_10_source_specific_attachment_audit.tsv",
        sep="\t",
        index=False,
    )
    attachment_audit.to_csv(output / "v4_10_tapseq_evidence_attachment_audit.tsv", sep="\t", index=False)
    context_coverage.to_csv(output / "v4_10_tapseq_context_coverage.tsv", sep="\t", index=False)
    _write_json(output / "v4_10_tapseq_identifiability_gate.json", gate)
    _write_report(output, gate, graph, resource_manifest, context_coverage)

    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_10_tapseq_specific_candidate_graph",
                "nasser_contexts": list(config.nasser_contexts),
                "promoter_window_bp": config.promoter_window_bp,
                "thresholds": gate["thresholds"],
            },
            input_paths=[
                config.v48_output_dir / "v4_8_tapseq_label_registry.parquet",
                *[
                    config.nasser_root / context / "EnhancerPredictionsFull.txt"
                    for context in config.nasser_contexts
                    if (config.nasser_root / context / "EnhancerPredictionsFull.txt").exists()
                ],
                *sorted(config.encode_contact_dir.glob("*")),
            ],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script.exists():
        for script in sorted(source_script.glob("run_v4_10_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return gate
