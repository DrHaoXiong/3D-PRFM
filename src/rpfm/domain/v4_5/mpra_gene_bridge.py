from __future__ import annotations

import gzip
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
class V45MpraGeneBridgeConfig:
    mpra_registry: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/"
        "v4_3_mpra_variant_effect_denominator_rescue_20260629/"
        "v4_3_mpravardb_variant_effect_registry.parquet"
    )
    candidate_universe: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629/"
        "v4_candidate_universe.parquet"
    )
    abc_overlap_registry: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/v4_1_identifiability_data_rescue_20260629/"
        "v4_1_abc_overlap_pair_registry.parquet"
    )
    qtl_checksum_manifest: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/v4_2c_qtl_credible_set_freeze_20260629/"
        "v4_2c_checksum_manifest.tsv"
    )
    v44_candidate_overlap: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/v4_4_mpra_overlap_audit_20260629/"
        "v4_4_mpra_candidate_query_overlap.tsv"
    )
    output_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/v4_5_mpra_to_gene_bridge_audit_20260629"
    )
    random_seed: int = 20260629
    max_qtl_files: int | None = None
    min_bridge_positive_pairs: int = 50
    min_bridge_nonhit_pairs: int = 200
    min_bridge_query_fraction: float = 0.05


def _read_frame(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    separator = "\t" if path.suffix in {".tsv", ".txt"} else ","
    return pd.read_csv(path, sep=separator)


def _normalize_variant_id(value: object) -> str:
    text = str(value)
    if not text or text == "nan":
        return ""
    text = text.replace("_", ":")
    parts = text.split(":")
    if len(parts) == 4 and not parts[0].startswith("chr"):
        parts[0] = f"chr{parts[0]}"
        return ":".join(parts)
    return text


def _parse_interval_id(value: object) -> tuple[str, int, int] | None:
    text = str(value)
    match = re.match(r"^(chr[0-9XYM]+):(\d+)-(\d+)$", text)
    if not match:
        return None
    return match.group(1), int(match.group(2)), int(match.group(3))


def _prepare_mpra(mpra: pd.DataFrame) -> pd.DataFrame:
    out = mpra.loc[
        mpra["variant_id_grch38"].astype(str).ne("")
        & mpra["label_status"].isin(["positive", "assayed_nonhit"])
    ].copy()
    out["variant_id_norm"] = out["variant_id_grch38"].map(_normalize_variant_id)
    out["pos_1based"] = pd.to_numeric(out["pos_1based"], errors="coerce").astype("Int64")
    out = out.dropna(subset=["pos_1based"])
    return out


def _mpra_by_query(candidate: pd.DataFrame, mpra: pd.DataFrame) -> pd.DataFrame:
    query_rows: list[dict[str, Any]] = []
    for query_id in candidate["variant_id"].dropna().drop_duplicates():
        parsed = _parse_interval_id(query_id)
        if parsed is None:
            continue
        chrom, start, end = parsed
        sub = mpra.loc[
            (mpra["chrom"] == chrom)
            & (mpra["pos_1based"].astype(int) >= start)
            & (mpra["pos_1based"].astype(int) <= end)
        ]
        if sub.empty:
            continue
        query_rows.append(
            {
                "variant_id": query_id,
                "mpra_variant_ids": ";".join(sorted(sub["variant_id_norm"].unique())[:200]),
                "mpra_positive_count": int((sub["label_status"] == "positive").sum()),
                "mpra_nonhit_count": int((sub["label_status"] == "assayed_nonhit").sum()),
                "mpra_cell_lines": ";".join(sorted(set(map(str, sub["cell_line"])))[:50]),
            }
        )
    return pd.DataFrame(query_rows)


def _load_qtl_variant_gene_edges(checksum_manifest: pd.DataFrame, max_files: int | None) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    files = checksum_manifest.loc[
        checksum_manifest["download_status"].isin(["DOWNLOADED", "ALREADY_PRESENT"])
        & checksum_manifest["gzip_magic_ok"].astype(bool)
    ].copy()
    if max_files is not None:
        files = files.head(max_files)
    usecols = ["gene_id", "variant", "rsid", "pip", "pvalue", "cs_id"]
    for manifest_row in files.itertuples(index=False):
        local_path = Path(str(manifest_row.local_path))
        if not local_path.exists():
            continue
        try:
            with gzip.open(local_path, "rt") as handle:
                frame = pd.read_csv(handle, sep="\t", usecols=lambda col: col in usecols)
        except Exception:
            continue
        missing = sorted(set(usecols).difference(frame.columns))
        if missing:
            continue
        frame["variant_id_norm"] = frame["variant"].map(_normalize_variant_id)
        frame["qtl_dataset_id"] = manifest_row.dataset_id
        frame["qtl_study_label"] = manifest_row.study_label
        frame["qtl_sample_group"] = manifest_row.sample_group
        rows.append(frame)
    if not rows:
        return pd.DataFrame(
            columns=[
                "variant_id_norm",
                "gene_id",
                "qtl_dataset_count",
                "qtl_max_pip",
                "qtl_min_pvalue",
                "qtl_contexts",
            ]
        )
    all_edges = pd.concat(rows, ignore_index=True)
    all_edges["pip"] = pd.to_numeric(all_edges["pip"], errors="coerce")
    all_edges["pvalue"] = pd.to_numeric(all_edges["pvalue"], errors="coerce")
    return (
        all_edges.groupby(["variant_id_norm", "gene_id"], dropna=False)
        .agg(
            qtl_dataset_count=("qtl_dataset_id", "nunique"),
            qtl_max_pip=("pip", "max"),
            qtl_min_pvalue=("pvalue", "min"),
            qtl_contexts=("qtl_sample_group", lambda x: ";".join(sorted(set(map(str, x)))[:50])),
        )
        .reset_index()
    )


def _build_bridge_table(
    candidate: pd.DataFrame,
    abc: pd.DataFrame,
    mpra_query: pd.DataFrame,
    qtl_edges: pd.DataFrame,
) -> pd.DataFrame:
    base_cols = [
        "pair_id",
        "variant_id",
        "gene_id",
        "distance_to_tss",
        "distance_rank",
        "nearest_tss_flag",
        "promoter_proximal_flag",
        "abc_available",
        "abc_score",
        "re2g_available",
        "re2g_score",
        "contact_available",
        "candidate_gene_count",
    ]
    available = [col for col in base_cols if col in candidate.columns]
    bridge = candidate.loc[:, available].copy()
    bridge = bridge.merge(mpra_query, on="variant_id", how="left")
    bridge["mpra_variant_effect_overlap"] = bridge["mpra_variant_ids"].notna()
    bridge["mpra_positive_count"] = bridge["mpra_positive_count"].fillna(0).astype(int)
    bridge["mpra_nonhit_count"] = bridge["mpra_nonhit_count"].fillna(0).astype(int)
    bridge = bridge.merge(
        abc.loc[:, ["pair_id", "abc_available", "abc_score", "abc_rank"]].rename(
            columns={
                "abc_available": "abc_available_v41",
                "abc_score": "abc_score_v41",
                "abc_rank": "abc_rank_v41",
            }
        ),
        on="pair_id",
        how="left",
    )
    bridge["variant_ids_for_qtl"] = bridge["mpra_variant_ids"].fillna("").str.split(";")
    exploded = bridge.explode("variant_ids_for_qtl")
    exploded = exploded.loc[exploded["variant_ids_for_qtl"].astype(str).ne("")]
    qtl_join = exploded.merge(
        qtl_edges,
        left_on=["variant_ids_for_qtl", "gene_id"],
        right_on=["variant_id_norm", "gene_id"],
        how="left",
    )
    qtl_summary = (
        qtl_join.groupby("pair_id", dropna=False)
        .agg(
            qtl_bridge_available=("qtl_dataset_count", lambda x: bool(x.notna().any())),
            qtl_bridge_dataset_count=("qtl_dataset_count", "sum"),
            qtl_bridge_max_pip=("qtl_max_pip", "max"),
            qtl_bridge_min_pvalue=("qtl_min_pvalue", "min"),
            qtl_bridge_contexts=("qtl_contexts", lambda x: ";".join(sorted(set(map(str, x.dropna())))[:50])),
        )
        .reset_index()
    )
    bridge = bridge.drop(columns=["variant_ids_for_qtl"]).merge(qtl_summary, on="pair_id", how="left")
    bridge["qtl_bridge_available"] = bridge["qtl_bridge_available"].fillna(False).astype(bool)
    bridge["qtl_bridge_dataset_count"] = bridge["qtl_bridge_dataset_count"].fillna(0)
    for col in ["abc_available", "abc_available_v41", "re2g_available", "contact_available"]:
        if col in bridge.columns:
            bridge[col] = bridge[col].fillna(False).astype(bool)
    bridge["abc_or_re2g_bridge_available"] = False
    if "abc_available" in bridge.columns:
        bridge["abc_or_re2g_bridge_available"] |= bridge["abc_available"]
    if "abc_available_v41" in bridge.columns:
        bridge["abc_or_re2g_bridge_available"] |= bridge["abc_available_v41"]
    if "re2g_available" in bridge.columns:
        bridge["abc_or_re2g_bridge_available"] |= bridge["re2g_available"]
    bridge["candidate_bridge_available"] = bridge["mpra_variant_effect_overlap"]
    bridge["any_support_bridge_available"] = (
        bridge["mpra_variant_effect_overlap"]
        & (
            bridge["abc_or_re2g_bridge_available"]
            | bridge["qtl_bridge_available"]
            | bridge.get("nearest_tss_flag", False).fillna(False).astype(bool)
            | bridge.get("promoter_proximal_flag", False).fillna(False).astype(bool)
        )
    )
    bridge["bridge_is_truth_label"] = False
    bridge["bridge_interpretation"] = "support_annotation_not_gene_truth"
    return bridge


def _summaries(bridge: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pair_summary = pd.DataFrame(
        [
            {
                "pair_count": int(len(bridge)),
                "mpra_variant_effect_pair_count": int(bridge["mpra_variant_effect_overlap"].sum()),
                "abc_or_re2g_bridge_pair_count": int(
                    (bridge["mpra_variant_effect_overlap"] & bridge["abc_or_re2g_bridge_available"]).sum()
                ),
                "qtl_bridge_pair_count": int(
                    (bridge["mpra_variant_effect_overlap"] & bridge["qtl_bridge_available"]).sum()
                ),
                "any_support_bridge_pair_count": int(bridge["any_support_bridge_available"].sum()),
                "truth_label_pair_count": int(bridge["bridge_is_truth_label"].sum()),
            }
        ]
    )
    query_summary = (
        bridge.groupby("variant_id", dropna=False)
        .agg(
            candidate_pair_count=("pair_id", "size"),
            mpra_variant_effect_available=("mpra_variant_effect_overlap", "max"),
            abc_or_re2g_bridge_available=("abc_or_re2g_bridge_available", "max"),
            qtl_bridge_available=("qtl_bridge_available", "max"),
            any_support_bridge_available=("any_support_bridge_available", "max"),
            truth_label_available=("bridge_is_truth_label", "max"),
        )
        .reset_index()
    )
    return pair_summary, query_summary


def _freeze_output_manifest(output: Path, schema_version: str) -> None:
    freeze_path = output / "v4_5_freeze_manifest.json"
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


def run_v4_5_mpra_to_gene_bridge_audit(
    config: V45MpraGeneBridgeConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    paths = {
        "mpra_registry": _path(config.mpra_registry),
        "candidate_universe": _path(config.candidate_universe),
        "abc_overlap_registry": _path(config.abc_overlap_registry),
        "qtl_checksum_manifest": _path(config.qtl_checksum_manifest),
        "v44_candidate_overlap": _path(config.v44_candidate_overlap),
        "output_dir": _path(config.output_dir),
    }
    missing = [name for name, path in paths.items() if path is None or (name != "output_dir" and not path.exists())]
    if missing:
        raise FileNotFoundError("missing required V4.5 input(s): " + ", ".join(missing))
    output = paths["output_dir"]
    assert output is not None
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    (output / "scripts").mkdir(exist_ok=True)

    mpra = _prepare_mpra(_read_frame(paths["mpra_registry"]))
    candidate = _read_frame(paths["candidate_universe"])
    abc = _read_frame(paths["abc_overlap_registry"])
    qtl_manifest = _read_frame(paths["qtl_checksum_manifest"])

    mpra_query = _mpra_by_query(candidate, mpra)
    mpra_query.to_csv(output / "v4_5_mpra_query_variant_effect_bridge.tsv", sep="\t", index=False)
    qtl_edges = _load_qtl_variant_gene_edges(qtl_manifest, config.max_qtl_files)
    qtl_edges.to_parquet(output / "v4_5_qtl_variant_gene_bridge_edges.parquet", index=False)

    bridge = _build_bridge_table(candidate, abc, mpra_query, qtl_edges)
    bridge.to_parquet(output / "v4_5_mpra_to_gene_bridge_pairs.parquet", index=False)
    bridge.head(2000).to_csv(
        output / "v4_5_mpra_to_gene_bridge_pairs_preview.tsv",
        sep="\t",
        index=False,
    )
    pair_summary, query_summary = _summaries(bridge)
    pair_summary.to_csv(output / "v4_5_bridge_pair_summary.tsv", sep="\t", index=False)
    query_summary.to_csv(output / "v4_5_bridge_query_summary.tsv", sep="\t", index=False)

    total_queries = int(query_summary.shape[0])
    support_queries = int(query_summary["any_support_bridge_available"].sum())
    truth_queries = int(query_summary["truth_label_available"].sum())
    support_query_fraction = support_queries / max(1, total_queries)
    qtl_bridge_pairs = int(pair_summary.loc[0, "qtl_bridge_pair_count"])
    abc_bridge_pairs = int(pair_summary.loc[0, "abc_or_re2g_bridge_pair_count"])
    truth_pairs = int(pair_summary.loc[0, "truth_label_pair_count"])
    gate_pass = bool(
        support_query_fraction >= config.min_bridge_query_fraction
        and truth_pairs >= config.min_bridge_positive_pairs
    )
    decision = {
        "schema_version": "4.5.0",
        "overall_decision": "SUPPORT_BRIDGE_FOUND_GENE_LEVEL_DENOMINATOR_STILL_BLOCKED",
        "performance_claim_allowed": False,
        "total_candidate_queries": total_queries,
        "support_bridge_query_count": support_queries,
        "support_bridge_query_fraction": support_query_fraction,
        "truth_label_query_count": truth_queries,
        "mpra_variant_effect_pair_count": int(pair_summary.loc[0, "mpra_variant_effect_pair_count"]),
        "abc_or_re2g_bridge_pair_count": abc_bridge_pairs,
        "qtl_bridge_pair_count": qtl_bridge_pairs,
        "any_support_bridge_pair_count": int(pair_summary.loc[0, "any_support_bridge_pair_count"]),
        "truth_label_pair_count": truth_pairs,
        "gene_level_denominator_gate": "PASS" if gate_pass else "FAIL",
        "failure_reasons": [
            "bridges_are_support_annotations_not_target_gene_truth",
            "mpra_variant_effect_records_do_not_identify_target_gene",
            "no_assayed_gene-level_nonhit_denominator_created",
        ],
        "allowed_next_use": [
            "prioritize MPRA-overlap candidate genes for manual/external evidence review",
            "annotate candidate pairs with QTL/ABC/rE2G support",
            "select loci for targeted gene-level perturbation denominator rescue",
        ],
        "forbidden_next_use": [
            "treat bridge support as gene-level positive label",
            "treat no bridge as gene-level negative label",
            "performance claim for 3D-RPFM ranking",
        ],
    }
    (output / "v4_5_mpra_gene_bridge_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report = f"""# 3D-RPFM V4.5 MPRA-to-gene bridge audit

This audit asks whether V4.3 MPRA variant-effect evidence can be connected to
candidate genes through the current candidate universe, ABC/rE2G support, and
frozen eQTL Catalogue SuSiE credible sets.

## Results

- Candidate queries: {total_queries}
- Queries with any support bridge: {support_queries} ({support_query_fraction:.4f})
- MPRA variant-effect candidate pairs: {int(pair_summary.loc[0, "mpra_variant_effect_pair_count"])}
- ABC/rE2G-supported MPRA bridge pairs: {abc_bridge_pairs}
- QTL-supported MPRA bridge pairs: {qtl_bridge_pairs}
- Truth-label bridge pairs: {truth_pairs}

## Decision

`{decision["overall_decision"]}`

The bridge evidence is useful as support annotation, but it remains insufficient
as a gene-level denominator because MPRA variant-effect records do not identify
target genes and missing bridges are not assayed non-hits.
"""
    (output / "v4_5_mpra_gene_bridge_report.md").write_text(report, encoding="utf-8")
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": "4.5.0",
                "analysis": "mpra_to_gene_bridge_audit",
                **{key: str(value) for key, value in paths.items() if value is not None},
            },
            input_paths=[value for key, value in paths.items() if key != "output_dir" and value is not None],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    _freeze_output_manifest(output, "4.5.0")
    return decision
