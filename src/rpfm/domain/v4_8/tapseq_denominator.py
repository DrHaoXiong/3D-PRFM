from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from rpfm.domain.tapseq import (
    _library_frame,
    _observed_screen_targets,
    _read_target_genes,
    _significant_pairs,
)
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.8.0"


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
class V48TapseqDenominatorConfig:
    v47_output_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/"
        "v4_7_denominator_freeze_tapseq_rescue_20260630"
    )
    v47_raw_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/raw/perturbation_denominator/v4_7_20260630"
    )
    candidate_universe: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629/"
        "v4_candidate_universe.parquet"
    )
    output_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/"
        "v4_8_tapseq_denominator_reconstruction_20260630"
    )
    random_seed: int = 20260630
    min_positive_pairs: int = 20
    min_assayed_nonhit_pairs: int = 200
    min_direct_supported_positive_pairs: int = 50
    min_direct_supported_nonhit_pairs: int = 200
    min_direct_supported_query_fraction: float = 0.05
    min_multi_gene_direct_supported_queries: int = 20


def _parse_interval(value: object) -> tuple[str, int, int] | None:
    text = str(value)
    match = re.match(r"^(chr[0-9XYM]+):(\d+)-(\d+)", text)
    if not match:
        return None
    start = int(match.group(2))
    end = int(match.group(3))
    if end < start:
        return None
    return match.group(1), start, end


def _read_bed_projection(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["chrom_grch38", "start_grch38", "end_grch38", "element_id_hg19", "score", "strand"],
    )
    frame["element_id_grch38"] = (
        frame.chrom_grch38.astype(str)
        + ":"
        + frame.start_grch38.astype(int).astype(str)
        + "-"
        + frame.end_grch38.astype(int).astype(str)
    )
    return frame[
        [
            "element_id_hg19",
            "chrom_grch38",
            "start_grch38",
            "end_grch38",
            "element_id_grch38",
        ]
    ].copy()


def _load_tapseq_inputs(v47_output: Path, v47_raw: Path) -> dict[str, Any]:
    supplement = v47_output / "tapseq_extracted_supplement.json"
    status_root = v47_raw / "tapseq_2020_gse135497" / "geo_status"
    github = v47_raw / "tapseq_2020_gse135497" / "github"
    paths = {
        "supplement": supplement,
        "status_root": status_root,
        "chr8_vector_targets": github / "meta_data" / "vector_targets_chr8_screen.csv",
        "chr11_vector_targets": github / "meta_data" / "vector_targets_chr11_screen.csv",
        "chr8_target_gtf": github / "meta_data" / "target_gene_panels" / "target_genes_chr8_screen.gtf",
        "chr11_target_gtf": github / "meta_data" / "target_gene_panels" / "target_genes_chr11_screen.gtf",
        "chr8_bed": github / "meta_data" / "enhancers_chr8_screen.bed",
        "chr11_bed": github / "meta_data" / "enhancers_chr11_screen.bed",
    }
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("missing V4.8 TAP-seq input(s): " + ", ".join(missing))
    return paths


def _build_observed_enhancer_registry(
    payload: dict[str, Any],
    paths: dict[str, Path],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    enhancers = pd.concat(
        [
            _library_frame(payload, "chr8_library", "8"),
            _library_frame(payload, "chr11_library", "11"),
        ],
        ignore_index=True,
    ).rename(columns={"chr": "chrom_hg19", "start": "start_hg19", "end": "end_hg19"})
    enhancers["element_id_hg19"] = enhancers["Element name"]
    observed_targets, status_file_count = _observed_screen_targets(
        paths["status_root"],
        paths["chr8_vector_targets"],
        paths["chr11_vector_targets"],
    )
    observed_by_chr = {
        "chr8": observed_targets.get("chr8", set()),
        "chr11": observed_targets.get("chr11", set()),
    }
    enhancers["observed_in_geo_status"] = [
        element in observed_by_chr.get(str(chrom), set())
        for chrom, element in zip(enhancers.chrom_hg19, enhancers.element_id_hg19, strict=True)
    ]
    projection = pd.concat(
        [
            _read_bed_projection(paths["chr8_bed"]),
            _read_bed_projection(paths["chr11_bed"]),
        ],
        ignore_index=True,
    )
    projection = projection.loc[
        projection.element_id_hg19.astype(str).isin(set(enhancers.element_id_hg19.astype(str)))
    ].copy()
    if projection.duplicated("element_id_hg19").any():
        duplicated = projection.loc[
            projection.duplicated("element_id_hg19", keep=False),
            "element_id_hg19",
        ]
        raise ValueError(
            "duplicate TAP-seq enhancer BED projection IDs after library filtering: "
            + ", ".join(sorted(set(map(str, duplicated)))[:10])
        )
    enhancers = enhancers.merge(projection, on="element_id_hg19", how="left", validate="one_to_one")
    enhancers["coordinate_mapping_status"] = enhancers["element_id_grch38"].notna().map(
        {True: "mapped_by_TAPseq_GitHub_BED", False: "missing_bed_projection"}
    )
    audit = {
        "library_enhancer_count": int(len(enhancers)),
        "observed_enhancer_count": int(enhancers.observed_in_geo_status.sum()),
        "unobserved_library_enhancer_count": int((~enhancers.observed_in_geo_status).sum()),
        "bed_mapped_enhancer_count": int(enhancers.element_id_grch38.notna().sum()),
        "status_file_count": int(status_file_count),
        "observed_chr8_enhancer_count": int(
            enhancers.loc[enhancers.chrom_hg19.eq("chr8"), "observed_in_geo_status"].sum()
        ),
        "observed_chr11_enhancer_count": int(
            enhancers.loc[enhancers.chrom_hg19.eq("chr11"), "observed_in_geo_status"].sum()
        ),
    }
    return enhancers, audit


def _build_target_genes(paths: dict[str, Path]) -> pd.DataFrame:
    return pd.concat(
        [
            _read_target_genes(paths["chr8_target_gtf"], "8"),
            _read_target_genes(paths["chr11_target_gtf"], "11"),
        ],
        ignore_index=True,
    ).rename(columns={"chr": "chrom_hg19"})


def _build_label_registry(
    enhancers: pd.DataFrame,
    target_genes: pd.DataFrame,
    payload: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    observed = enhancers.loc[
        enhancers.observed_in_geo_status & enhancers.element_id_grch38.notna()
    ].copy()
    universe = observed.merge(target_genes, on="chrom_hg19", how="inner", validate="many_to_many")
    significant = _significant_pairs(payload)
    all_positive_keys = set(
        zip(significant["Element name"].astype(str), significant.gene_symbol.astype(str), strict=True)
    )
    universe_keys = set(
        zip(universe.element_id_hg19.astype(str), universe.gene_symbol.astype(str), strict=True)
    )
    positive_keys = all_positive_keys.intersection(universe_keys)
    universe["label_status"] = [
        "positive" if key in positive_keys else "assayed_nonhit"
        for key in zip(universe.element_id_hg19.astype(str), universe.gene_symbol.astype(str), strict=True)
    ]
    universe = universe.merge(
        significant.rename(
            columns={
                "Element name": "element_id_hg19",
                "gene_symbol": "gene_symbol",
            }
        ),
        on=["element_id_hg19", "gene_symbol"],
        how="left",
        validate="many_to_one",
    )
    excluded_positive_keys = all_positive_keys.difference(positive_keys)
    excluded = significant[
        [
            (str(row["Element name"]), str(row.gene_symbol)) in excluded_positive_keys
            for _, row in significant.iterrows()
        ]
    ].copy()
    noncontrol_excluded = excluded.loc[
        ~excluded.note.fillna("").astype(str).str.contains("control enhancer", case=False)
    ].copy()
    universe["query_id"] = universe["element_id_grch38"]
    universe["pair_id"] = universe["query_id"] + "|" + universe["gene_id"].astype(str)
    universe["context_id"] = "K562"
    universe["assay_batch"] = "Schraivogel2020_TAPseq_screen"
    universe["evidence_level"] = "element_gene"
    universe["heldout_status"] = "external_candidate_not_previously_primary_training"
    universe["coordinate_build"] = "GRCh38_from_TAPseq_GitHub_BED"
    universe["reason_codes"] = [
        "table_s3_significant_pair" if status == "positive" else "observed_element_same_chromosome_gene_nonhit"
        for status in universe.label_status
    ]
    counts = universe.groupby("query_id", sort=False).gene_id.nunique().rename("candidate_gene_count")
    universe = universe.merge(counts.reset_index(), on="query_id", how="left", validate="many_to_one")
    query_registry = (
        universe.groupby(
            [
                "query_id",
                "element_id_hg19",
                "chrom_hg19",
                "start_hg19",
                "end_hg19",
                "chrom_grch38",
                "start_grch38",
                "end_grch38",
                "element_id_grch38",
            ],
            dropna=False,
        )
        .agg(
            candidate_gene_count=("gene_id", "nunique"),
            positive_pair_count=("label_status", lambda x: int((x == "positive").sum())),
            assayed_nonhit_pair_count=("label_status", lambda x: int((x == "assayed_nonhit").sum())),
        )
        .reset_index()
    )
    audit = {
        "table_s3_positive_pair_count": int(len(significant)),
        "official_screen_positive_pair_count": int((universe.label_status == "positive").sum()),
        "excluded_control_positive_pair_count": int(
            excluded.note.fillna("").astype(str).str.contains("control enhancer", case=False).sum()
        ),
        "excluded_noncontrol_positive_pair_count": int(len(noncontrol_excluded)),
        "assayed_pair_count": int(len(universe)),
        "assayed_nonhit_pair_count": int((universe.label_status == "assayed_nonhit").sum()),
        "query_count": int(universe.query_id.nunique()),
        "multi_gene_query_count": int(query_registry.candidate_gene_count.gt(1).sum()),
        "target_gene_count": int(target_genes.gene_id.nunique()),
    }
    return universe, query_registry, audit


def _read_candidate_universe(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path, sep="\t" if path.suffix in {".tsv", ".txt"} else ",")
    required = {"pair_id", "query_id", "gene_id"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"candidate universe is missing columns: {sorted(missing)}")
    parsed = frame["query_id"].map(_parse_interval)
    frame = frame.copy()
    frame["candidate_chrom"] = [entry[0] if entry else "" for entry in parsed]
    frame["candidate_start"] = [entry[1] if entry else -1 for entry in parsed]
    frame["candidate_end"] = [entry[2] if entry else -1 for entry in parsed]
    for column in ["contact_available", "variant_effect_available", "abc_available", "re2g_available"]:
        if column not in frame.columns:
            frame[column] = False
        frame[column] = frame[column].fillna(False).astype(bool)
    frame["direct_supported_candidate"] = frame.contact_available | frame.variant_effect_available
    frame["abc_or_re2g_supported_candidate"] = frame.abc_available | frame.re2g_available
    frame["any_supported_candidate"] = (
        frame.direct_supported_candidate | frame.abc_or_re2g_supported_candidate
    )
    return frame


def _interval_overlap(left_start: int, left_end: int, right_start: int, right_end: int) -> bool:
    return int(left_start) < int(right_end) and int(right_start) < int(left_end)


def _build_overlap_registry(label_registry: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame:
    candidate_cols = [
        "query_id",
        "gene_id",
        "candidate_chrom",
        "candidate_start",
        "candidate_end",
        "contact_available",
        "variant_effect_available",
        "abc_available",
        "re2g_available",
        "direct_supported_candidate",
        "abc_or_re2g_supported_candidate",
        "any_supported_candidate",
    ]
    if "candidate_gene_count" in candidate.columns:
        candidate_cols.append("candidate_gene_count")
    rows: list[dict[str, Any]] = []
    candidate_sub = candidate.loc[:, candidate_cols].drop_duplicates()
    for chrom, labels_chr in label_registry.groupby("chrom_grch38", sort=False):
        cand_chr = candidate_sub.loc[candidate_sub.candidate_chrom.eq(chrom)].copy()
        if cand_chr.empty:
            continue
        for query in labels_chr[
            ["query_id", "start_grch38", "end_grch38"]
        ].drop_duplicates().itertuples(index=False):
            overlaps = cand_chr.loc[
                [
                    _interval_overlap(query.start_grch38, query.end_grch38, row.candidate_start, row.candidate_end)
                    for row in cand_chr.itertuples(index=False)
                ]
            ].copy()
            if overlaps.empty:
                continue
            overlaps["tapseq_query_id"] = query.query_id
            rows.append(overlaps)
    if not rows:
        label = label_registry.copy()
        label["overlaps_current_candidate_query"] = False
        label["overlaps_current_candidate_pair"] = False
        label["direct_supported_overlap"] = False
        label["abc_or_re2g_overlap"] = False
        label["any_supported_overlap"] = False
        return label
    query_overlap = pd.concat(rows, ignore_index=True)
    pair_support = (
        query_overlap.groupby(["tapseq_query_id", "gene_id"], dropna=False)
        .agg(
            overlaps_current_candidate_pair=("query_id", lambda x: True),
            overlapping_candidate_query_count=("query_id", "nunique"),
            direct_supported_overlap=("direct_supported_candidate", "max"),
            abc_or_re2g_overlap=("abc_or_re2g_supported_candidate", "max"),
            any_supported_overlap=("any_supported_candidate", "max"),
            contact_overlap=("contact_available", "max"),
            variant_effect_overlap=("variant_effect_available", "max"),
            abc_overlap=("abc_available", "max"),
            re2g_overlap=("re2g_available", "max"),
        )
        .reset_index()
        .rename(columns={"tapseq_query_id": "query_id"})
    )
    query_only = (
        query_overlap.groupby("tapseq_query_id", dropna=False)
        .agg(overlaps_current_candidate_query=("query_id", lambda x: True))
        .reset_index()
        .rename(columns={"tapseq_query_id": "query_id"})
    )
    out = label_registry.merge(query_only, on="query_id", how="left")
    out = out.merge(pair_support, on=["query_id", "gene_id"], how="left")
    for column in [
        "overlaps_current_candidate_query",
        "overlaps_current_candidate_pair",
        "direct_supported_overlap",
        "abc_or_re2g_overlap",
        "any_supported_overlap",
        "contact_overlap",
        "variant_effect_overlap",
        "abc_overlap",
        "re2g_overlap",
    ]:
        out[column] = out[column].fillna(False).astype(bool)
    out["overlapping_candidate_query_count"] = out["overlapping_candidate_query_count"].fillna(0).astype(int)
    return out


def _summaries(
    label_registry: pd.DataFrame,
    query_registry: pd.DataFrame,
    overlap_registry: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    supervised = label_registry[label_registry.label_status.isin(["positive", "assayed_nonhit"])]
    overlap = overlap_registry[overlap_registry.label_status.isin(["positive", "assayed_nonhit"])]
    rows = [
        {
            "metric_group": "denominator",
            "query_count": int(supervised.query_id.nunique()),
            "pair_count": int(len(supervised)),
            "positive_pair_count": int((supervised.label_status == "positive").sum()),
            "assayed_nonhit_pair_count": int((supervised.label_status == "assayed_nonhit").sum()),
            "multi_gene_query_count": int(query_registry.candidate_gene_count.gt(1).sum()),
            "median_candidate_genes_per_query": float(query_registry.candidate_gene_count.median()),
            "direct_supported_pair_count": 0,
            "direct_supported_positive_pair_count": 0,
            "direct_supported_nonhit_pair_count": 0,
            "direct_supported_query_count": 0,
            "direct_supported_query_fraction": 0.0,
            "multi_gene_direct_supported_query_count": 0,
            "abc_or_re2g_pair_count": 0,
            "any_supported_pair_count": 0,
        },
        {
            "metric_group": "overlap_with_current_candidate_universe",
            "query_count": int(overlap.loc[overlap.overlaps_current_candidate_query, "query_id"].nunique()),
            "pair_count": int(overlap.overlaps_current_candidate_pair.sum()),
            "positive_pair_count": int(
                (overlap.overlaps_current_candidate_pair & overlap.label_status.eq("positive")).sum()
            ),
            "assayed_nonhit_pair_count": int(
                (overlap.overlaps_current_candidate_pair & overlap.label_status.eq("assayed_nonhit")).sum()
            ),
            "multi_gene_query_count": int(
                overlap.loc[overlap.overlaps_current_candidate_query]
                .groupby("query_id", sort=False)
                .gene_id.nunique()
                .gt(1)
                .sum()
            ),
            "median_candidate_genes_per_query": float(
                overlap.loc[overlap.overlaps_current_candidate_query]
                .groupby("query_id", sort=False)
                .gene_id.nunique()
                .median()
            )
            if bool(overlap.overlaps_current_candidate_query.any())
            else 0.0,
            "direct_supported_pair_count": int(overlap.direct_supported_overlap.sum()),
            "direct_supported_positive_pair_count": int(
                (overlap.direct_supported_overlap & overlap.label_status.eq("positive")).sum()
            ),
            "direct_supported_nonhit_pair_count": int(
                (overlap.direct_supported_overlap & overlap.label_status.eq("assayed_nonhit")).sum()
            ),
            "direct_supported_query_count": int(
                overlap.loc[overlap.direct_supported_overlap, "query_id"].nunique()
            ),
            "direct_supported_query_fraction": float(
                overlap.groupby("query_id", sort=False).direct_supported_overlap.any().mean()
            )
            if overlap.query_id.nunique()
            else 0.0,
            "multi_gene_direct_supported_query_count": int(
                overlap.loc[overlap.direct_supported_overlap]
                .groupby("query_id", sort=False)
                .gene_id.nunique()
                .gt(1)
                .sum()
            ),
            "abc_or_re2g_pair_count": int(overlap.abc_or_re2g_overlap.sum()),
            "any_supported_pair_count": int(overlap.any_supported_overlap.sum()),
        },
    ]
    by_label = (
        overlap.groupby("label_status", dropna=False)
        .agg(
            pair_count=("pair_id", "size"),
            query_count=("query_id", "nunique"),
            overlap_pair_count=("overlaps_current_candidate_pair", "sum"),
            direct_supported_pair_count=("direct_supported_overlap", "sum"),
            abc_or_re2g_pair_count=("abc_or_re2g_overlap", "sum"),
            any_supported_pair_count=("any_supported_overlap", "sum"),
        )
        .reset_index()
    )
    return pd.DataFrame(rows), by_label


def _decision(
    config: V48TapseqDenominatorConfig,
    audit: dict[str, Any],
    summary: pd.DataFrame,
) -> dict[str, Any]:
    denominator = summary.loc[summary.metric_group.eq("denominator")].iloc[0].to_dict()
    overlap = summary.loc[summary.metric_group.eq("overlap_with_current_candidate_universe")].iloc[0].to_dict()
    denominator_failures: list[str] = []
    if int(denominator["positive_pair_count"]) < config.min_positive_pairs:
        denominator_failures.append("positive_pairs_below_threshold")
    if int(denominator["assayed_nonhit_pair_count"]) < config.min_assayed_nonhit_pairs:
        denominator_failures.append("assayed_nonhits_below_threshold")
    if int(audit.get("excluded_noncontrol_positive_pair_count", 0)) > 0:
        denominator_failures.append("noncontrol_positive_pairs_excluded")
    if int(audit.get("observed_enhancer_count", 0)) <= 0:
        denominator_failures.append("no_observed_enhancers")
    ident_failures: list[str] = []
    if int(overlap["direct_supported_positive_pair_count"]) < config.min_direct_supported_positive_pairs:
        ident_failures.append("direct_supported_positive_pairs_below_threshold")
    if int(overlap["direct_supported_nonhit_pair_count"]) < config.min_direct_supported_nonhit_pairs:
        ident_failures.append("direct_supported_nonhit_pairs_below_threshold")
    if float(overlap["direct_supported_query_fraction"]) < config.min_direct_supported_query_fraction:
        ident_failures.append("direct_supported_query_fraction_below_threshold")
    if (
        int(overlap["multi_gene_direct_supported_query_count"])
        < config.min_multi_gene_direct_supported_queries
    ):
        ident_failures.append("multi_gene_direct_supported_queries_below_threshold")
    denominator_gate = "PASS" if not denominator_failures else "FAIL"
    identifiability_gate = "PASS" if denominator_gate == "PASS" and not ident_failures else "FAIL"
    if identifiability_gate == "PASS":
        overall = "GO_TAPSEQ_IDENTIFIABLE_FOR_DIRECT_SUPPORTED_EVALUATION"
    elif denominator_gate == "PASS":
        overall = "PARTIAL_GO_DENOMINATOR_RECONSTRUCTED_CURRENT_OVERLAP_NOT_IDENTIFIABLE"
    else:
        overall = "NO_GO_TAPSEQ_DENOMINATOR_QC_FAILED"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": overall,
        "performance_claim_allowed": False,
        "denominator_gate": denominator_gate,
        "denominator_gate_failures": denominator_failures,
        "direct_supported_identifiability_gate": identifiability_gate,
        "direct_supported_identifiability_failures": ident_failures,
        "positive_pair_count": int(denominator["positive_pair_count"]),
        "assayed_nonhit_pair_count": int(denominator["assayed_nonhit_pair_count"]),
        "query_count": int(denominator["query_count"]),
        "multi_gene_query_count": int(denominator["multi_gene_query_count"]),
        "direct_supported_positive_pair_count": int(overlap["direct_supported_positive_pair_count"]),
        "direct_supported_nonhit_pair_count": int(overlap["direct_supported_nonhit_pair_count"]),
        "direct_supported_query_fraction": float(overlap["direct_supported_query_fraction"]),
        "multi_gene_direct_supported_query_count": int(
            overlap["multi_gene_direct_supported_query_count"]
        ),
        "current_candidate_overlap_pair_count": int(overlap["pair_count"]),
        "abc_or_re2g_overlap_pair_count": int(overlap["abc_or_re2g_pair_count"]),
        "any_supported_overlap_pair_count": int(overlap["any_supported_pair_count"]),
        "allowed_next_use": [
            "use TAP-seq as reconstructed external denominator for coverage diagnostics",
            "use positive/nonhit labels only within observed enhancer x assayed-gene universe",
            "use current-candidate overlap only as support/identifiability audit",
        ],
        "forbidden_next_use": [
            "treat unobserved TAP-seq enhancers as nonhits",
            "claim direct-supported performance if identifiability gate fails",
            "treat missing current-candidate overlap as a negative label",
        ],
    }


def _write_report(output: Path, decision: dict[str, Any], summary: pd.DataFrame) -> None:
    denominator = summary.loc[summary.metric_group.eq("denominator")].iloc[0]
    overlap = summary.loc[summary.metric_group.eq("overlap_with_current_candidate_universe")].iloc[0]
    report = f"""# 3D-RPFM V4.8 TAP-seq denominator reconstruction

This sprint reconstructs the TAP-seq observed enhancer × same-chromosome target-gene
denominator from the V4.7 frozen files. It does not train, tune, or make a
performance claim.

## Decision

`{decision["overall_decision"]}`

- Denominator gate: `{decision["denominator_gate"]}`
- Direct-supported identifiability gate: `{decision["direct_supported_identifiability_gate"]}`
- Performance claim allowed: `{decision["performance_claim_allowed"]}`

## Reconstructed denominator

- Queries: {int(denominator.query_count)}
- Pairs: {int(denominator.pair_count)}
- Positives: {int(denominator.positive_pair_count)}
- Assayed nonhits: {int(denominator.assayed_nonhit_pair_count)}
- Multi-gene queries: {int(denominator.multi_gene_query_count)}
- Median candidate genes/query: {float(denominator.median_candidate_genes_per_query):.2f}

## Overlap with current 3D-RPFM candidate universe

- Overlapping queries: {int(overlap.query_count)}
- Overlapping pairs: {int(overlap.pair_count)}
- Direct-supported positives: {int(overlap.direct_supported_positive_pair_count)}
- Direct-supported nonhits: {int(overlap.direct_supported_nonhit_pair_count)}
- Direct-supported query fraction: {float(overlap.direct_supported_query_fraction):.4f}
- Multi-gene direct-supported queries: {int(overlap.multi_gene_direct_supported_query_count)}
- ABC/rE2G overlapping pairs: {int(overlap.abc_or_re2g_pair_count)}
- Any-supported overlapping pairs: {int(overlap.any_supported_pair_count)}

## Boundary

TAP-seq denominator labels are valid only for observed enhancer × assayed gene
pairs. Current-candidate overlap is a support/identifiability audit, not a rule
for constructing positives or negatives.
"""
    (output / "v4_8_tapseq_denominator_report.md").write_text(report, encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_8_freeze_manifest.json"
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


def run_v4_8_tapseq_denominator_reconstruction(
    config: V48TapseqDenominatorConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    v47_output = _path(config.v47_output_dir)
    v47_raw = _path(config.v47_raw_dir)
    candidate_path = _path(config.candidate_universe)
    output = _path(config.output_dir)
    if v47_output is None or v47_raw is None or candidate_path is None or output is None:
        raise ValueError("V4.8 paths must be defined")
    if not candidate_path.exists():
        raise FileNotFoundError(f"missing candidate universe: {candidate_path}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    (output / "scripts").mkdir(exist_ok=True)

    paths = _load_tapseq_inputs(v47_output, v47_raw)
    payload = json.loads(Path(paths["supplement"]).read_text(encoding="utf-8"))
    enhancers, enhancer_audit = _build_observed_enhancer_registry(payload, paths)
    target_genes = _build_target_genes(paths)
    label_registry, query_registry, label_audit = _build_label_registry(
        enhancers, target_genes, payload
    )
    candidate = _read_candidate_universe(candidate_path)
    overlap_registry = _build_overlap_registry(label_registry, candidate)
    summary, by_label = _summaries(label_registry, query_registry, overlap_registry)
    audit = {**enhancer_audit, **label_audit}
    decision = _decision(config, audit, summary)

    enhancers.to_csv(output / "v4_8_tapseq_enhancer_observation_audit.tsv", sep="\t", index=False)
    target_genes.to_csv(output / "v4_8_tapseq_target_gene_registry.tsv", sep="\t", index=False)
    label_registry.to_parquet(output / "v4_8_tapseq_label_registry.parquet", index=False)
    label_registry.to_csv(output / "v4_8_tapseq_label_registry.tsv", sep="\t", index=False)
    query_registry.to_csv(output / "v4_8_tapseq_query_registry.tsv", sep="\t", index=False)
    overlap_registry.to_parquet(output / "v4_8_tapseq_current_candidate_overlap.parquet", index=False)
    overlap_registry.head(5000).to_csv(
        output / "v4_8_tapseq_current_candidate_overlap_preview.tsv",
        sep="\t",
        index=False,
    )
    summary.to_csv(output / "v4_8_tapseq_summary_metrics.tsv", sep="\t", index=False)
    by_label.to_csv(output / "v4_8_tapseq_overlap_by_label.tsv", sep="\t", index=False)
    (output / "v4_8_tapseq_reconstruction_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "v4_8_tapseq_identifiability_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_report(output, decision, summary)
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "tapseq_denominator_reconstruction",
                "v47_output_dir": str(v47_output),
                "v47_raw_dir": str(v47_raw),
                "candidate_universe": str(candidate_path),
                "output_dir": str(output),
                "min_positive_pairs": config.min_positive_pairs,
                "min_assayed_nonhit_pairs": config.min_assayed_nonhit_pairs,
                "min_direct_supported_positive_pairs": config.min_direct_supported_positive_pairs,
                "min_direct_supported_nonhit_pairs": config.min_direct_supported_nonhit_pairs,
                "min_direct_supported_query_fraction": config.min_direct_supported_query_fraction,
                "min_multi_gene_direct_supported_queries": config.min_multi_gene_direct_supported_queries,
                "no_training": True,
                "no_tuning": True,
                "no_performance_claim": True,
            },
            input_paths=[
                paths["supplement"],
                *sorted(Path(paths["status_root"]).glob("*_TASC_SCREEN_*.pertStatus.csv.gz")),
                paths["chr8_vector_targets"],
                paths["chr11_vector_targets"],
                paths["chr8_target_gtf"],
                paths["chr11_target_gtf"],
                paths["chr8_bed"],
                paths["chr11_bed"],
                candidate_path,
            ],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    _freeze_manifest(output)
    return decision
