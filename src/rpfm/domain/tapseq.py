from __future__ import annotations

import json
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from rpfm.contracts import SCHEMA_VERSION
from rpfm.errors import SchemaError
from rpfm.learning.crispr import (
    NASSER_DOMAIN_FEATURES,
    _liftover_factory,
    _map_nasser_genes,
    _project_elements_to_nasser,
    gencode_gene_map,
    hgnc_previous_symbol_map,
)


def _read_target_genes(gtf_path: str | Path, screen_chrom: str) -> pd.DataFrame:
    records: dict[str, dict[str, str]] = {}
    with Path(gtf_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            columns = line.rstrip("\n").split("\t")
            if len(columns) != 9 or columns[0] != screen_chrom:
                continue
            attributes = {}
            for field in columns[8].split(";"):
                field = field.strip()
                if " " in field:
                    key, value = field.split(" ", maxsplit=1)
                    attributes[key] = value.strip().strip('"')
            gene_id = attributes.get("gene_id", "").split(".", maxsplit=1)[0]
            gene_symbol = attributes.get("gene_name", "")
            if gene_id and gene_symbol:
                records[gene_id] = {
                    "gene_id": gene_id,
                    "gene_symbol": gene_symbol,
                    "chr": f"chr{screen_chrom}",
                }
    if not records:
        raise SchemaError(f"TAP-seq target GTF has no chr{screen_chrom} genes: {gtf_path}")
    return pd.DataFrame(records.values()).sort_values("gene_id").reset_index(drop=True)


def _library_frame(payload: dict[str, object], key: str, chrom: str) -> pd.DataFrame:
    rows = payload.get(key)
    if not isinstance(rows, list) or len(rows) < 2:
        raise SchemaError(f"TAP-seq extracted supplement is missing {key}")
    header = [str(value) for value in rows[0]]
    frame = pd.DataFrame(rows[1:], columns=header)
    coordinate_column = "Coordinates (hg19)"
    if coordinate_column not in frame:
        raise SchemaError(f"TAP-seq {key} is missing {coordinate_column}")
    intervals = frame[coordinate_column].astype(str).str.extract(
        r"^(chr[^:]+):(\d+)-(\d+)$"
    )
    intervals.columns = ["chr", "start", "end"]
    if intervals.isna().any(axis=None):
        raise SchemaError(f"TAP-seq {key} contains malformed enhancer coordinates")
    intervals[["start", "end"]] = intervals[["start", "end"]].astype(int)
    intervals["Element name"] = frame[coordinate_column].astype(str)
    intervals = intervals.drop_duplicates().reset_index(drop=True)
    if not intervals.chr.eq(f"chr{chrom}").all():
        raise SchemaError(f"TAP-seq {key} contains the wrong chromosome")
    return intervals


def _significant_pairs(payload: dict[str, object]) -> pd.DataFrame:
    rows = payload.get("significant_pairs")
    if not isinstance(rows, list) or len(rows) < 2:
        raise SchemaError("TAP-seq extracted supplement is missing significant_pairs")
    frame = pd.DataFrame(rows[1:], columns=[str(value) for value in rows[0]])
    required = {"Enhancer (hg19 coordinates)", "Gene", "FDR"}
    if missing := required.difference(frame.columns):
        raise SchemaError(f"TAP-seq Table S3 is missing columns: {sorted(missing)}")
    frame = frame.rename(
        columns={
            "Enhancer (hg19 coordinates)": "Element name",
            "Gene": "gene_symbol",
            "FDR": "reported_fdr",
            "Note": "note",
        }
    )
    if frame.duplicated(["Element name", "gene_symbol"]).any():
        raise SchemaError("TAP-seq Table S3 contains duplicate enhancer-gene labels")
    frame["note"] = frame.get("note", "").fillna("").astype(str)
    return frame[["Element name", "gene_symbol", "reported_fdr", "note"]].copy()


def _observed_screen_targets(
    status_root: str | Path,
    chr8_vector_targets_path: str | Path,
    chr11_vector_targets_path: str | Path,
) -> tuple[dict[str, set[str]], int]:
    root = Path(status_root)
    files = sorted(root.glob("*_TASC_SCREEN_*.pertStatus.csv.gz"))
    if not files:
        raise SchemaError("TAP-seq GEO perturbation-status files are missing")
    observed_ids: dict[str, set[str]] = {"chr8": set(), "chr11": set()}
    for path in files:
        sample = "chr8" if "_chr8_" in path.name else "chr11" if "_chr11_" in path.name else None
        if sample is None:
            raise SchemaError(f"unexpected TAP-seq screen status filename: {path.name}")
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            next(handle)
            for line in handle:
                perturbation_id, separator, observations = line.partition(",")
                if not separator:
                    raise SchemaError(f"malformed TAP-seq status row in {path.name}")
                if ",1" in "," + observations.rstrip("\n"):
                    observed_ids[sample].add(perturbation_id)
    target_paths = {
        "chr8": Path(chr8_vector_targets_path),
        "chr11": Path(chr11_vector_targets_path),
    }
    targets: dict[str, set[str]] = {}
    for sample, path in target_paths.items():
        mapping = pd.read_csv(path)
        if mapping.shape[1] != 2:
            raise SchemaError(f"TAP-seq vector target table must have two columns: {path}")
        matched = mapping[mapping.iloc[:, 0].astype(str).isin(observed_ids[sample])]
        missing_ids = observed_ids[sample].difference(set(mapping.iloc[:, 0].astype(str)))
        if missing_ids:
            raise SchemaError(f"{len(missing_ids)} observed TAP-seq perturbations are unmapped")
        targets[sample] = set(matched.iloc[:, 1].astype(str))
    return targets, len(files)


def prepare_tapseq_external(
    extracted_supplement_path: str | Path,
    chr8_target_gtf_path: str | Path,
    chr11_target_gtf_path: str | Path,
    nasser_k562_path: str | Path,
    *,
    gencode_gtf_path: str | Path,
    hgnc_path: str | Path,
    chain_path: str | Path,
    perturbation_status_root: str | Path,
    chr8_vector_targets_path: str | Path,
    chr11_vector_targets_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Reconstruct the assayed TAP-seq enhancer-gene universe.

    Table S2 defines all perturbed enhancers. The two published screen GTFs define
    the 147 assayed genes on chromosomes 8 and 11. Table S3 defines the positive
    pairs. Every remaining cross-product pair on the same chromosome is an assayed
    non-hit; no unassayed candidate is assigned a negative label.
    """

    supplement_path = Path(extracted_supplement_path)
    payload = json.loads(supplement_path.read_text(encoding="utf-8"))
    enhancers = pd.concat(
        [
            _library_frame(payload, "chr8_library", "8"),
            _library_frame(payload, "chr11_library", "11"),
        ],
        ignore_index=True,
    )
    significant = _significant_pairs(payload)
    observed_targets, status_file_count = _observed_screen_targets(
        perturbation_status_root,
        chr8_vector_targets_path,
        chr11_vector_targets_path,
    )
    observed_candidate_targets = observed_targets["chr8"].union(observed_targets["chr11"])
    missing_assay_coverage = set(enhancers["Element name"]).difference(
        observed_candidate_targets
    )
    if missing_assay_coverage:
        raise SchemaError(
            f"{len(missing_assay_coverage)} TAP-seq candidate enhancers lack observed cells"
        )
    target_genes = pd.concat(
        [
            _read_target_genes(chr8_target_gtf_path, "8"),
            _read_target_genes(chr11_target_gtf_path, "11"),
        ],
        ignore_index=True,
    )

    universe = enhancers.merge(target_genes, on="chr", how="inner", validate="many_to_many")
    all_positive_keys = set(
        zip(significant["Element name"], significant.gene_symbol, strict=True)
    )
    universe_elements = set(universe["Element name"])
    significant_screen = significant[
        significant["Element name"].isin(universe_elements)
    ].copy()
    positive_keys = set(
        zip(significant_screen["Element name"], significant_screen.gene_symbol, strict=True)
    )
    universe["label"] = [
        int(key in positive_keys)
        for key in zip(universe["Element name"], universe.gene_symbol, strict=True)
    ]
    observed_positive_keys = set(
        zip(
            universe.loc[universe.label.eq(1), "Element name"],
            universe.loc[universe.label.eq(1), "gene_symbol"],
            strict=True,
        )
    )
    missing_labels = positive_keys.difference(observed_positive_keys)
    if missing_labels:
        raise SchemaError(
            f"{len(missing_labels)} TAP-seq Table S3 labels are absent from the assayed universe"
        )
    excluded_positive_keys = all_positive_keys.difference(positive_keys)
    excluded_rows = significant[
        [
            (str(row["Element name"]), str(row.gene_symbol)) in excluded_positive_keys
            for _, row in significant.iterrows()
        ]
    ]
    if not excluded_rows.note.str.contains("control enhancer", case=False).all():
        raise SchemaError("non-control TAP-seq positive labels were excluded from the screen universe")

    symbol_map, symbol_conflicts = gencode_gene_map(gencode_gtf_path)
    valid_gene_ids = set(symbol_map.values()).union(
        gene_id for gene_ids in symbol_conflicts.values() for gene_id in gene_ids
    )
    alias_map, _ = hgnc_previous_symbol_map(hgnc_path, valid_gene_ids=valid_gene_ids)
    nasser = pd.read_csv(nasser_k562_path, sep="\t", low_memory=False)
    nasser = _map_nasser_genes(nasser, symbol_map, alias_map)
    projection, projection_counts = _project_elements_to_nasser(universe, nasser)
    values = universe.merge(
        projection,
        on=["chr", "start", "end", "Element name"],
        how="left",
        validate="many_to_one",
    )

    evidence = nasser.loc[
        nasser.gene_id.notna(),
        [
            "name",
            "gene_id",
            "hic_contact",
            "ABC.Score",
            "distance",
            "TargetGenePromoterActivityQuantile",
        ],
    ].copy()
    for column in (
        "hic_contact",
        "ABC.Score",
        "distance",
        "TargetGenePromoterActivityQuantile",
    ):
        evidence[column] = pd.to_numeric(evidence[column], errors="coerce")
    evidence = evidence.groupby(["name", "gene_id"], as_index=False).agg(
        nasser_contact_raw=("hic_contact", lambda x: x.sum(min_count=1)),
        abc_score=("ABC.Score", lambda x: x.sum(min_count=1)),
        distance=("distance", lambda x: x.abs().min()),
        promoter_activity_quantile=("TargetGenePromoterActivityQuantile", "max"),
    ).rename(columns={"name": "nasser_element_id"})
    values = values.merge(
        evidence,
        on=["nasser_element_id", "gene_id"],
        how="left",
        validate="many_to_one",
    )
    contact = pd.to_numeric(values.nasser_contact_raw, errors="coerce")
    values["contact_coverage"] = contact.notna().astype(float)
    values["contact_log1p"] = np.log1p(contact.fillna(0.0).clip(lower=0.0))
    activity = pd.to_numeric(values.nasser_element_activity, errors="coerce")
    values["enhancer_activity_log1p"] = np.log1p(activity.clip(lower=0.0))
    values["distance_log1p"] = np.log1p(
        pd.to_numeric(values.distance, errors="coerce").abs()
    )
    values["abc_score"] = pd.to_numeric(values.abc_score, errors="coerce").fillna(0.0)
    values["regulatory_feature_match"] = values.nasser_projection_status.eq(
        "unique_best_overlap"
    )
    matrix = values.loc[:, list(NASSER_DOMAIN_FEATURES)].apply(pd.to_numeric, errors="coerce")
    values["feature_complete"] = np.isfinite(matrix.to_numpy(float)).all(axis=1)
    values["coverage"] = np.isfinite(matrix.to_numpy(float)).mean(axis=1)
    values["missingness"] = 1.0 - values.coverage
    values["assay_quality"] = 1.0
    values["assay_completeness"] = 1.0
    values["batch"] = "Schraivogel2020_TAPseq_screen"
    values["context_id"] = "K562"

    converter = _liftover_factory(chain_path)
    lifted = {
        (str(row.chr), int(row.start), int(row.end)): converter(
            str(row.chr), int(row.start), int(row.end)
        )
        for row in enhancers.itertuples(index=False)
    }
    mapped = [
        lifted[(str(chrom), int(start), int(end))]
        for chrom, start, end in values[["chr", "start", "end"]].itertuples(
            index=False, name=None
        )
    ]
    values["liftover_pass"] = [entry is not None for entry in mapped]
    values["query_id"] = [
        (
            f"{entry[0]}:{entry[1]}-{entry[2]}:{element}"
            if entry is not None
            else f"UNMAPPED:{element}"
        )
        for entry, element in zip(mapped, values["Element name"], strict=True)
    ]
    values["row_id"] = values.query_id + "|" + values.gene_id
    eligible = (
        values.regulatory_feature_match & values.feature_complete & values.liftover_pass
    )
    columns = [
        "row_id",
        "query_id",
        "gene_id",
        "label",
        "batch",
        "context_id",
        "assay_completeness",
        "coverage",
        "missingness",
        "assay_quality",
        "abc_score",
        *NASSER_DOMAIN_FEATURES,
    ]
    evaluation = values.loc[eligible, columns].sort_values(
        ["query_id", "gene_id"], kind="stable"
    ).reset_index(drop=True)
    diagnostics = {
        "schema_version": SCHEMA_VERSION,
        "source": "Schraivogel2020_TAPseq",
        "cell_type": "K562",
        "role": "confirmatory_independent_study_same_cell_type",
        "label_rule": "official Table S3 significant enhancer-gene pairs",
        "negative_rule": (
            "GEO-observed Table S2 candidate enhancer crossed with every same-chromosome gene in "
            "the published screen GTF, excluding Table S3 positives"
        ),
        "enhancer_count": int(len(enhancers)),
        "target_gene_count": int(len(target_genes)),
        "assayed_pair_count": int(len(values)),
        "table_s3_positive_pair_count": int(len(significant)),
        "excluded_control_positive_pair_count": int(len(excluded_rows)),
        "official_screen_positive_pair_count": int(values.label.sum()),
        "evaluation_pair_count": int(len(evaluation)),
        "evaluation_positive_pair_count": int(evaluation.label.sum()),
        "evaluation_query_count": int(evaluation.query_id.nunique()),
        "evaluation_coverage_fraction": float(len(evaluation) / len(values)),
        "positive_coverage_fraction": float(
            evaluation.label.sum() / max(1, values.label.sum())
        ),
        "nasser_projection_status_counts": projection_counts,
        "geo_perturbation_status_file_count": status_file_count,
        "all_candidate_enhancers_have_observed_cells": True,
        "main_features": list(NASSER_DOMAIN_FEATURES),
        "cross_cell_type_validation": False,
    }
    return values, evaluation, diagnostics


def write_tapseq_preparation(
    full_universe: pd.DataFrame,
    evaluation: pd.DataFrame,
    diagnostics: dict[str, object],
    output_dir: str | Path,
) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    full_universe.to_parquet(root / "tapseq_assayed_universe.parquet", index=False)
    evaluation.to_parquet(root / "tapseq_evaluation_pairs.parquet", index=False)
    (root / "preparation_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
