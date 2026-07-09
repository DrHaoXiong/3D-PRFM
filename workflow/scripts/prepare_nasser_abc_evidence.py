#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from rpfm.paths import (
    NASSER_COLUMNS,
    canonical_symbol_map,
    expand_variant_overlaps,
    liftover_intervals,
    to_path_evidence,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def select_pass_variants(
    signal_alpha_path: Path,
    signal_qc_path: Path,
    locus_limit: int | None,
    pass_signals_only: bool,
) -> tuple[pd.DataFrame, list[str]]:
    alpha = pd.read_parquet(
        signal_alpha_path,
        columns=["locus_id", "signal_id", "variant_id_grch38"],
    )
    if pass_signals_only:
        qc = pd.read_parquet(signal_qc_path, columns=["signal_id", "signal_qc_status"])
        passed = set(qc.loc[qc.signal_qc_status == "PASS", "signal_id"].astype(str))
        alpha = alpha.loc[alpha.signal_id.astype(str).isin(passed)].copy()
    loci = sorted(alpha.locus_id.astype(str).unique())
    if locus_limit is not None:
        loci = loci[:locus_limit]
        alpha = alpha.loc[alpha.locus_id.astype(str).isin(loci)]
    variants = alpha[["locus_id", "variant_id_grch38"]].drop_duplicates()
    variants["accession"] = variants.locus_id.astype(str).str.split(":").str[0]
    return variants, loci


def attach_grch37_coordinates(
    selected: pd.DataFrame,
    harmonized_dir: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    rows: list[pd.DataFrame] = []
    by_accession: dict[str, object] = {}
    for accession, group in selected.groupby("accession", sort=True):
        targets = set(group.variant_id_grch38.astype(str))
        path = harmonized_dir / f"{accession}.grch38.parquet"
        found: list[pd.DataFrame] = []
        parquet = pq.ParquetFile(path)
        columns = ["normalized_variant_id", "chrom", "pos", "harmonization_pass"]
        for batch in parquet.iter_batches(columns=columns, batch_size=500_000):
            frame = batch.to_pandas()
            mask = frame.normalized_variant_id.astype(str).isin(targets) & frame.harmonization_pass
            if mask.any():
                found.append(frame.loc[mask, columns[:-1]])
        values = pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=columns[:-1])
        values = values.drop_duplicates()
        conflicts = values.groupby("normalized_variant_id").agg({"chrom": "nunique", "pos": "nunique"})
        if ((conflicts.chrom > 1) | (conflicts.pos > 1)).any():
            raise RuntimeError(f"conflicting GRCh37 coordinates for {accession}")
        values = values.rename(
            columns={
                "normalized_variant_id": "variant_id_grch38",
                "chrom": "b37_chrom",
                "pos": "b37_pos",
            }
        ).drop_duplicates("variant_id_grch38")
        rows.append(values)
        by_accession[str(accession)] = {
            "requested": len(targets),
            "mapped": len(values),
            "missing": len(targets - set(values.variant_id_grch38.astype(str))),
            "source": str(path),
            "source_sha256": sha256(path),
        }
    combined = pd.concat(rows, ignore_index=True).drop_duplicates()
    conflicts = combined.groupby("variant_id_grch38").agg(
        {"b37_chrom": "nunique", "b37_pos": "nunique"}
    )
    if ((conflicts.b37_chrom > 1) | (conflicts.b37_pos > 1)).any():
        raise RuntimeError("a GRCh38 variant maps to conflicting GRCh37 coordinates")
    return combined.drop_duplicates("variant_id_grch38"), by_accession


def prepare_biosample(
    record: dict[str, object],
    variants: pd.DataFrame,
    gene_map: pd.DataFrame,
    chain_path: Path,
    liftover_binary: str,
    abc_threshold: float,
) -> tuple[pd.DataFrame, dict[str, object]]:
    source = Path(str(record["path"]))
    degrees: Counter[str] = Counter()
    matched: list[pd.DataFrame] = []
    source_rows = 0
    for chunk in pd.read_csv(
        source,
        sep="\t",
        usecols=list(NASSER_COLUMNS),
        chunksize=100_000,
        low_memory=False,
    ):
        source_rows += len(chunk)
        degrees.update(chunk.TargetGene.dropna().astype(str))
        overlaps = expand_variant_overlaps(chunk, variants)
        if not overlaps.empty:
            matched.append(overlaps)
    if not matched:
        return pd.DataFrame(), {
            "biosample": record["biosample"],
            "source_rows": source_rows,
            "variant_element_gene_matches": 0,
            "evidence_rows": 0,
            "liftover": {"attempted": 0, "mapped_unique": 0},
        }
    matches = pd.concat(matched, ignore_index=True)
    matches["source_element_key"] = (
        matches["chr"].astype(str).str.removeprefix("chr")
        + ":"
        + matches.start.astype(int).astype(str)
        + "-"
        + matches.end.astype(int).astype(str)
    )
    matches["promoter_degree_raw"] = matches.TargetGene.astype(str).map(degrees).astype(float)
    lifted, liftover_qc = liftover_intervals(
        matches[["source_element_key", "chr", "start", "end"]],
        chain_path=chain_path,
        liftover_binary=liftover_binary,
    )
    contact_evidence = to_path_evidence(
        matches,
        lifted,
        gene_map,
        source_checksum=str(record["sha256"]),
        evidence_source="contact",
    )
    abc_evidence = contact_evidence.loc[
        contact_evidence.abc_score_baseline >= abc_threshold
    ].copy()
    abc_evidence["evidence_source"] = "abc"
    evidence = pd.concat([contact_evidence, abc_evidence], ignore_index=True)
    return evidence, {
        "biosample": record["biosample"],
        "source_rows": source_rows,
        "variant_element_gene_matches": len(matches),
        "unique_source_elements": matches.source_element_key.nunique(),
        "gene_mapped_matches": int(matches.TargetGene.astype(str).isin(gene_map.hgnc_symbol).sum()),
        "contact_evidence_rows": len(contact_evidence),
        "abc_threshold_evidence_rows": len(abc_evidence),
        "evidence_rows": len(evidence),
        "liftover": liftover_qc,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--signal-alpha", type=Path, required=True)
    parser.add_argument("--signal-qc", type=Path, required=True)
    parser.add_argument("--harmonized-dir", type=Path, required=True)
    parser.add_argument("--abc-manifest", type=Path, required=True)
    parser.add_argument("--promoters", type=Path, required=True)
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--liftover-binary", default="liftOver")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--locus-limit", type=int)
    parser.add_argument("--biosample-limit", type=int)
    parser.add_argument("--biosample", action="append", default=[])
    parser.add_argument("--abc-threshold", type=float, default=0.015)
    parser.add_argument(
        "--pass-signals-only",
        action="store_true",
        help="Restrict variants to signals that passed infer eligibility QC.",
    )
    args = parser.parse_args()

    selected, loci = select_pass_variants(
        args.signal_alpha,
        args.signal_qc,
        args.locus_limit,
        args.pass_signals_only,
    )
    b37, accession_audit = attach_grch37_coordinates(selected, args.harmonized_dir)
    variant_manifest = selected[["locus_id", "variant_id_grch38"]].drop_duplicates().merge(
        b37, on="variant_id_grch38", how="left", validate="many_to_one"
    )
    mapped_variants = variant_manifest.dropna(
        subset=["b37_chrom", "b37_pos"]
    ).drop_duplicates(["variant_id_grch38", "b37_chrom", "b37_pos"])
    mapped_variants["b37_chrom"] = mapped_variants.b37_chrom.astype(str)
    mapped_variants["b37_pos"] = mapped_variants.b37_pos.astype(int)

    promoters = pd.read_parquet(args.promoters)
    gene_map, ambiguous_symbols = canonical_symbol_map(promoters)
    manifest = json.loads(args.abc_manifest.read_text(encoding="utf-8"))
    records = list(manifest["records"])
    if args.biosample:
        requested = set(args.biosample)
        records = [record for record in records if record["biosample"] in requested]
        missing = requested - {str(record["biosample"]) for record in records}
        if missing:
            raise RuntimeError(f"unknown biosamples: {sorted(missing)}")
    if args.biosample_limit is not None:
        records = records[: args.biosample_limit]

    evidence_dir = args.output_dir / "evidence"
    audit_dir = args.output_dir / "audits"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    audits: list[dict[str, object]] = []
    for index, record in enumerate(records, start=1):
        evidence, audit = prepare_biosample(
            record,
            mapped_variants,
            gene_map,
            args.chain,
            args.liftover_binary,
            args.abc_threshold,
        )
        biosample = str(record["biosample"])
        evidence.to_parquet(evidence_dir / f"{biosample}.parquet", index=False)
        (audit_dir / f"{biosample}.json").write_text(
            json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        audits.append(audit)
        print(f"[{index:03d}/{len(records)}] {biosample}: {len(evidence)} evidence rows", flush=True)

    variant_manifest.to_parquet(args.output_dir / "variant_manifest.parquet", index=False)
    provenance = {
        "schema_version": "2.0.0",
        "resource": "Nasser2021 Full ABC Output Predictions_AvgHiC",
        "abc_call_threshold": args.abc_threshold,
        "source_build": "GRCh37/hg19",
        "target_build": "GRCh38",
        "source_coordinate_convention": "0-based half-open enhancer intervals",
        "variant_coordinate_convention": "1-based GRCh37 positions",
        "signal_contract_sha256": sha256(args.signal_alpha),
        "signal_qc_sha256": sha256(args.signal_qc),
        "abc_manifest_sha256": sha256(args.abc_manifest),
        "promoters_sha256": sha256(args.promoters),
        "chain_sha256": sha256(args.chain),
        "loci": loci,
        "selected_variant_count": variant_manifest.variant_id_grch38.nunique(),
        "variant_locus_row_count": len(variant_manifest),
        "signal_selection": "pass_signals_only" if args.pass_signals_only else "all_signals",
        "mapped_to_grch37_count": len(mapped_variants),
        "ambiguous_gencode_symbols": len(ambiguous_symbols),
        "assay_quality_semantics": "neutral 1.0; no comparable per-row quality released",
        "accession_mapping": accession_audit,
        "biosample_audits": audits,
    }
    (args.output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
