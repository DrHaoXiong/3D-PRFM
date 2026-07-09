#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rpfm.contracts.schema import SCHEMA_VERSION
from rpfm.loci import (
    assign_ldetect_blocks,
    build_signal_block_candidates,
    read_ldetect_blocks,
    select_representative_loci,
)
from rpfm.loci.pilot import GWAS_REQUEST_COLUMNS


ACCESSIONS = ("GCST90002316", "GCST90002357", "GCST90002388", "GCST90002402")
QUOTAS = {
    "GCST90002316": 7,
    "GCST90002357": 7,
    "GCST90002388": 8,
    "GCST90002402": 8,
}
ANCHOR_COLUMNS = (
    "chrom",
    "pos",
    "p_value",
    "primary_analysis_pass",
    "harmonization_pass",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    temporary = Path(f"{path}.partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def anchor_blocks(path: Path, blocks: pd.DataFrame, genome_wide_p: float) -> set[str]:
    table = pq.read_table(
        path,
        columns=list(ANCHOR_COLUMNS),
        filters=[
            ("primary_analysis_pass", "=", True),
            ("harmonization_pass", "=", True),
            ("p_value", "<=", genome_wide_p),
        ],
    )
    anchors = table.to_pandas()
    anchors["chrom"] = anchors["chrom"].astype("string")
    assigned = assign_ldetect_blocks(anchors, blocks)
    return set(assigned.dropna().astype(str))


def load_anchor_block_variants(
    path: Path,
    blocks: pd.DataFrame,
    identifiers: set[str],
) -> pd.DataFrame:
    parquet = pq.ParquetFile(path)
    frames: list[pd.DataFrame] = []
    for batch in parquet.iter_batches(batch_size=250_000, columns=list(GWAS_REQUEST_COLUMNS)):
        frame = batch.to_pandas()
        frame = frame[
            frame["primary_analysis_pass"].astype(bool)
            & frame["harmonization_pass"].astype(bool)
        ].copy()
        if frame.empty:
            continue
        frame["chrom"] = frame["chrom"].astype("string")
        assigned = assign_ldetect_blocks(frame, blocks)
        keep = assigned.astype("string").isin(identifiers)
        if keep.any():
            frames.append(frame.loc[keep].copy())
    if not frames:
        raise ValueError(f"no primary variants found in signal blocks for {path}")
    return pd.concat(frames, ignore_index=True)


def safe_name(order: int, split_locus_id: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", split_locus_id)
    return f"pilot_{order:03d}.{normalized}"


def write_parquet(frame: pd.DataFrame, path: Path, table_name: str) -> None:
    metadata = {
        b"rpfm_table": table_name.encode("utf-8"),
        b"rpfm_schema_version": SCHEMA_VERSION.encode("utf-8"),
    }
    table = pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata(metadata)
    pq.write_table(table, path, compression="zstd")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-root", required=True, type=Path)
    parser.add_argument("--ldetect-blocks", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-variants", type=int, default=5_000)
    parser.add_argument("--genome-wide-p", type=float, default=5e-8)
    args = parser.parse_args()

    storage = args.storage_root.resolve(strict=True)
    if storage != Path("/mnt/d/3D_RPFM/storage"):
        raise ValueError(f"refusing unexpected storage root: {storage}")
    ldetect = args.ldetect_blocks.resolve(strict=True)
    output = args.output_dir.resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite pilot directory: {output}")
    output.mkdir(parents=True)
    requests_dir = output / "cloud_requests"
    requests_dir.mkdir()

    blocks = read_ldetect_blocks(ldetect)
    all_candidates: list[pd.DataFrame] = []
    all_requests: list[pd.DataFrame] = []
    input_rows: list[dict[str, object]] = []
    for accession in ACCESSIONS:
        source = storage / "interim" / "harmonized" / f"{accession}.grch38.parquet"
        identifiers = anchor_blocks(source, blocks, args.genome_wide_p)
        gwas = load_anchor_block_variants(source, blocks, identifiers)
        candidates, requests = build_signal_block_candidates(
            gwas,
            blocks,
            accession=accession,
            max_variants=args.max_variants,
            genome_wide_p=args.genome_wide_p,
        )
        all_candidates.append(candidates)
        all_requests.append(requests)
        input_rows.append(
            {
                "accession": accession,
                "path": str(source),
                "sha256": sha256(source),
                "signal_block_count": len(identifiers),
                "candidate_count": len(candidates),
                "eligible_count": int((candidates["status"] == "eligible").sum()),
            }
        )

    candidates = pd.concat(all_candidates, ignore_index=True)
    requests = pd.concat(all_requests, ignore_index=True)
    selected = select_representative_loci(candidates, quotas=QUOTAS)
    selected_lookup = selected.set_index("split_locus_id")["pilot_order"]
    pilot_requests = requests[requests["split_locus_id"].isin(selected_lookup.index)].copy()
    pilot_requests["pilot_order"] = (
        pilot_requests["split_locus_id"].map(selected_lookup).astype("int64")
    )
    pilot_requests = pilot_requests.sort_values(["pilot_order", "request_order"])

    request_files: list[dict[str, object]] = []
    cloud_names: dict[str, str] = {}
    for locus in selected.itertuples(index=False):
        name = safe_name(int(locus.pilot_order), str(locus.split_locus_id))
        cloud_names[str(locus.split_locus_id)] = name
        locus_request = pilot_requests[
            pilot_requests["split_locus_id"] == str(locus.split_locus_id)
        ].copy()
        request_path = requests_dir / f"{name}.tsv.gz"
        with gzip.open(request_path, "wt", encoding="utf-8", newline="") as handle:
            locus_request.to_csv(handle, sep="\t", index=False)
        request_files.append(
            {
                "pilot_order": int(locus.pilot_order),
                "split_locus_id": str(locus.split_locus_id),
                "path": str(request_path),
                "variant_count": len(locus_request),
                "sha256": sha256(request_path),
            }
        )
    selected["cloud_request_name"] = selected["split_locus_id"].map(cloud_names)

    outputs = {
        "candidates": output / "panukbb_pilot_candidates.parquet",
        "loci": output / "panukbb_pilot_loci.parquet",
        "requests": output / "panukbb_pilot_requests.parquet",
        "report": output / "panukbb_pilot_plan.json",
    }
    write_parquet(candidates, outputs["candidates"], "panukbb_pilot_candidates")
    write_parquet(selected, outputs["loci"], "panukbb_pilot_loci")
    write_parquet(pilot_requests, outputs["requests"], "panukbb_pilot_requests")
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "EUR LDetect GRCh37 blocks containing primary-QC genome-wide anchors",
        "max_variants": args.max_variants,
        "genome_wide_p": args.genome_wide_p,
        "selection": "balanced trait quotas and deterministic variant-count quantiles",
        "quotas": QUOTAS,
        "ldetect": {
            "path": str(ldetect),
            "sha256": sha256(ldetect),
            "coordinate_system": "GRCh37 BED converted to 1-based inclusive for joins",
        },
        "inputs": input_rows,
        "candidate_count": len(candidates),
        "eligible_count": int((candidates["status"] == "eligible").sum()),
        "excluded_dense_count": int(
            (candidates["status"] == "excluded_dense_limit").sum()
        ),
        "selected_count": len(selected),
        "selected_variant_count_min": int(selected["variant_count"].min()),
        "selected_variant_count_median": float(selected["variant_count"].median()),
        "selected_variant_count_max": int(selected["variant_count"].max()),
        "request_variant_rows": len(pilot_requests),
        "estimated_packed_float64_bytes": int(
            sum(
                int(value) * (int(value) + 1) // 2 * 8
                for value in selected["variant_count"]
            )
        ),
        "request_files": request_files,
        "outputs": {key: str(value) for key, value in outputs.items()},
        "notes": [
            "No variant is removed by association strength to satisfy the dense limit.",
            "Blocks over 5000 primary-QC variants are excluded rather than truncated.",
            "GRCh37 Pan-UKBB keys and normalized GRCh38 alleles are carried together.",
        ],
    }
    atomic_json(outputs["report"], payload)
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "candidate_count",
                    "eligible_count",
                    "excluded_dense_count",
                    "selected_count",
                    "selected_variant_count_min",
                    "selected_variant_count_median",
                    "selected_variant_count_max",
                    "request_variant_rows",
                    "estimated_packed_float64_bytes",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
