from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rpfm.contracts.schema import SCHEMA_VERSION


LOCUS_SCHEMA = pa.schema(
    [
        pa.field("accession", pa.string(), nullable=False),
        pa.field("locus_id", pa.string(), nullable=False),
        pa.field("chrom", pa.string(), nullable=False),
        pa.field("start", pa.int64(), nullable=False),
        pa.field("end", pa.int64(), nullable=False),
        pa.field("lead_variant_id", pa.string(), nullable=False),
        pa.field("lead_p_value", pa.float64(), nullable=False),
        pa.field("n_significant_variants", pa.int64(), nullable=False),
        pa.field("definition", pa.string(), nullable=False),
    ],
    metadata={
        b"rpfm_table": b"distance_defined_loci",
        b"rpfm_schema_version": SCHEMA_VERSION.encode("utf-8"),
        b"genome_build": b"GRCh38",
    },
)


def discover_distance_loci(
    harmonized_path: str | Path,
    output_path: str | Path,
    report_path: str | Path,
    *,
    p_value_threshold: float = 5e-8,
    flank_bp: int = 1_500_000,
) -> dict[str, object]:
    source = Path(harmonized_path)
    output = Path(output_path)
    report = Path(report_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() or report.exists():
        raise FileExistsError("refusing to overwrite locus discovery outputs")
    if not 0.0 < p_value_threshold < 1.0:
        raise ValueError("p_value_threshold must be in (0, 1)")
    if flank_bp <= 0:
        raise ValueError("flank_bp must be positive")

    parquet = pq.ParquetFile(source)
    significant: list[pd.DataFrame] = []
    for row_group in range(parquet.num_row_groups):
        frame = parquet.read_row_group(
            row_group,
            columns=[
                "accession",
                "grch38_chrom",
                "grch38_pos",
                "p_value",
                "normalized_variant_id",
                "harmonization_pass",
            ],
        ).to_pandas()
        keep = frame["harmonization_pass"] & frame["p_value"].le(p_value_threshold)
        if keep.any():
            significant.append(frame.loc[keep].copy())
    if not significant:
        raise ValueError("no harmonization-passed genome-wide significant variants")
    hits = pd.concat(significant, ignore_index=True)
    accession_values = hits["accession"].dropna().unique()
    if len(accession_values) != 1:
        raise ValueError("harmonized input must contain exactly one accession")
    accession = str(accession_values[0])

    rows: list[dict[str, object]] = []
    for chrom, group in hits.groupby("grch38_chrom", sort=False):
        group = group.sort_values("grch38_pos").reset_index(drop=True)
        current: list[int] = []
        current_start = -1
        current_end = -1
        for index, position in enumerate(group["grch38_pos"].astype(int)):
            start = max(1, position - flank_bp)
            end = position + flank_bp
            if current and start > current_end:
                selected = group.iloc[current]
                lead = selected.loc[selected["p_value"].idxmin()]
                locus_id = f"{accession}:chr{chrom}:{current_start}-{current_end}"
                rows.append(
                    {
                        "accession": accession,
                        "locus_id": locus_id,
                        "chrom": str(chrom),
                        "start": current_start,
                        "end": current_end,
                        "lead_variant_id": str(lead["normalized_variant_id"]),
                        "lead_p_value": float(lead["p_value"]),
                        "n_significant_variants": len(current),
                        "definition": f"p<={p_value_threshold:g};+/-{flank_bp}bp;merge-overlap",
                    }
                )
                current = []
                current_start = -1
            current.append(index)
            current_start = start if current_start < 0 else min(current_start, start)
            current_end = max(current_end, end)
        if current:
            selected = group.iloc[current]
            lead = selected.loc[selected["p_value"].idxmin()]
            locus_id = f"{accession}:chr{chrom}:{current_start}-{current_end}"
            rows.append(
                {
                    "accession": accession,
                    "locus_id": locus_id,
                    "chrom": str(chrom),
                    "start": current_start,
                    "end": current_end,
                    "lead_variant_id": str(lead["normalized_variant_id"]),
                    "lead_p_value": float(lead["p_value"]),
                    "n_significant_variants": len(current),
                    "definition": f"p<={p_value_threshold:g};+/-{flank_bp}bp;merge-overlap",
                }
            )

    loci = pd.DataFrame(rows)
    loci["_chrom_order"] = loci["chrom"].astype(int)
    loci = loci.sort_values(["_chrom_order", "start"]).drop(columns="_chrom_order")
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(loci, schema=LOCUS_SCHEMA, preserve_index=False), output)
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "accession": accession,
        "input_path": str(source.resolve()),
        "output_path": str(output.resolve()),
        "p_value_threshold": p_value_threshold,
        "flank_bp": flank_bp,
        "significant_variant_count": len(hits),
        "locus_count": len(loci),
        "note": "distance-defined extraction loci are refined with EUR LD before fine-mapping",
    }
    report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def export_locus_variant_ids(
    harmonized_path: str | Path,
    output_path: str | Path,
    *,
    chrom: str,
    start: int,
    end: int,
) -> int:
    source = Path(harmonized_path)
    output = Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite locus variant list: {output}")
    if start <= 0 or end < start:
        raise ValueError("invalid locus interval")
    table = pq.read_table(
        source,
        columns=[
            "normalized_variant_id",
            "grch38_chrom",
            "grch38_pos",
            "harmonization_pass",
        ],
        filters=[
            ("grch38_chrom", "=", str(chrom)),
            ("grch38_pos", ">=", int(start)),
            ("grch38_pos", "<=", int(end)),
        ],
    )
    frame = table.to_pandas()
    frame = frame[frame["harmonization_pass"]].sort_values("grch38_pos")
    ids = frame["normalized_variant_id"].dropna().astype(str)
    if ids.duplicated().any():
        raise ValueError("duplicate normalized variant IDs in locus export")
    if ids.empty:
        raise ValueError("no harmonization-passed variants in locus")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(ids) + "\n", encoding="utf-8")
    return len(ids)
