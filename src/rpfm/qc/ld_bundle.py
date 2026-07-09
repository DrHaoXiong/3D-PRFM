from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rpfm.contracts.schema import SCHEMA_VERSION

from .ld import align_alleles_to_ld, audit_ld_matrix


LD_VARIANT_SCHEMA = pa.schema(
    [
        pa.field("order", pa.int64(), nullable=False),
        pa.field("variant_id", pa.string(), nullable=False),
        pa.field("chrom", pa.string(), nullable=False),
        pa.field("pos", pa.int64(), nullable=False),
        pa.field("ref", pa.string(), nullable=False),
        pa.field("alt", pa.string(), nullable=False),
        pa.field("effect_allele", pa.string(), nullable=False),
        pa.field("other_allele", pa.string(), nullable=False),
        pa.field("z_alt", pa.float64(), nullable=False),
        pa.field("gwas_alt_frequency", pa.float64(), nullable=False),
        pa.field("ld_alt_frequency", pa.float64(), nullable=False),
        pa.field("allele_frequency_difference", pa.float64(), nullable=False),
        pa.field("palindromic", pa.bool_(), nullable=False),
        pa.field("alignment_status", pa.string(), nullable=False),
    ],
    metadata={
        b"rpfm_table": b"ordered_ld_variant_manifest",
        b"rpfm_schema_version": SCHEMA_VERSION.encode("utf-8"),
        b"genome_build": b"GRCh38",
    },
)


def _load_matrix(path: Path) -> np.ndarray:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        matrix = np.loadtxt(handle, dtype=float)
    return np.atleast_2d(matrix)


def _read_afreq(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=r"\s+", dtype={"ID": "string", "REF": "string", "ALT": "string"})
    required = {"ID", "REF", "ALT", "ALT_FREQS"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"PLINK frequency file missing columns: {', '.join(sorted(missing))}")
    frame["ALT_FREQS"] = pd.to_numeric(frame["ALT_FREQS"], errors="coerce")
    if frame["ID"].duplicated().any():
        raise ValueError("PLINK frequency file contains duplicate variant IDs")
    return frame.set_index("ID", drop=False)


def audit_plink_ld_bundle(
    *,
    gwas_path: str | Path,
    matrix_path: str | Path,
    variants_path: str | Path,
    afreq_path: str | Path,
    output_prefix: str | Path,
    chrom: str,
    start: int,
    end: int,
    min_variant_overlap: float = 0.95,
    max_allele_frequency_difference: float = 0.10,
    palindromic_resolution_margin: float = 0.10,
) -> dict[str, object]:
    gwas_source = Path(gwas_path)
    matrix_source = Path(matrix_path)
    variants_source = Path(variants_path)
    afreq_source = Path(afreq_path)
    prefix = Path(output_prefix)
    for path in (gwas_source, matrix_source, variants_source, afreq_source):
        if not path.is_file():
            raise FileNotFoundError(path)
    outputs = {
        "matrix": Path(f"{prefix}.matrix.npy"),
        "variants": Path(f"{prefix}.variants.parquet"),
        "alignments": Path(f"{prefix}.alignments.parquet"),
        "report": Path(f"{prefix}.report.json"),
    }
    if any(path.exists() for path in outputs.values()):
        raise FileExistsError("refusing to overwrite LD bundle QC outputs")
    if start <= 0 or end < start:
        raise ValueError("invalid locus interval")

    matrix = _load_matrix(matrix_source)
    variant_ids = [line.strip() for line in variants_source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if matrix.shape != (len(variant_ids), len(variant_ids)):
        raise ValueError(
            f"LD matrix shape {matrix.shape} does not match {len(variant_ids)} variant IDs"
        )
    if len(set(variant_ids)) != len(variant_ids):
        raise ValueError("LD matrix variant manifest contains duplicate IDs")
    frequencies = _read_afreq(afreq_source)

    table = pq.read_table(
        gwas_source,
        columns=[
            "normalized_variant_id",
            "grch38_chrom",
            "grch38_pos",
            "grch38_ref",
            "grch38_alt",
            "effect_allele_grch38",
            "other_allele_grch38",
            "effect_allele_frequency",
            "z",
            "is_palindromic",
            "harmonization_pass",
        ],
        filters=[
            ("grch38_chrom", "=", str(chrom)),
            ("grch38_pos", ">=", int(start)),
            ("grch38_pos", "<=", int(end)),
        ],
    )
    gwas = table.to_pandas()
    gwas = gwas[gwas["harmonization_pass"]].copy()
    if gwas["normalized_variant_id"].duplicated().any():
        raise ValueError("harmonized GWAS locus contains duplicate normalized variant IDs")
    gwas = gwas.set_index("normalized_variant_id", drop=False)

    raw_report = audit_ld_matrix(matrix)
    alignment_rows: list[dict[str, object]] = []
    kept_indices: list[int] = []
    kept_rows: list[dict[str, object]] = []
    status_counts: Counter[str] = Counter()
    for order, variant_id in enumerate(variant_ids):
        if variant_id not in gwas.index:
            status_counts["missing_from_gwas"] += 1
            alignment_rows.append(
                {"order": order, "variant_id": variant_id, "status": "missing_from_gwas"}
            )
            continue
        if variant_id not in frequencies.index:
            status_counts["missing_ld_frequency"] += 1
            alignment_rows.append(
                {"order": order, "variant_id": variant_id, "status": "missing_ld_frequency"}
            )
            continue
        row = gwas.loc[variant_id]
        freq = frequencies.loc[variant_id]
        alignment = align_alleles_to_ld(
            str(row["effect_allele_grch38"]),
            str(row["other_allele_grch38"]),
            float(row["effect_allele_frequency"]),
            str(freq["REF"]),
            str(freq["ALT"]),
            float(freq["ALT_FREQS"]),
            max_allele_frequency_difference=max_allele_frequency_difference,
            palindromic_resolution_margin=palindromic_resolution_margin,
        )
        status_counts[alignment.status] += 1
        alignment_rows.append(
            {
                "order": order,
                "variant_id": variant_id,
                "status": alignment.status,
                "passed": alignment.passed,
                "effect_is_alt": alignment.effect_is_alt,
                "strand_flip": alignment.strand_flip,
                "allele_frequency_difference": alignment.allele_frequency_difference,
            }
        )
        if not alignment.passed:
            continue
        effect_is_alt = bool(alignment.effect_is_alt)
        gwas_alt_frequency = (
            float(row["effect_allele_frequency"])
            if effect_is_alt
            else 1.0 - float(row["effect_allele_frequency"])
        )
        z_alt = float(row["z"]) if effect_is_alt else -float(row["z"])
        kept_indices.append(order)
        kept_rows.append(
            {
                "order": len(kept_rows),
                "variant_id": variant_id,
                "chrom": str(row["grch38_chrom"]),
                "pos": int(row["grch38_pos"]),
                "ref": str(freq["REF"]),
                "alt": str(freq["ALT"]),
                "effect_allele": str(row["effect_allele_grch38"]),
                "other_allele": str(row["other_allele_grch38"]),
                "z_alt": z_alt,
                "gwas_alt_frequency": gwas_alt_frequency,
                "ld_alt_frequency": float(freq["ALT_FREQS"]),
                "allele_frequency_difference": float(alignment.allele_frequency_difference),
                "palindromic": bool(row["is_palindromic"]),
                "alignment_status": alignment.status,
            }
        )

    if not kept_indices:
        raise ValueError("no LD variants passed allele and frequency alignment")
    filtered = matrix[np.ix_(kept_indices, kept_indices)]
    kept = pd.DataFrame(kept_rows)
    filtered_report = audit_ld_matrix(
        filtered,
        gwas_variant_count=len(gwas),
        matched_variant_count=len(kept),
        gwas_allele_frequencies=kept["gwas_alt_frequency"].to_numpy(),
        ld_allele_frequencies=kept["ld_alt_frequency"].to_numpy(),
        z_scores=kept["z_alt"].to_numpy(),
        min_variant_overlap=min_variant_overlap,
        max_allele_frequency_difference=max_allele_frequency_difference,
    )

    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    np.save(outputs["matrix"], filtered, allow_pickle=False)
    pq.write_table(
        pa.Table.from_pandas(kept, schema=LD_VARIANT_SCHEMA, preserve_index=False),
        outputs["variants"],
        compression="zstd",
    )
    alignment_frame = pd.DataFrame(alignment_rows)
    pq.write_table(
        pa.Table.from_pandas(alignment_frame, preserve_index=False),
        outputs["alignments"],
        compression="zstd",
    )
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "locus": {"chrom": str(chrom), "start": start, "end": end},
        "inputs": {
            "gwas": str(gwas_source.resolve()),
            "matrix": str(matrix_source.resolve()),
            "variants": str(variants_source.resolve()),
            "afreq": str(afreq_source.resolve()),
        },
        "outputs": {key: str(path.resolve()) for key, path in outputs.items()},
        "gwas_variant_count": len(gwas),
        "raw_ld_variant_count": len(variant_ids),
        "retained_variant_count": len(kept),
        "alignment_status_counts": dict(status_counts),
        "raw_ld_qc": raw_report.to_dict(),
        "filtered_ld_qc": filtered_report.to_dict(),
        "passed": raw_report.passed and filtered_report.passed,
        "notes": [
            "palindromic variants require frequency-separated orientation",
            "z scores are reoriented to LD ALT dosage before Z-LD diagnostics",
            "pseudoinverse is used only for diagnostics, never to repair fine-mapping LD",
        ],
    }
    outputs["report"].write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload

