from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from rpfm.contracts.schema import SCHEMA_VERSION
from rpfm.ld import load_packed_upper, validate_ordered_manifest

from .ld import audit_ld_matrix


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    temporary = Path(f"{path}.partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def audit_panukbb_bundle(
    *,
    request_path: str | Path,
    packed_path: str | Path,
    manifest_path: str | Path,
    output_report: str | Path,
    minimum_coverage: float = 0.95,
    max_allele_frequency_difference: float = 0.10,
) -> dict[str, object]:
    """Audit one packed Pan-UKBB locus without repairing the LD matrix."""

    request_source = Path(request_path)
    packed_source = Path(packed_path)
    manifest_source = Path(manifest_path)
    report_path = Path(output_report)
    for path in (request_source, packed_source, manifest_source):
        if not path.is_file():
            raise FileNotFoundError(path)
    if report_path.exists():
        raise FileExistsError(f"refusing to overwrite Pan-UKBB QC report: {report_path}")
    if not 0 < minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be in (0, 1]")

    request = pd.read_csv(request_source, sep="\t", compression="infer")
    manifest = pq.read_table(manifest_source).to_pandas()
    validate_ordered_manifest(manifest)
    matrix = load_packed_upper(packed_source, len(manifest))
    if request["normalized_variant_id"].duplicated().any():
        raise ValueError("request contains duplicate normalized variant IDs")
    request = request.set_index("normalized_variant_id", drop=False)
    if not set(manifest["normalized_variant_id"]).issubset(request.index):
        raise ValueError("ordered manifest contains variants absent from the frozen request")

    coordinate_errors = 0
    allele_errors = 0
    for row in manifest.itertuples(index=False):
        source = request.loc[str(row.normalized_variant_id)]
        expected_id = (
            f"{row.grch38_chrom}:{int(row.grch38_pos)}:{row.grch38_ref}:{row.grch38_alt}"
        )
        coordinate_errors += str(row.normalized_variant_id) != expected_id
        coordinate_errors += str(source["grch38_chrom"]) != str(row.grch38_chrom)
        coordinate_errors += int(source["grch38_pos"]) != int(row.grch38_pos)
        allele_errors += str(source["grch38_ref"]) != str(row.grch38_ref)
        allele_errors += str(source["grch38_alt"]) != str(row.grch38_alt)
        allele_errors += str(source["grch37_ref"]) != str(row.grch37_ref)
        allele_errors += str(source["grch37_alt"]) != str(row.grch37_alt)

    coverage = len(manifest) / len(request)
    report = audit_ld_matrix(
        matrix,
        gwas_variant_count=len(request),
        matched_variant_count=len(manifest),
        gwas_allele_frequencies=manifest["gwas_alt_frequency"].to_numpy(dtype=float),
        ld_allele_frequencies=manifest["panukbb_alt_frequency"].to_numpy(dtype=float),
        z_scores=manifest["z_alt"].to_numpy(dtype=float),
        min_variant_overlap=minimum_coverage,
        max_allele_frequency_difference=max_allele_frequency_difference,
    )
    failures = list(report.failures)
    if coordinate_errors:
        failures.append("grch38_coordinate_or_variant_id_mismatch")
    if allele_errors:
        failures.append("grch37_or_grch38_allele_mismatch")
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "request": {
            "path": str(request_source.resolve()),
            "sha256": _sha256(request_source),
            "variant_count": len(request),
        },
        "packed_ld": {
            "path": str(packed_source.resolve()),
            "sha256": _sha256(packed_source),
            "dtype": "float64",
            "format": "numpy.triu_indices row-major upper triangle",
        },
        "manifest": {
            "path": str(manifest_source.resolve()),
            "sha256": _sha256(manifest_source),
            "variant_count": len(manifest),
            "strict_order_pass": True,
        },
        "coverage": coverage,
        "grch38_coordinate_error_count": int(coordinate_errors),
        "allele_error_count": int(allele_errors),
        "ld_qc": report.to_dict(),
        "failures": failures,
        "passed": not failures,
        "notes": [
            "The packed matrix is reconstructed without PSD repair.",
            "The matrix allele is normalized GRCh38 ALT dosage.",
            "Z scores are reoriented to GRCh38 ALT before Z-LD diagnostics.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(report_path, payload)
    return payload
