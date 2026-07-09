#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from rpfm.ld import save_packed_upper, shrinkage_interpretation
from rpfm.qc import audit_diagonal_shrinkage_grid


def allele_key(chrom: object, position: object, allele1: object, allele2: object) -> tuple[str, int, tuple[str, str]]:
    return (
        str(chrom),
        int(position),
        tuple(sorted((str(allele1).upper(), str(allele2).upper()))),
    )


def extract_one(
    request_path: Path,
    block_prefix: str,
    block_dir: Path,
    native_manifest_dir: Path,
    adapted_manifest_dir: Path,
    output_dir: Path,
    minimum_coverage: float,
) -> dict[str, object]:
    request = pd.read_csv(request_path, sep="\t")
    native = pd.read_csv(
        native_manifest_dir / f"{block_prefix}.gz",
        sep="\t",
        dtype={"chromosome": str, "position": int, "allele1": str, "allele2": str},
    )
    native.insert(0, "matrix_index", range(len(native)))
    adapted = pd.read_parquet(adapted_manifest_dir / f"{block_prefix}.grch38.parquet")
    adapted_by_index = adapted.set_index("matrix_index", drop=False)

    lookup: dict[tuple[str, int, tuple[str, str]], object] = {}
    duplicates: set[tuple[str, int, tuple[str, str]]] = set()
    for row in native.itertuples(index=False):
        key = allele_key(row.chromosome, row.position, row.allele1, row.allele2)
        if key in lookup:
            duplicates.add(key)
        else:
            lookup[key] = row

    records: list[dict[str, object]] = []
    exclusions: list[dict[str, object]] = []
    for row in request.itertuples(index=False):
        key = allele_key(row.chrom, row.pos, row.grch37_ref, row.grch37_alt)
        native_row = None if key in duplicates else lookup.get(key)
        if native_row is None:
            exclusions.append(
                {"request_order": int(row.request_order), "reason": "source_variant_missing_or_duplicate"}
            )
            continue
        adapted_row = adapted_by_index.loc[int(native_row.matrix_index)]
        if adapted_row["status"] != "passed":
            exclusions.append(
                {
                    "request_order": int(row.request_order),
                    "reason": str(adapted_row["status"]),
                }
            )
            continue
        records.append(
            {
                "request_order": int(row.request_order),
                "matrix_index": int(native_row.matrix_index),
                "source_variant_id": row.source_variant_id,
                "normalized_variant_id": row.normalized_variant_id,
                "chrom": int(row.grch38_chrom),
                "pos": int(row.grch38_pos),
                "ref": str(row.grch38_ref),
                "alt": str(row.grch38_alt),
                "matrix_a1_b37": str(native_row.allele1).upper(),
                "matrix_a2_b37": str(native_row.allele2).upper(),
                "a1_to_alt_sign": int(adapted_row["a1_to_alt_sign"]),
                "effect_is_alt": bool(row.effect_is_alt),
                "z": float(row.z),
                "p_value": float(row.p_value),
                "effect_allele_frequency": float(row.effect_allele_frequency),
                "liftover_status": str(adapted_row["status"]),
            }
        )
    manifest = pd.DataFrame(records).sort_values("request_order").reset_index(drop=True)
    coverage = len(manifest) / len(request)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(output_dir / "ld.variants.parquet", index=False)
    pd.DataFrame(exclusions).to_parquet(output_dir / "ld.exclusions.parquet", index=False)
    if manifest.empty:
        report = {
            "schema_version": "1.0.0",
            "block_prefix": block_prefix,
            "gwas_variant_count": len(request),
            "matched_variant_count": 0,
            "coverage": 0.0,
            "selected_lambda": None,
            "interpretation": "excluded_or_sensitivity_only",
            "failures": ["no_matched_variants"],
        }
        (output_dir / "ld.shrinkage_qc.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        return report

    source_matrix = sparse.load_npz(block_dir / f"{block_prefix}.npz").tocsr()
    indices = manifest.matrix_index.to_numpy(dtype=int)
    signs = manifest.a1_to_alt_sign.to_numpy(dtype=np.float64)
    triangular = source_matrix[indices][:, indices]
    matrix = (triangular + triangular.T).toarray().astype(np.float64, copy=False)
    matrix *= signs[:, None]
    matrix *= signs[None, :]
    packed_path = output_dir / "ld.packed_upper.float64.npy"
    if packed_path.exists():
        packed_path.unlink()
    save_packed_upper(packed_path, matrix)
    z_alt = manifest.z.to_numpy(dtype=np.float64) * np.where(
        manifest.effect_is_alt.to_numpy(dtype=bool), 1.0, -1.0
    )
    grid = audit_diagonal_shrinkage_grid(matrix, z_alt)
    selected = grid.selected_lambda if coverage >= minimum_coverage else None
    preliminary_pass = selected is not None
    report = {
        "schema_version": "1.0.0",
        "source": "Broad/PolyFun UKBB LD N=337K British ancestry",
        "source_build": "GRCh37/hg19",
        "canonical_build": "GRCh38",
        "block_prefix": block_prefix,
        "gwas_variant_count": len(request),
        "matched_variant_count": len(manifest),
        "coverage": coverage,
        "minimum_coverage": minimum_coverage,
        "selected_lambda": selected,
        "interpretation": shrinkage_interpretation(
            selected if selected is not None else 1.0, qc_pass=preliminary_pass
        ),
        "preliminary_qc_only": True,
        "required_downstream_gates": [
            "susie_convergence",
            "credible_set_purity",
            "retained_alpha_mass",
            "lambda_sensitivity",
        ],
        "frequency_qc": "not_evaluated_source_has_no_frequency_manifest",
        "grid_qc": grid.to_dict(),
        "failures": [] if preliminary_pass else ["insufficient_coverage_or_no_passing_lambda"],
    }
    (output_dir / "ld.shrinkage_qc.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    del source_matrix, triangular, matrix
    gc.collect()
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--request-dir", type=Path, required=True)
    parser.add_argument("--block-dir", type=Path, required=True)
    parser.add_argument("--native-manifest-dir", type=Path, required=True)
    parser.add_argument("--adapted-manifest-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--minimum-coverage", type=float, default=0.95)
    args = parser.parse_args()
    plan = pd.read_csv(args.plan, sep="\t").sort_values("pilot_order")
    reports: list[dict[str, object]] = []
    for row in plan.itertuples(index=False):
        request_path = args.request_dir / f"{row.cloud_request_name}.tsv.gz"
        output_dir = args.output_root / row.cloud_request_name
        report = extract_one(
            request_path,
            row.block_prefix,
            args.block_dir,
            args.native_manifest_dir,
            args.adapted_manifest_dir,
            output_dir,
            args.minimum_coverage,
        )
        report["pilot_order"] = int(row.pilot_order)
        report["accession"] = row.accession
        report["locus_id"] = row.split_locus_id
        reports.append(report)
        print(
            f"[{int(row.pilot_order) + 1:02d}/{len(plan)}] {row.block_prefix} "
            f"coverage={report['coverage']:.6f} lambda={report['selected_lambda']} "
            f"tier={report['interpretation']}",
            flush=True,
        )
    aggregate = {
        "schema_version": "1.0.0",
        "locus_count": len(reports),
        "preliminary_pass_count": sum(not report["failures"] for report in reports),
        "reports": reports,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "aggregate_shrinkage_qc.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
