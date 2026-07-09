#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from rpfm.loci import discover_distance_loci, export_locus_variant_ids
from rpfm.qc import audit_plink_ld_bundle


ACCESSIONS = ("GCST90002316", "GCST90002357", "GCST90002388", "GCST90002402")


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-root", required=True, type=Path)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--max-dense-ld-variants", type=int, default=5000)
    parser.add_argument("--parallel-threads", type=int, default=4)
    parser.add_argument("--p-value-threshold", type=float, default=5e-8)
    parser.add_argument("--flank-bp", type=int, default=1_500_000)
    parser.add_argument("--min-variant-overlap", type=float, default=0.95)
    args = parser.parse_args()
    if args.max_dense_ld_variants <= 0:
        raise ValueError("max-dense-ld-variants must be positive")

    storage = args.storage_root
    plan_path = args.plan or storage / "interim" / "loci" / "locus_ld_plan.parquet"
    plan = pq.read_table(plan_path).to_pandas().set_index(["accession", "locus_id"])
    loci_root = storage / "interim" / "loci"
    bundle_root = storage / "processed" / "ld" / "loci"
    report_path = storage / "interim" / "qc_reports" / "all_locus_ld_qc.json"
    run_script = args.project_root / "workflow" / "scripts" / "run_locus_ld.sh"
    payload: dict[str, object] = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "p_value_threshold": args.p_value_threshold,
            "flank_bp": args.flank_bp,
            "min_variant_overlap": args.min_variant_overlap,
            "max_dense_ld_variants": args.max_dense_ld_variants,
            "eur_maf_threshold": 0.01,
        },
        "traits": [],
    }

    for accession in ACCESSIONS:
        harmonized = storage / "interim" / "harmonized" / f"{accession}.grch38.parquet"
        loci_path = loci_root / f"{accession}.loci.parquet"
        loci_report = loci_root / f"{accession}.loci.json"
        trait: dict[str, object] = {"accession": accession, "loci": []}
        payload["traits"].append(trait)  # type: ignore[union-attr]
        try:
            if not loci_path.exists() and not loci_report.exists():
                discover_distance_loci(
                    harmonized,
                    loci_path,
                    loci_report,
                    p_value_threshold=args.p_value_threshold,
                    flank_bp=args.flank_bp,
                )
            loci = pq.read_table(loci_path).to_pandas()
            trait["locus_count"] = len(loci)
        except Exception as error:  # each trait remains auditable when another fails
            trait["status"] = "failed_locus_discovery"
            trait["error"] = str(error)
            write_json(report_path, payload)
            continue

        for ordinal, row in enumerate(loci.itertuples(index=False), start=1):
            chrom = str(row.chrom)
            start = int(row.start)
            end = int(row.end)
            locus_name = f"locus_{ordinal:04d}.chr{chrom}.{start}-{end}"
            locus_dir = bundle_root / accession / locus_name
            ids_path = locus_dir / "gwas.ids"
            plink_prefix = locus_dir / "ld"
            qc_prefix = locus_dir / "qc"
            locus_result: dict[str, object] = {
                "locus_id": str(row.locus_id),
                "chrom": chrom,
                "start": start,
                "end": end,
                "lead_variant_id": str(row.lead_variant_id),
            }
            trait["loci"].append(locus_result)  # type: ignore[union-attr]
            try:
                if not chrom.isdigit() or not 1 <= int(chrom) <= 22:
                    locus_result.update(status="excluded", reason="no_autosomal_ld_panel")
                    write_json(report_path, payload)
                    continue
                planned_count = int(plan.loc[(accession, str(row.locus_id)), "gwas_variant_count"])
                locus_result["gwas_variant_count"] = planned_count
                if planned_count > args.max_dense_ld_variants:
                    locus_result.update(
                        status="excluded",
                        reason="locus_exceeds_dense_ld_variant_limit",
                    )
                    write_json(report_path, payload)
                    continue
                if ids_path.exists():
                    gwas_count = line_count(ids_path)
                else:
                    gwas_count = export_locus_variant_ids(
                        harmonized, ids_path, chrom=chrom, start=start, end=end
                    )
                locus_result["gwas_variant_count"] = gwas_count
                if gwas_count != planned_count:
                    raise ValueError(
                        f"planned/exported GWAS variant count mismatch: {planned_count} != {gwas_count}"
                    )

                matrix = Path(f"{plink_prefix}.unphased.vcor1")
                variants = Path(f"{plink_prefix}.unphased.vcor1.vars")
                afreq = Path(f"{plink_prefix}.afreq")
                if not all(path.is_file() and path.stat().st_size > 0 for path in (matrix, variants, afreq)):
                    subprocess.run(
                        [
                            "bash",
                            str(run_script),
                            str(storage / "processed" / "ld" / "1000g_30x_grch38_eur" / f"1000G_30x_GRCh38.EUR.chr{chrom}"),
                            str(ids_path),
                            str(plink_prefix),
                            str(args.parallel_threads),
                        ],
                        check=True,
                    )
                raw_ld_count = line_count(variants)
                locus_result["raw_ld_variant_count"] = raw_ld_count
                if raw_ld_count == 0:
                    locus_result.update(status="excluded", reason="no_eur_maf_ge_0_01_overlap")
                    write_json(report_path, payload)
                    continue

                qc_report_path = Path(f"{qc_prefix}.report.json")
                if qc_report_path.exists():
                    report = json.loads(qc_report_path.read_text(encoding="utf-8"))
                else:
                    report = audit_plink_ld_bundle(
                        gwas_path=harmonized,
                        matrix_path=matrix,
                        variants_path=variants,
                        afreq_path=afreq,
                        output_prefix=qc_prefix,
                        chrom=chrom,
                        start=start,
                        end=end,
                        min_variant_overlap=args.min_variant_overlap,
                    )
                locus_result.update(
                    status="passed" if report["passed"] else "failed_qc",
                    retained_variant_count=report["retained_variant_count"],
                    alignment_status_counts=report["alignment_status_counts"],
                    failures=report["filtered_ld_qc"]["failures"],
                    qc_report=str(qc_report_path.resolve()),
                )
            except Exception as error:
                locus_result["status"] = "failed_runtime"
                locus_result["error"] = str(error)
            write_json(report_path, payload)

        statuses = [row["status"] for row in trait["loci"]]  # type: ignore[index]
        trait["status_counts"] = {status: statuses.count(status) for status in sorted(set(statuses))}
        trait["status"] = "complete"
        write_json(report_path, payload)

    all_loci = [locus for trait in payload["traits"] for locus in trait.get("loci", [])]  # type: ignore[union-attr]
    payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    payload["overall_status_counts"] = {
        status: sum(locus.get("status") == status for locus in all_loci)
        for status in sorted({str(locus.get("status")) for locus in all_loci})
    }
    payload["passed"] = bool(all_loci) and all(
        locus.get("status") in {"passed", "excluded"} for locus in all_loci
    )
    write_json(report_path, payload)
    print(json.dumps(payload["overall_status_counts"], sort_keys=True))


if __name__ == "__main__":
    main()
