#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd
import pysam


COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def reverse_complement(allele: str) -> str:
    return allele.translate(COMPLEMENT)[::-1]


def reference_choice(
    fasta: pysam.FastaFile, chrom: str, position: int, allele1: str, allele2: str
) -> str:
    match1 = fasta.fetch(chrom, position - 1, position - 1 + len(allele1)).upper() == allele1
    match2 = fasta.fetch(chrom, position - 1, position - 1 + len(allele2)).upper() == allele2
    if match1 and not match2:
        return "allele1"
    if match2 and not match1:
        return "allele2"
    # VCF indels share a left anchor, so both alleles can match by prefix.
    # Broad/PolyFun manifests are ordered with allele1 as the source reference
    # allele; preserve that contract instead of guessing from allele length.
    if match1 and match2 and len(allele1) != len(allele2):
        return "allele1"
    return "ambiguous" if match1 and match2 else "none"


def adapt_one(
    manifest_path: Path,
    output_dir: Path,
    work_dir: Path,
    chain_path: Path,
    fasta37: pysam.FastaFile,
    fasta38: pysam.FastaFile,
) -> dict[str, object]:
    prefix = manifest_path.name.removesuffix(".gz")
    frame = pd.read_csv(
        manifest_path,
        sep="\t",
        dtype={"chromosome": str, "position": int, "allele1": str, "allele2": str},
    )
    frame.insert(0, "matrix_index", range(len(frame)))
    bed_path = work_dir / f"{prefix}.b37.bed"
    mapped_path = work_dir / f"{prefix}.b38.bed"
    unmapped_path = work_dir / f"{prefix}.unmapped.bed"
    with bed_path.open("w", encoding="utf-8") as handle:
        for row in frame.itertuples(index=False):
            handle.write(
                f"chr{row.chromosome}\t{row.position - 1}\t{row.position}"
                f"\t{row.matrix_index}\t0\t+\n"
            )
    subprocess.run(
        ["liftOver", str(bed_path), str(chain_path), str(mapped_path), str(unmapped_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    mappings: dict[int, list[tuple[str, int, str]]] = {}
    with mapped_path.open(encoding="utf-8") as handle:
        for line in handle:
            chrom, start, _, index, _, strand = line.rstrip().split("\t")[:6]
            mappings.setdefault(int(index), []).append((chrom, int(start) + 1, strand))

    records: list[dict[str, object]] = []
    for row in frame.itertuples(index=False):
        allele1 = row.allele1.upper()
        allele2 = row.allele2.upper()
        source_ref = reference_choice(
            fasta37, f"chr{row.chromosome}", row.position, allele1, allele2
        )
        matches = mappings.get(row.matrix_index, [])
        record: dict[str, object] = {
            "matrix_index": row.matrix_index,
            "rsid": row.rsid,
            "chrom_b37": row.chromosome,
            "pos_b37": row.position,
            "allele1_b37": allele1,
            "allele2_b37": allele2,
            "source_ref_allele": source_ref,
            "mapping_count": len(matches),
        }
        if len(matches) != 1:
            record["status"] = "unmapped" if not matches else "multiple_mapping"
            records.append(record)
            continue
        chrom38, position38, strand = matches[0]
        target1 = reverse_complement(allele1) if strand == "-" else allele1
        target2 = reverse_complement(allele2) if strand == "-" else allele2
        target_ref = reference_choice(fasta38, chrom38, position38, target1, target2)
        record.update(
            {
                "chrom_b38": chrom38.removeprefix("chr"),
                "pos_b38": position38,
                "strand": strand,
                "allele1_b38": target1,
                "allele2_b38": target2,
                "target_ref_allele": target_ref,
            }
        )
        if source_ref not in {"allele1", "allele2"}:
            record["status"] = f"source_reference_{source_ref}"
        elif target_ref not in {"allele1", "allele2"}:
            record["status"] = f"target_reference_{target_ref}"
        else:
            record.update(
                {
                    "ref_b38": target1 if target_ref == "allele1" else target2,
                    "alt_b38": target2 if target_ref == "allele1" else target1,
                    "a1_to_alt_sign": -1 if target_ref == "allele1" else 1,
                    "status": "passed",
                }
            )
        records.append(record)

    result = pd.DataFrame(records).sort_values("matrix_index")
    result.to_parquet(output_dir / f"{prefix}.grch38.parquet", index=False)
    counts = {key: int(value) for key, value in result.status.value_counts().items()}
    report: dict[str, object] = {
        "block_prefix": prefix,
        "input_variants": len(frame),
        "status_counts": counts,
        "passed_variants": counts.get("passed", 0),
        "pass_rate": counts.get("passed", 0) / len(frame),
        "source_build": "GRCh37/hg19",
        "target_build": "GRCh38/hg38",
        "chain": chain_path.name,
        "policy": (
            "one-to-one point liftover; strand-aware alleles; bidirectional "
            "reference validation; no repair"
        ),
    }
    (output_dir / f"{prefix}.liftover_qc.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--grch37-fasta", type=Path, required=True)
    parser.add_argument("--grch38-fasta", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    manifests = sorted(args.input_dir.glob("*.gz"))
    if not manifests:
        raise FileNotFoundError(f"no .gz manifests in {args.input_dir}")
    reports: list[dict[str, object]] = []
    with pysam.FastaFile(str(args.grch37_fasta)) as fasta37, pysam.FastaFile(
        str(args.grch38_fasta)
    ) as fasta38:
        for ordinal, manifest in enumerate(manifests, 1):
            report = adapt_one(
                manifest,
                args.output_dir,
                args.work_dir,
                args.chain,
                fasta37,
                fasta38,
            )
            reports.append(report)
            print(
                f"[{ordinal:02d}/{len(manifests)}] {report['block_prefix']} "
                f"pass={report['pass_rate']:.6f}",
                flush=True,
            )
    total = sum(int(report["input_variants"]) for report in reports)
    passed = sum(int(report["passed_variants"]) for report in reports)
    aggregate = {
        "schema_version": "1.0.0",
        "block_count": len(reports),
        "total_input_variants": total,
        "total_passed_variants": passed,
        "overall_pass_rate": passed / total,
        "blocks": reports,
    }
    (args.output_dir / "aggregate_liftover_qc.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: aggregate[key] for key in aggregate if key != "blocks"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
