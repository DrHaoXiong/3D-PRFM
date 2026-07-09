#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_FILES = {
    "pgen": (".pgen",),
    "pvar": (".pvar.zst", ".pvar"),
    "psam": (".psam",),
    "afreq": (".afreq.zst", ".afreq"),
    "log": (".log",),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def psam_ids(path: Path) -> list[str]:
    lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not lines or lines[0][0] != "#IID":
        raise ValueError(f"invalid PSAM header: {path}")
    return [fields[0] for fields in lines[1:]]


def last_int(pattern: str, text: str, *, default: int | None = None) -> int:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if matches:
        value = matches[-1]
        return int(value[0] if isinstance(value, tuple) else value)
    if default is not None:
        return default
    raise ValueError(f"required log pattern not found: {pattern}")


def validate_chromosome(panel_dir: Path, chromosome: int) -> tuple[dict[str, object], list[Path]]:
    prefix = panel_dir / f"1000G_30x_GRCh38.EUR.chr{chromosome}"
    named_files: dict[str, Path] = {}
    for name, suffixes in REQUIRED_FILES.items():
        matches = [Path(f"{prefix}{suffix}") for suffix in suffixes if Path(f"{prefix}{suffix}").is_file()]
        if len(matches) != 1 or matches[0].stat().st_size == 0:
            raise FileNotFoundError(
                f"expected exactly one nonempty {name} panel output for {prefix}; found {matches}"
            )
        named_files[name] = matches[0]
    files = list(named_files.values())

    log = Path(f"{prefix}.log").read_text(encoding="utf-8")
    if re.search(r"^Error:", log, flags=re.MULTILINE):
        raise ValueError(f"PLINK error recorded for chromosome {chromosome}")
    scanned = last_int(r"--vcf: (\d+) variants scanned\.", log)
    final_variants = last_int(r"(\d+) variants remaining after main filters\.", log)
    sample_count = last_int(
        r"(\d+) samples .* remaining after\nmain filters\.", log
    )
    missing_ids = last_int(
        r"Warning: (\d+) variant IDs erased by --set-all-var-ids", log, default=0
    )
    duplicate_ids = last_int(
        r"--rm-dup: (\d+) duplicated IDs, \d+ variants removed\.", log, default=0
    )
    duplicate_variants_removed = last_int(
        r"--rm-dup: \d+ duplicated IDs, (\d+) variants removed\.", log, default=0
    )
    ids = psam_ids(named_files["psam"])
    if len(ids) != sample_count or len(ids) != len(set(ids)):
        raise ValueError(f"PSAM sample count or uniqueness failure for chromosome {chromosome}")

    return (
        {
            "chromosome": chromosome,
            "source_variants_scanned": scanned,
            "final_variants": final_variants,
            "sample_count": sample_count,
            "long_allele_missing_ids": missing_ids,
            "duplicate_ids_excluded": duplicate_ids,
            "duplicate_variants_excluded": duplicate_variants_removed,
            "psam_ids": ids,
            "files": {name: str(path.resolve()) for name, path in named_files.items()},
        },
        files,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--checksums", required=True, type=Path)
    args = parser.parse_args()
    if args.report.exists() or args.checksums.exists():
        raise FileExistsError("refusing to overwrite panel validation outputs")

    chromosomes: list[dict[str, object]] = []
    files: list[Path] = []
    expected_ids: list[str] | None = None
    for chromosome in range(1, 23):
        summary, chromosome_files = validate_chromosome(args.panel_dir, chromosome)
        ids = summary.pop("psam_ids")
        if expected_ids is None:
            expected_ids = ids
        elif ids != expected_ids:
            raise ValueError(f"EUR sample order differs on chromosome {chromosome}")
        chromosomes.append(summary)
        files.extend(chromosome_files)

    if expected_ids is None or len(expected_ids) != 503:
        raise ValueError(f"expected 503 EUR samples, found {len(expected_ids or [])}")

    args.checksums.parent.mkdir(parents=True, exist_ok=True)
    checksum_rows = []
    for path in sorted(files):
        checksum_rows.append(f"{sha256(path)}  {path.relative_to(args.panel_dir)}")
    args.checksums.write_text("\n".join(checksum_rows) + "\n", encoding="utf-8")

    payload = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "panel": "1000G 30x GRCh38 EUR",
        "source_release": "20220422_3202_phased_SNV_INDEL_SV",
        "sample_count": len(expected_ids),
        "chromosome_count": len(chromosomes),
        "total_final_variants": sum(int(row["final_variants"]) for row in chromosomes),
        "checksums": str(args.checksums.resolve()),
        "chromosomes": chromosomes,
        "passed": True,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("sample_count", "chromosome_count", "total_final_variants", "passed")}))


if __name__ == "__main__":
    main()
