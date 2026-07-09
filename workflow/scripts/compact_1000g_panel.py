#!/usr/bin/env python3
"""Safely compact the locally built 1000G EUR sensitivity LD panel.

The script is intentionally specific to the 3D-RPFM storage layout.  It
compresses chromosome-wide PVAR/AFREQ text files one at a time, validates each
compressed file, and only then removes the uncompressed source.  PGEN/PSAM,
raw VCFs, GWAS data, and existing provenance are never deletion targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PANEL_NAME = "1000g_30x_grch38_eur"
PREFIX_TEMPLATE = "1000G_30x_GRCh38.EUR.chr{chromosome}"
BULKY_LOCUS_NAMES = frozenset({"ld.unphased.vcor1", "qc.matrix.npy"})
EVIDENCE_LOCUS_NAMES = frozenset(
    {
        "gwas.ids",
        "ld.afreq",
        "ld.ld.log",
        "ld.log",
        "ld.unphased.vcor1.vars",
        "qc.alignments.parquet",
        "qc.report.json",
        "qc.variants.parquet",
    }
)
SMOKE_DIRECTORIES = (
    Path("processed/ld/1000g_30x_grch38_eur_smoke"),
    Path("processed/ld/smoke_locus_chr22"),
)
SMOKE_GLOBS = (
    (Path("interim/harmonized"), "smoke_schema11*"),
    (Path("interim/qc_reports"), "smoke_schema11*"),
    (Path("interim/harmonized"), "smoke_chrx*"),
    (Path("interim/qc_reports"), "smoke_chrx*"),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def resolved(path: Path) -> Path:
    return path.expanduser().resolve(strict=True)


def assert_child(path: Path, parent: Path) -> None:
    path.resolve(strict=False).relative_to(parent.resolve(strict=True))


def directory_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run(command: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )


def first_variant_position(pvar: Path, zstd: str) -> int:
    if pvar.suffix == ".zst":
        process = subprocess.Popen(
            [zstd, "-dc", str(pvar)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                if line and not line.startswith("#"):
                    fields = line.rstrip("\n").split("\t")
                    process.stdout.close()
                    process.terminate()
                    process.wait(timeout=10)
                    return int(fields[1])
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
    else:
        with pvar.open("rt", encoding="utf-8") as handle:
            for line in handle:
                if line and not line.startswith("#"):
                    return int(line.rstrip("\n").split("\t")[1])
    raise ValueError(f"no variant rows in {pvar}")


def compress_and_test(source: Path, zstd: str, threads: int) -> Path:
    destination = Path(f"{source}.zst")
    partial = Path(f"{destination}.partial")
    if source.exists() and destination.exists():
        # This is the expected recoverable state when a prior run was
        # interrupted after compression but before source deletion.
        run([zstd, "-t", "--no-progress", str(destination)])
        return destination
    if not source.exists():
        if not destination.is_file() or destination.stat().st_size == 0:
            raise FileNotFoundError(f"missing both source and valid compressed file: {source}")
        run([zstd, "-t", "--no-progress", str(destination)])
        return destination
    partial.unlink(missing_ok=True)
    run(
        [
            zstd,
            f"-T{threads}",
            "-3",
            "--no-progress",
            "-o",
            str(partial),
            str(source),
        ]
    )
    run([zstd, "-t", "--no-progress", str(partial)])
    os.replace(partial, destination)
    return destination


def validate_compressed_pvar(
    *, prefix: Path, compressed_pvar: Path, chromosome: int, plink2: str, zstd: str
) -> None:
    position = first_variant_position(compressed_pvar, zstd)
    with tempfile.TemporaryDirectory(prefix=f"rpfm_chr{chromosome}_") as temporary:
        output = Path(temporary) / "compressed_pvar_check"
        run(
            [
                plink2,
                "--pgen",
                f"{prefix}.pgen",
                "--pvar",
                str(compressed_pvar),
                "--psam",
                f"{prefix}.psam",
                "--chr",
                str(chromosome),
                "--from-bp",
                str(position),
                "--to-bp",
                str(position),
                "--write-snplist",
                "--out",
                str(output),
            ]
        )
        snplist = Path(f"{output}.snplist")
        if not snplist.is_file() or not snplist.read_text(encoding="utf-8").strip():
            raise ValueError(f"PLINK2 did not read a variant from {compressed_pvar}")


def archive_locus_evidence(loci: Path, archive: Path, *, dry_run: bool) -> list[dict[str, Any]]:
    evidence = sorted(
        path
        for path in loci.rglob("*")
        if path.is_file() and path.name in EVIDENCE_LOCUS_NAMES
    )
    rows = [
        {
            "path": str(path.relative_to(loci)),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in evidence
    ]
    if dry_run:
        return rows
    if archive.exists():
        with tarfile.open(archive, "r:gz") as handle:
            archived = sorted(member.name for member in handle.getmembers() if member.isfile())
        expected = sorted(str(path.relative_to(loci)).replace("\\", "/") for path in evidence)
        if archived != expected:
            raise ValueError(f"existing evidence archive does not match inputs: {archive}")
        return rows
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(f"{archive}.partial")
    partial.unlink(missing_ok=True)
    with tarfile.open(partial, "w:gz") as handle:
        for path in evidence:
            handle.add(path, arcname=path.relative_to(loci))
    with tarfile.open(partial, "r:gz") as handle:
        archived = sorted(member.name for member in handle.getmembers() if member.isfile())
    expected = sorted(str(path.relative_to(loci)).replace("\\", "/") for path in evidence)
    if archived != expected:
        raise ValueError("locus evidence archive member validation failed")
    os.replace(partial, archive)
    return rows


def deletion_candidates(storage: Path, loci: Path) -> list[Path]:
    candidates = [
        path for path in loci.rglob("*") if path.is_file() and path.name in BULKY_LOCUS_NAMES
    ]
    for relative in SMOKE_DIRECTORIES:
        target = storage / relative
        assert_child(target, storage)
        if target.exists():
            candidates.append(target)
    for relative, pattern in SMOKE_GLOBS:
        parent = storage / relative
        if parent.is_dir():
            for target in parent.glob(pattern):
                assert_child(target, storage)
                candidates.append(target)
    return sorted(set(candidates))


def remove_candidate(path: Path, storage: Path) -> int:
    assert_child(path, storage)
    size = directory_bytes(path) if path.is_dir() else path.stat().st_size
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    return size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-root", required=True, type=Path)
    parser.add_argument("--plink2", required=True)
    parser.add_argument("--zstd", default="zstd")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--run-label", default=datetime.now().strftime("%Y%m%d"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    storage = resolved(args.storage_root)
    expected_storage = Path("/mnt/d/3D_RPFM/storage")
    if storage != expected_storage:
        raise ValueError(f"refusing unexpected storage root: {storage}")

    panel = resolved(storage / "processed" / "ld" / PANEL_NAME)
    expected_panel = storage / "processed" / "ld" / PANEL_NAME
    if panel != expected_panel:
        raise ValueError(f"refusing unexpected panel directory: {panel}")
    loci = resolved(storage / "processed" / "ld" / "loci")
    archives = storage / "archives" / "qc"
    checksums = storage / "checksums"
    evidence_archive = archives / f"failed_locus_ld_{args.run_label}.tar.gz"
    manifest = archives / f"cleanup_1000g_{args.run_label}.manifest.json"
    compact_checksums = checksums / f"1000g_30x_grch38_eur_compact_{args.run_label}.sha256"
    lock = storage / "processed" / "ld" / ".compact_1000g_panel.lock"

    if not args.dry_run:
        try:
            lock.mkdir()
        except FileExistsError as error:
            raise RuntimeError(f"cleanup lock exists: {lock}") from error

    started = utc_now()
    disk_before = shutil.disk_usage(storage)
    panel_bytes_before = directory_bytes(panel)
    deletions = deletion_candidates(storage, loci)
    deletion_rows = [
        {
            "path": str(path.relative_to(storage)),
            "kind": "directory" if path.is_dir() else "file",
            "bytes": directory_bytes(path) if path.is_dir() else path.stat().st_size,
        }
        for path in deletions
    ]
    try:
        evidence_rows = archive_locus_evidence(
            loci, evidence_archive, dry_run=args.dry_run
        )
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "panel_bytes": panel_bytes_before,
                        "evidence_files": len(evidence_rows),
                        "deletion_bytes": sum(row["bytes"] for row in deletion_rows),
                        "deletions": deletion_rows,
                    },
                    indent=2,
                )
            )
            return

        compression_rows: list[dict[str, Any]] = []
        for chromosome in range(1, 23):
            prefix = panel / PREFIX_TEMPLATE.format(chromosome=chromosome)
            for suffix in (".pgen", ".psam"):
                required = Path(f"{prefix}{suffix}")
                if not required.is_file() or required.stat().st_size == 0:
                    raise FileNotFoundError(f"missing retained panel file: {required}")

            pvar = Path(f"{prefix}.pvar")
            pvar_original_bytes = pvar.stat().st_size if pvar.exists() else None
            compressed_pvar = compress_and_test(pvar, args.zstd, args.threads)
            validate_compressed_pvar(
                prefix=prefix,
                compressed_pvar=compressed_pvar,
                chromosome=chromosome,
                plink2=args.plink2,
                zstd=args.zstd,
            )
            pvar.unlink(missing_ok=True)

            afreq = Path(f"{prefix}.afreq")
            afreq_original_bytes = afreq.stat().st_size if afreq.exists() else None
            compressed_afreq = compress_and_test(afreq, args.zstd, args.threads)
            afreq.unlink(missing_ok=True)
            compression_rows.append(
                {
                    "chromosome": chromosome,
                    "pvar_original_bytes": pvar_original_bytes,
                    "pvar_zst_bytes": compressed_pvar.stat().st_size,
                    "pvar_plink2_validated": True,
                    "afreq_original_bytes": afreq_original_bytes,
                    "afreq_zst_bytes": compressed_afreq.stat().st_size,
                    "zstd_test_passed": True,
                }
            )
            print(
                f"chr{chromosome}: compressed and validated PVAR/AFREQ",
                flush=True,
            )

        removed_rows = []
        for path in deletions:
            if path.exists():
                removed_rows.append(
                    {"path": str(path.relative_to(storage)), "bytes": remove_candidate(path, storage)}
                )

        retained_files: list[Path] = []
        for chromosome in range(1, 23):
            prefix = panel / PREFIX_TEMPLATE.format(chromosome=chromosome)
            for suffix in (".pgen", ".pvar.zst", ".psam", ".afreq.zst", ".log"):
                path = Path(f"{prefix}{suffix}")
                if not path.is_file() or path.stat().st_size == 0:
                    raise FileNotFoundError(f"missing compact panel file: {path}")
                retained_files.append(path)
        unexpected = sorted(panel.glob("*.pvar")) + sorted(panel.glob("*.afreq"))
        partials = sorted(panel.glob("*.partial"))
        if unexpected or partials:
            raise ValueError(f"unexpected uncompressed or partial files: {unexpected + partials}")

        checksum_rows = [
            f"{sha256(path)}  {path.relative_to(panel)}" for path in sorted(retained_files)
        ]
        compact_checksums.parent.mkdir(parents=True, exist_ok=True)
        checksum_partial = Path(f"{compact_checksums}.partial")
        checksum_partial.write_text("\n".join(checksum_rows) + "\n", encoding="utf-8")
        os.replace(checksum_partial, compact_checksums)

        disk_after = shutil.disk_usage(storage)
        payload: dict[str, Any] = {
            "schema_version": "1.0.0",
            "operation": "compact_1000g_eur_sensitivity_panel",
            "status": "completed",
            "started_at_utc": started,
            "completed_at_utc": utc_now(),
            "storage_root": str(storage),
            "panel_directory": str(panel),
            "safety_scope": {
                "retained": [
                    "1000G chromosome PGEN and PSAM",
                    "raw 1000G VCF and indexes",
                    "harmonized GWAS and QC reports",
                    "existing provenance and checksums",
                ],
                "removed": [
                    "validated uncompressed chromosome PVAR and AFREQ",
                    "failed-locus dense LD matrices and NPY copies",
                    "explicit smoke-test outputs",
                ],
            },
            "panel_bytes_before": panel_bytes_before,
            "panel_bytes_after": directory_bytes(panel),
            "disk_free_bytes_before": disk_before.free,
            "disk_free_bytes_after": disk_after.free,
            "disk_free_bytes_gained": disk_after.free - disk_before.free,
            "compression": compression_rows,
            "evidence_archive": {
                "path": str(evidence_archive),
                "bytes": evidence_archive.stat().st_size,
                "sha256": sha256(evidence_archive),
                "source_files": evidence_rows,
            },
            "removed": removed_rows,
            "compact_checksums": {
                "path": str(compact_checksums),
                "sha256": sha256(compact_checksums),
                "file_count": len(retained_files),
            },
        }
        atomic_json(manifest, payload)
        print(json.dumps({key: payload[key] for key in ("status", "panel_bytes_before", "panel_bytes_after", "disk_free_bytes_gained")}, indent=2))
    finally:
        if not args.dry_run:
            lock.rmdir()


if __name__ == "__main__":
    main()
