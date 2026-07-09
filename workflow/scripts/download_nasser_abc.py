#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ftplib
import hashlib
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote


HOST = "ftp.broadinstitute.org"
BASE = "/outgoing/lincRNA/ABC/Nasser2021-Full-ABC-Output/ABC-Output"
FILENAME = "EnhancerPredictionsFull.txt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def list_biosamples() -> list[str]:
    with ftplib.FTP(HOST, timeout=60) as ftp:
        ftp.login()
        return sorted(name for name in ftp.nlst(BASE) if name.rsplit("/", 1)[-1])


def remote_size(biosample: str, attempts: int = 8) -> int:
    remote = f"{BASE}/{biosample}/Predictions_AvgHiC/{FILENAME}"
    size = None
    for attempt in range(attempts):
        try:
            with ftplib.FTP(HOST, timeout=60) as ftp:
                ftp.login()
                ftp.voidcmd("TYPE I")
                size = ftp.size(remote)
            break
        except ftplib.error_perm as error:
            if not str(error).startswith("530") or attempt == attempts - 1:
                raise
            time.sleep(min(5 * (2**attempt), 60))
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(min(5 * (2**attempt), 60))
    if size is None:
        raise RuntimeError(f"FTP server did not report a size for {remote}")
    return int(size)


def download_one(
    root: Path,
    biosample: str,
    socks5_proxy: str | None = None,
) -> dict[str, object]:
    destination = root / biosample / FILENAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    size = remote_size(biosample)
    if destination.exists() and destination.stat().st_size == size:
        return {
            "biosample": biosample, "path": str(destination), "bytes": size,
            "sha256": sha256(destination), "status": "reused",
        }
    remote = f"{BASE}/{biosample}/Predictions_AvgHiC/{FILENAME}"
    url = f"ftp://{HOST}{quote(remote, safe='/')}"
    fd, temporary_name = tempfile.mkstemp(prefix=FILENAME + ".", dir=destination.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        command = [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--retry",
            "4",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "30",
            "--speed-time",
            "60",
            "--speed-limit",
            "1024",
            "--max-time",
            "900",
            "--output",
            str(temporary),
            url,
        ]
        if socks5_proxy:
            command[1:1] = ["--socks5-hostname", socks5_proxy]
        subprocess.run(
            command,
            check=True,
            timeout=930,
        )
        if temporary.stat().st_size != size:
            raise RuntimeError(
                f"size mismatch for {biosample}: {temporary.stat().st_size} != {size}"
            )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "biosample": biosample, "path": str(destination), "bytes": size,
        "sha256": sha256(destination), "status": "downloaded",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--missing-only",
        action="store_true",
        help="Download only absent canonical files, then rebuild a full manifest.",
    )
    parser.add_argument(
        "--socks5-proxy",
        help="Optional SOCKS5 proxy, for example 127.0.0.1:7897.",
    )
    args = parser.parse_args()
    all_biosamples = [path.rsplit("/", 1)[-1] for path in list_biosamples()]
    biosamples = all_biosamples
    if args.limit is not None:
        biosamples = biosamples[: args.limit]
        all_biosamples = biosamples
    if args.missing_only:
        biosamples = [
            biosample
            for biosample in biosamples
            if not (args.output_root / biosample / FILENAME).exists()
        ]
    records: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                download_one,
                args.output_root,
                biosample,
                args.socks5_proxy,
            ): biosample
            for biosample in biosamples
        }
        for index, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            records.append(record)
            print(
                f"[{index:03d}/{len(biosamples)}] {record['biosample']} "
                f"{record['bytes']} {record['status']}",
                flush=True,
            )
    statuses = {
        str(record["biosample"]): str(record["status"])
        for record in records
    }
    manifest_records: list[dict[str, object]] = []
    missing: list[str] = []
    for biosample in all_biosamples:
        path = args.output_root / biosample / FILENAME
        if not path.exists():
            missing.append(biosample)
            continue
        manifest_records.append(
            {
                "biosample": biosample,
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "status": statuses.get(biosample, "present"),
            }
        )
    if missing:
        raise RuntimeError(f"missing {len(missing)} biosamples: {missing}")
    payload = {
        "schema_version": "1.0.0",
        "source": f"ftp://{HOST}{BASE}",
        "model_version": "ABC_v0.2.1",
        "file": FILENAME,
        "biosample_count": len(manifest_records),
        "total_bytes": sum(int(record["bytes"]) for record in manifest_records),
        "records": manifest_records,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "download_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
