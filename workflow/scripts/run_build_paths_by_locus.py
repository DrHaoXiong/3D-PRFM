#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import pandas as pd

from rpfm.paths import build_paths, write_path_build


_PROMOTERS: pd.DataFrame | None = None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_partition_manifest(path: Path) -> dict[str, dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["partitions"] if isinstance(payload, dict) else payload
    return {str(row["locus_id"]): row for row in rows}


def initialize_worker(promoters_path: str) -> None:
    global _PROMOTERS
    _PROMOTERS = pd.read_parquet(promoters_path)


def run_locus(task: dict[str, object]) -> dict[str, object]:
    if _PROMOTERS is None:
        raise RuntimeError("worker promoter annotation was not initialized")
    started = time.monotonic()
    locus_id = str(task["locus_id"])
    slug = str(task["slug"])
    output_root = Path(str(task["output_root"]))
    final = output_root / slug
    if final.exists():
        success = final / "_SUCCESS"
        if success.exists() and bool(task["resume"]):
            return {
                "locus_id": locus_id,
                "slug": slug,
                "status": "reused",
                "elapsed_seconds": 0.0,
            }
        raise RuntimeError(f"output already exists without --resume: {final}")
    temporary = output_root / f".{slug}.tmp.{os.getpid()}"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    try:
        variants = pd.DataFrame(task["variants"])
        evidence_paths = [Path(str(value)) for value in task["evidence_paths"]]
        evidence = [pd.read_parquet(path) for path in evidence_paths]
        result = build_paths(
            variants,
            evidence,
            promoters=_PROMOTERS,
            window_bp=int(task["window_bp"]),
        )
        write_path_build(result, temporary)
        diagnostics = {
            **result.diagnostics,
            "locus_id": locus_id,
            "input_evidence_rows": {
                path.name: len(frame) for path, frame in zip(evidence_paths, evidence, strict=True)
            },
        }
        (temporary / "path_diagnostics.json").write_text(
            json.dumps(diagnostics, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        provenance = {
            "schema_version": "2.0.0",
            "locus_id": locus_id,
            "window_bp": int(task["window_bp"]),
            "variant_count": len(variants),
            "inputs": [
                {"path": str(path), "sha256": sha256(path)} for path in evidence_paths
            ],
            "promoters_sha256": str(task["promoters_sha256"]),
        }
        (temporary / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (temporary / "_SUCCESS").write_text("schema_version=2.0.0\n", encoding="utf-8")
        temporary.replace(final)
        return {
            "locus_id": locus_id,
            "slug": slug,
            "status": "completed",
            "variant_count": len(variants),
            "raw_evidence_count": len(result.raw_evidence),
            "path_count": len(result.features),
            "elapsed_seconds": time.monotonic() - started,
        }
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant-manifest", type=Path, required=True)
    parser.add_argument("--nasser-partitions", type=Path, required=True)
    parser.add_argument("--javierre-partitions", type=Path, required=True)
    parser.add_argument("--promoters", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-bp", type=int, default=1_000_000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    variants = pd.read_parquet(
        args.variant_manifest,
        columns=["locus_id", "variant_id_grch38"],
    ).drop_duplicates()
    nasser = load_partition_manifest(args.nasser_partitions)
    javierre = load_partition_manifest(args.javierre_partitions)
    loci = sorted(variants.locus_id.astype(str).unique())
    if set(loci) != set(nasser) or set(loci) != set(javierre):
        raise RuntimeError("partition manifests do not match the frozen locus set")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    promoters_sha256 = sha256(args.promoters)
    tasks: list[dict[str, object]] = []
    for locus in loci:
        rows = variants.loc[variants.locus_id.astype(str) == locus, ["variant_id_grch38"]]
        evidence_paths = [
            value
            for value in (nasser[locus].get("path"), javierre[locus].get("path"))
            if value
        ]
        tasks.append(
            {
                "locus_id": locus,
                "slug": str(javierre[locus]["slug"]),
                "variants": rows.to_dict(orient="records"),
                "evidence_paths": evidence_paths,
                "promoters_sha256": promoters_sha256,
                "output_root": str(args.output_dir),
                "window_bp": args.window_bp,
                "resume": args.resume,
            }
        )

    results: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize_worker,
        initargs=(str(args.promoters),),
    ) as executor:
        future_tasks = {executor.submit(run_locus, task): task for task in tasks}
        for index, future in enumerate(as_completed(future_tasks), start=1):
            task = future_tasks[future]
            try:
                result = future.result()
                results.append(result)
                print(
                    f"[{index:02d}/{len(tasks)}] {result['locus_id']} "
                    f"{result['status']} paths={result.get('path_count', 'NA')} "
                    f"seconds={float(result['elapsed_seconds']):.1f}",
                    flush=True,
                )
            except Exception as error:
                failures.append({"locus_id": str(task["locus_id"]), "error": repr(error)})
                print(
                    f"[{index:02d}/{len(tasks)}] {task['locus_id']} FAILED {error!r}",
                    flush=True,
                )
    summary = {
        "schema_version": "2.0.0",
        "locus_count": len(loci),
        "completed_count": sum(row["status"] == "completed" for row in results),
        "reused_count": sum(row["status"] == "reused" for row in results),
        "failure_count": len(failures),
        "total_variant_count": int(variants.variant_id_grch38.nunique()),
        "total_raw_evidence_count": sum(int(row.get("raw_evidence_count", 0)) for row in results),
        "total_path_count": sum(int(row.get("path_count", 0)) for row in results),
        "results": sorted(results, key=lambda row: str(row["locus_id"])),
        "failures": failures,
    }
    (args.output_dir / "build_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if failures or len(results) != len(loci):
        raise RuntimeError(f"{len(failures)} locus builds failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
