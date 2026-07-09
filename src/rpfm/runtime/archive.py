from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from rpfm import __version__
from rpfm.contracts.schema import SCHEMA_VERSION


_EXCLUDED_PARTS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".snakemake",
    "__pycache__",
    "rpfm.egg-info",
}
_EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _included_files(project_root: Path) -> list[Path]:
    files: list[Path] = []
    for path in project_root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(project_root)
        if any(part in _EXCLUDED_PARTS for part in relative.parts):
            continue
        if path.suffix in _EXCLUDED_SUFFIXES:
            continue
        files.append(path)
    return sorted(files, key=lambda value: value.relative_to(project_root).as_posix())


def archive_code_snapshot(
    project_root: str | Path,
    output_prefix: str | Path,
    *,
    run_label: str,
) -> dict[str, object]:
    root = Path(project_root).resolve()
    prefix = Path(output_prefix)
    archive = Path(f"{prefix}.tar.gz")
    external_manifest = Path(f"{prefix}.manifest.json")
    if not root.is_dir():
        raise NotADirectoryError(root)
    if archive.exists() or external_manifest.exists():
        raise FileExistsError("refusing to overwrite code archive")

    files = _included_files(root)
    file_rows = [
        {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in files
    ]
    created_at = datetime.now(timezone.utc).isoformat()
    embedded: dict[str, object] = {
        "archive_schema_version": "1.0.0",
        "rpfm_schema_version": SCHEMA_VERSION,
        "rpfm_version": __version__,
        "run_label": run_label,
        "created_at_utc": created_at,
        "source_root": str(root),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "files": file_rows,
    }
    manifest_bytes = (json.dumps(embedded, indent=2, sort_keys=True) + "\n").encode("utf-8")

    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(archive.suffix + ".partial")
    try:
        with tarfile.open(temporary, mode="w:gz", compresslevel=9) as handle:
            for path in files:
                handle.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
            info = tarfile.TarInfo("CODE_ARCHIVE_MANIFEST.json")
            info.size = len(manifest_bytes)
            info.mtime = 0
            info.mode = 0o444
            handle.addfile(info, io.BytesIO(manifest_bytes))
        os.replace(temporary, archive)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise

    payload = dict(embedded)
    payload["archive_path"] = str(archive.resolve())
    payload["archive_size_bytes"] = archive.stat().st_size
    payload["archive_sha256"] = _sha256(archive)
    external_manifest.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload
