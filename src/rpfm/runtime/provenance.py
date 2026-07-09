from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from rpfm import __version__


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def create_run_manifest(
    *,
    command: Sequence[str],
    config: Mapping[str, object],
    input_paths: Sequence[str | Path] = (),
    random_seed: int = 20260620,
) -> dict[str, object]:
    return {
        "rpfm_version": __version__,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "command": list(command),
        "random_seed": random_seed,
        "config": dict(config),
        "inputs": [
            {"path": str(Path(path)), "sha256": sha256_file(path)} for path in input_paths
        ],
    }


def write_manifest(manifest: Mapping[str, object], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

