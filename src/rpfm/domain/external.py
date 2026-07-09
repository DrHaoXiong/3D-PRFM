from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rpfm.errors import LeakageError


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_external_validation_freeze(
    freeze_manifest_path: str | Path,
    model_artifact_path: str | Path,
) -> dict[str, object]:
    manifest_path = Path(freeze_manifest_path)
    model_path = Path(model_artifact_path)
    if not manifest_path.is_file():
        raise LeakageError("external labels are sealed until a freeze manifest exists")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("freeze_status") != "FROZEN_BEFORE_EXTERNAL_VALIDATION":
        raise LeakageError("freeze manifest is not approved for external validation")
    observed = sha256_file(model_path)
    if observed != manifest.get("model_sha256"):
        raise LeakageError("model artifact changed after the external-validation freeze")
    return manifest
