#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rpfm.domain.sting import (
    DEFAULT_OUTPUT_DIR,
    build_resource_manifest,
    download_manifest_small_files,
    ensure_layout,
    write_data_manifest,
    write_provenance,
    write_readme,
    write_script_log,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Discover STING/beeSTING GEO resources")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--max-bytes", type=int, default=50 * 1024 * 1024)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_layout(args.output_dir)
    write_readme(args.output_dir)
    manifest = build_resource_manifest()
    if not args.no_download:
        manifest = download_manifest_small_files(
            manifest, args.output_dir, max_bytes=args.max_bytes
        )
    write_data_manifest(manifest, args.output_dir)
    write_provenance(
        args.output_dir,
        command=sys.argv,
        inputs={"step": "00_discover_sting_resources"},
    )
    write_script_log(
        args.output_dir,
        "00_discover_sting_resources",
        {
            "downloaded": int(manifest.download_status.astype(str).eq("downloaded").sum()),
            "resources": len(manifest),
        },
    )
    print(json.dumps({"resources": len(manifest)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
