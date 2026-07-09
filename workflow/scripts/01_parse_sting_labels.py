#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rpfm.domain.sting import (
    DEFAULT_OUTPUT_DIR,
    default_label_files_from_manifest,
    parse_label_tables,
    write_label_registry,
    write_provenance,
    write_script_log,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse STING/beeSTING label tables")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--label-file", type=Path, action="append", default=[])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    label_files = list(args.label_file)
    manifest_path = args.output_dir / "data_manifest.tsv"
    if not label_files and manifest_path.exists():
        import pandas as pd

        label_files = default_label_files_from_manifest(pd.read_csv(manifest_path, sep="\t"))
    labels = parse_label_tables(label_files)
    write_label_registry(labels, args.output_dir)
    write_provenance(
        args.output_dir,
        command=sys.argv,
        inputs={"label_files": ";".join(str(path) for path in label_files)},
    )
    write_script_log(
        args.output_dir,
        "01_parse_sting_labels",
        {
            "label_rows": len(labels),
            "positive_pairs": int(labels.label_status.eq("positive").sum()),
            "assayed_nonhits": int(labels.label_status.eq("assayed_nonhit").sum()),
        },
    )
    print(json.dumps({"label_rows": len(labels)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
