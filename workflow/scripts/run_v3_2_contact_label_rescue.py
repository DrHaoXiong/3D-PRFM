#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rpfm.domain.v3_1 import _json_safe
from rpfm.domain.v3_2_rescue import V32EvidenceRescueConfig, run_v3_2_contact_label_rescue


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run V3.2b contact evidence and label denominator rescue."
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/d/3D_RPFM/storage/processed/v3_2_evidence_label_rescue_20260628",
    )
    parser.add_argument(
        "--v3-1-root",
        default="/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628",
    )
    parser.add_argument("--storage-root", default="/mnt/d/3D_RPFM/storage")
    parser.add_argument("--promoter-window-bp", type=int, default=2000)
    parser.add_argument("--max-auto-download-bytes", type=int, default=10_000_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = [
        "run_v3_2_contact_label_rescue.py",
        "--output-dir",
        args.output_dir,
        "--v3-1-root",
        args.v3_1_root,
        "--storage-root",
        args.storage_root,
        "--promoter-window-bp",
        str(args.promoter_window_bp),
        "--max-auto-download-bytes",
        str(args.max_auto_download_bytes),
    ]
    decision = run_v3_2_contact_label_rescue(
        V32EvidenceRescueConfig(
            output_dir=Path(args.output_dir),
            v3_1_root=Path(args.v3_1_root),
            storage_root=Path(args.storage_root),
            promoter_window_bp=args.promoter_window_bp,
            max_auto_download_bytes=args.max_auto_download_bytes,
        ),
        command=command,
    )
    print(json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
