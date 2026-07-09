from __future__ import annotations

import sys
from pathlib import Path

from rpfm.domain.v4_14 import (
    V414DirectEvidenceOverlapConfig,
    run_v4_14_direct_evidence_overlap,
)


def main() -> int:
    config = V414DirectEvidenceOverlapConfig(
        output_dir=Path(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_14_denominator_direct_evidence_overlap_20260630"
        )
    )
    run_v4_14_direct_evidence_overlap(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
