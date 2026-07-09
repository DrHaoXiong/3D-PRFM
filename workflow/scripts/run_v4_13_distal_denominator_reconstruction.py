from __future__ import annotations

import sys
from pathlib import Path

from rpfm.domain.v4_13 import (
    V413DistalDenominatorConfig,
    run_v4_13_distal_denominator_reconstruction,
)


def main() -> int:
    config = V413DistalDenominatorConfig(
        output_dir=Path(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_13_distal_perturbation_denominator_20260630"
        )
    )
    run_v4_13_distal_denominator_reconstruction(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
