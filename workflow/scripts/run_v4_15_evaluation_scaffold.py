from __future__ import annotations

import sys
from pathlib import Path

from rpfm.domain.v4_15 import (
    V415EvaluationScaffoldConfig,
    run_v4_15_evaluation_scaffold,
)


def main() -> int:
    config = V415EvaluationScaffoldConfig(
        output_dir=Path(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_15_nonclaiming_evaluation_scaffold_20260630"
        )
    )
    run_v4_15_evaluation_scaffold(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
