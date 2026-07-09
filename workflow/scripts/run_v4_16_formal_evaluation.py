from __future__ import annotations

import sys
from pathlib import Path

from rpfm.domain.v4_16 import (
    V416FormalEvaluationConfig,
    run_v4_16_formal_evaluation,
)


def main() -> int:
    config = V416FormalEvaluationConfig(
        output_dir=Path(
            "/mnt/d/3D_RPFM/storage/processed/"
            "v4_16_formal_residual_evaluation_20260630"
        )
    )
    run_v4_16_formal_evaluation(config, command=sys.argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
