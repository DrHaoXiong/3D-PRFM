from __future__ import annotations

import argparse
import json
from pathlib import Path

from rpfm.domain.v4_1 import load_v4_1_config, run_v4_1_step


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_step(step: str) -> None:
    parser = argparse.ArgumentParser(description=f"Run 3D-RPFM V4.1 step: {step}")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "config" / "v4_1_identifiability_data_rescue_20260629.yaml"),
    )
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    config = load_v4_1_config(args.config)
    if args.output_dir:
        config = type(config)(**{**config.__dict__, "output_dir": Path(args.output_dir)})
    decision = run_v4_1_step(config, step, command=[f"run_v4_1_{step}.py", "--config", args.config])
    print(json.dumps(decision, indent=2, sort_keys=True))
