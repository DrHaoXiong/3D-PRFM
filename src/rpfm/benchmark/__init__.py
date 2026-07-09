"""Simulation, external validation, metrics, and negative controls."""

from .toy import run_toy_benchmark, toy_payload
from .v3 import run_v3_residual_benchmark

__all__ = ["run_toy_benchmark", "run_v3_residual_benchmark", "toy_payload"]
