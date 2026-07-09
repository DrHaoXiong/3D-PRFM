from __future__ import annotations

from typing import Mapping

from .distributions import temperature_softmax


def context_support(scores: Mapping[str, float], temperature: float = 1.0) -> dict[str, float]:
    """Exploratory context support; not a calibrated real-data posterior."""

    return temperature_softmax(scores, temperature)

