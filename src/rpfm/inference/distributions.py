from __future__ import annotations

import math
from typing import Mapping


def temperature_softmax(scores: Mapping[str, float], temperature: float = 1.0) -> dict[str, float]:
    if not scores:
        return {}
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and greater than zero")
    checked = {key: float(value) for key, value in scores.items()}
    if any(not key for key in checked):
        raise ValueError("softmax keys must be non-empty")
    if any(not math.isfinite(value) for value in checked.values()):
        raise ValueError("softmax scores must be finite")
    maximum = max(checked.values()) / temperature
    exponentials = {
        key: math.exp(value / temperature - maximum) for key, value in checked.items()
    }
    denominator = math.fsum(exponentials.values())
    return {key: value / denominator for key, value in exponentials.items()}


def distribution_entropy(probabilities: Mapping[str, float]) -> float:
    return -math.fsum(p * math.log(p) for p in probabilities.values() if p > 0.0)

