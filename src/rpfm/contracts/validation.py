from __future__ import annotations

import math
from typing import TypeVar

E = TypeVar("E", bound=Exception)


def finite_probability(
    value: float,
    name: str,
    *,
    error_type: type[E] = ValueError,
) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise error_type(f"{name} must be a finite probability in [0, 1], got {value!r}")
    return value

