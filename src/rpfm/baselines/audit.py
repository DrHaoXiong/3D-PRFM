from __future__ import annotations

from dataclasses import asdict
from typing import Iterable, Mapping

from .registry import BASELINES


def audit_baselines(
    available_inputs: Iterable[str], locus_overlap: Mapping[str, float] | None = None
) -> list[dict[str, object]]:
    available = set(available_inputs)
    overlaps = locus_overlap or {}
    output: list[dict[str, object]] = []
    for baseline in BASELINES:
        missing = sorted(baseline.required_inputs.difference(available))
        overlap = overlaps.get(baseline.name)
        status = "available" if not missing else "unavailable"
        if baseline.tier == "overlap_mandatory" and not missing:
            status = "mandatory_on_overlap"
        row = asdict(baseline)
        row["required_inputs"] = sorted(baseline.required_inputs)
        row.update({"missing_inputs": missing, "locus_overlap": overlap, "status": status})
        output.append(row)
    return output

