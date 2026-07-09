from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _table(frame: pd.DataFrame | None, max_rows: int = 25) -> str:
    if frame is None or frame.empty:
        return "(empty)"
    return frame.head(max_rows).to_string(index=False)


def write_v4_1_report(output: Path, tables: dict[str, pd.DataFrame], decision: dict[str, Any]) -> None:
    text = f"""# 3D-RPFM V4.1 Identifiability Data Rescue Report

## 1. Executive summary

V4.1 is a data-identifiability sprint, not a performance sprint.
Residual training is allowed only if data-rescue gates pass.

Decision: `{decision["overall_decision"]}`

Residual model training allowed: `{decision["residual_model_training_allowed"]}`.

If gates fail, this is not evidence that 3D-RPFM biology is false. It means the
current observational data do not identify the required estimand.

## 2. Why V4.1 exists

V4.1 tests whether the missing observational conditions behind V4 can be repaired:
explicit positive/nonhit denominators, new variant-effect evidence, ABC/rE2G
overlap, powered distance-matched/direct-supported strata, and artifact-control
readiness.

## 3. Biological latent object and observable proxies

The target object remains:

```text
R_k(v,g) = alpha_QC[k,v] * q_kv * r(g|v)
```

V4.1 asks whether `q_kv` and residual `r(g|v)` are observable from current
resources. It does not estimate a causal posterior.

## 4. Resource discovery and ingestion status

```text
{_table(tables.get("resource_inventory"))}
```

## 5. Coordinate harmonization status

```text
{_table(tables.get("coordinate_report"))}
```

## 6. ABC-overlap rescue result

```text
{_table(tables.get("abc_summary"))}
```

## 7. Variant-effect evidence ingestion result

```text
{_table(tables.get("variant_effect_coverage"))}
```

## 8. STING/beeSTING or equivalent denominator status

```text
{_table(tables.get("sting_audit"))}
```

## 9. q_kv identifiability audit

```text
{_table(tables.get("q_audit"))}
```

## 10. r(g|v) residual identifiability audit

```text
{_table(tables.get("r_audit"))}
```

## 11. Distance-matched distal benchmark construction

```text
{_table(tables.get("distance_summary"))}
```

## 12. Direct-supported multi-gene benchmark construction

```text
{_table(tables.get("direct_summary"))}
```

## 13. Artifact-control readiness

```text
{_table(tables.get("artifact_readiness"))}
```

## 14. Data-rescue decision

```json
{json.dumps(decision, indent=2, sort_keys=True)}
```

## 15. What is now identifiable

```text
{_table(tables.get("gate_summary"))}
```

## 16. What remains not identifiable

Primary blockers are any gates marked not passed above. In particular, V4.1
requires non-missing variant-effect evidence in positives and assayed nonhits
before residual modeling is statistically identifiable.

## 17. Whether residual model training is allowed

Residual training allowed: `{decision["residual_model_training_allowed"]}`.

No V4.1 performance claim is allowed.

## 18. Next required external inputs

- Variant-level regulatory-effect evidence with explicit assayed nonhits.
- ABC/rE2G overlap compatible with the V4 candidate universe.
- A powered direct-supported, distal, distance-matched benchmark.
- Implemented artifact controls before any performance-oriented model sprint.
"""
    (output / "v4_1_identifiability_data_rescue_report.md").write_text(text, encoding="utf-8")
