from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _table_text(frame: pd.DataFrame, max_rows: int = 30) -> str:
    if frame is None or frame.empty:
        return "(empty)"
    return frame.head(max_rows).to_string(index=False)


def write_v4_final_report(output: Path, tables: dict[str, pd.DataFrame], decision: dict[str, Any]) -> None:
    gates = json.loads((output / "v4_identifiability_gates.json").read_text(encoding="utf-8"))
    overall = decision.get("overall_decision", decision.get("decision", "UNKNOWN"))
    residual_skipped = bool(decision.get("residual_training_skipped", False))
    text = f"""# 3D-RPFM V4 Rescue Sprint Final Report

## 1. Executive summary

Overall decision: `{overall}`

The patched V4 run remains `{overall}`. This is not a performance failure of a
trained residual model, because no residual model was eligible to train.
The V4 scaffold diagnostic is `{decision.get("v4_scaffold_diagnostic", "UNKNOWN")}`:
it correctly blocked performance claims. True V4 performance rescue is
`{decision.get("v4_performance_rescue_implementation", "UNKNOWN")}` because
ABC-overlap is absent or below threshold, new variant-effect evidence is empty,
and core V4 regimes are not evaluable in the current run.

## 2. V4 scaffold diagnostic versus V4 performance-rescue implementation

```json
{json.dumps({
    "v4_scaffold_diagnostic": decision.get("v4_scaffold_diagnostic"),
    "v4_performance_rescue_implementation": decision.get("v4_performance_rescue_implementation"),
    "performance_go": decision.get("performance_go"),
    "selective_assignment_go": decision.get("selective_assignment_go"),
    "overall_decision": overall,
}, indent=2, sort_keys=True)}
```

## 3. Revised estimand

For signal `k`:

```text
R_k(v,g) = alpha_QC[k,v] * q[k,v] * r_theta(g | v)
U_k(v)   = alpha_QC[k,v] * (1 - q[k,v])
```

The allowed interpretation is signal-conditioned regulatory assignment
probability, not a fully calibrated causal posterior.

## 4. Benchmark inventory and denominator status

```text
{_table_text(tables.get("benchmark_inventory"))}
```

## 5. New evidence ingestion status

```text
{_table_text(tables.get("evidence_ingestion"))}
```

V4 performance-rescue implementation: `{decision.get("v4_performance_rescue_implementation", "UNKNOWN")}`.
If all new variant-effect evidence sources are empty or not implemented, V4
cannot claim variant-effect residual gain.

## 6. ABC-overlap and ABC-residualized evaluation status

```json
{json.dumps({
    "abc_residualized_scaffold_available": gates.get("abc_residualized_scaffold_available"),
    "abc_residualized_evaluation_executed": gates.get("abc_residualized_evaluation_executed"),
    "abc_available_fraction": gates.get("abc_available_fraction"),
    "abc_overlap_gate": gates.get("abc_overlap_gate"),
    "abc_residualized_language_allowed": gates.get("abc_residualized_language_allowed"),
}, indent=2, sort_keys=True)}
```

V4 supports ABC-residualized evaluation by design, but the current diagnostic run
could not execute a true ABC-residualized benchmark because ABC-overlap was zero
or below threshold. Therefore this report must not be read as an actual
ABC-residualized performance evaluation.

## 7. Direct evidence coverage audit

```json
{json.dumps(gates.get("direct_evidence_gate", {}), indent=2, sort_keys=True)}
```

## 8. Residual feature role and orthogonality audit

```json
{json.dumps({
    "legacy_annotation_orthogonality_gate": gates.get("legacy_annotation_orthogonality_gate"),
    "variant_effect_evidence_gate": gates.get("variant_effect_evidence_gate"),
    "new_residual_evidence_gate": gates.get("new_residual_evidence_gate"),
    "artifact_only_gate": gates.get("artifact_only_gate"),
    "primary_residual_eligibility_gate": gates.get("primary_residual_eligibility_gate"),
    "orthogonality_gate": gates.get("orthogonality_gate"),
}, indent=2, sort_keys=True)}
```

```text
{_table_text(tables.get("feature_audit"))}
```

Legacy regulatory annotation/activity features may pass diagnostic orthogonality,
but they are not sufficient for the V4 primary residual gate.

## 9. Strong baseline s0 contents and performance

### s0 feature groups used

```text
{_table_text(tables.get("s0_feature_groups"))}
```

### s0 calibration

```text
{_table_text(tables.get("s0_calibration"))}
```

## 10. Residual model status: skipped or trained

Residual training skipped: `{residual_skipped}`.

If residual training is skipped, M5 was not trained. M5 scores equal M2 scores by
construction because identifiability gates failed. These rows are included only
to preserve the output schema and must not be interpreted as residual model
performance.

```text
{_table_text(tables.get("model_artifact"))}
```

### Diagnostic metric table

```text
{_table_text(tables.get("performance_metrics"))}
```

## 11. Distance-matched distal construction

Distance-matched distal is only evaluable when actual positive/non-hit distance
matching succeeds. The stratum is never duplicated from the distal stratum.

```text
{_table_text(tables.get("distance_matched_summary"))}
```

Distance-matched distal status: `{decision.get("distance_matched_distal_status", "UNKNOWN")}`.

## 12. Core V4 regime evaluability

Core V4 performance-rescue regimes were not evaluable in this run unless marked
`EVALUABLE` below.

```text
{_table_text(tables.get("stratum_registry"))}
```

## 13. Selective assignment with baseline comparisons

```text
{_table_text(tables.get("selective_metrics"))}
```

SELECTIVE_ASSIGNMENT_GO is not allowed without matched baseline comparisons
against distance and s0, with ABC/rE2G/PIP×ABC included when available.

## 14. Null-control implementation and run status

```text
{_table_text(tables.get("null_controls"))}
```

## 15. LD-sensitive signal-layer diagnostic status

GWAS signal-layer assignment is scaffolded but no GWAS-level performance claim
is made without a GWAS-level truth set.

## 16. Claim boundary

```json
{json.dumps(decision.get("claim_boundary", decision), indent=2, sort_keys=True)}
```

## 17. Final decision

The V4 decision is `{overall}`.

```json
{json.dumps(decision, indent=2, sort_keys=True)}
```

## 18. Next required inputs for true V4 performance-rescue

- A non-empty, schema-valid STING/beeSTING or variant-effect label denominator
  with explicit positive and assayed non-hit pairs.
- New orthogonal variant-effect evidence, not only legacy regulatory annotation
  or contact support.
- ABC/rE2G overlap sufficient to execute true ABC-residualized evaluation.
- Claim-eligible direct-supported, distal, ABC-overlap, context-matched, and
  LD-stable strata.
- Implemented and runnable null controls.
"""
    (output / "v4_final_report.md").write_text(text, encoding="utf-8")
