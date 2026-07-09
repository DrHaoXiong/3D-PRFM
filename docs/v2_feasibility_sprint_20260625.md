# 3D-RPFM v2 feasibility sprint gate — 2026-06-25

## Status

The short v2 feasibility sprint was executed as an existing-score audit. It did not retrain
or recalibrate the frozen v1/Phase 4b models. The result is:

```text
NO_GO_AS_STRONG_METHOD_NOW
```

This is not a recommendation to stop the project. It means the current data and frozen scores
do not justify pushing 3D-RPFM as a strong new method without either task-matched labels,
a redesigned v2 model, or a new benchmark.

## Output location

```text
D:/3D_RPFM/storage/processed/v2_feasibility/tiered_direct_sprint_20260625
```

Key files:

- `v2_feasibility_sprint_report.md`
- `v2_feasibility_gate_decision.json`
- `perturbation_task_metrics.parquet`
- `direct_tier_bootstrap_deltas.parquet`
- `perturbation_candidate_counts.parquet`
- `gwas_candidate_universe_metrics.parquet`
- `ranking_stability_metrics.parquet`
- `provenance.json`

## Gate criteria

| Criterion | Result |
|---|---:|
| Direct tier beats distance/degree/depth controls in at least one task | pass |
| Direct tier matches or beats ABC AUPRC point estimate in at least one task | pass |
| GWAS candidate explosion is mitigated by direct tier | pass |
| Global-softmax instability supports tiered redesign | pass |
| Positive ABC-gain trend in at least one task | fail |

## Main quantitative findings

### Candidate explosion

The direct-supported tier substantially reduces candidate cardinality in the GWAS path graph:

| Candidate universe | Median | P95 | P99 | Max |
|---|---:|---:|---:|---:|
| Global union | 54 | 128 | 151 | 171 |
| Direct-supported | 0 | 9 | 19 | 81 |
| Distance rescue | 52 | 122 | 148 | 163 |

The direct tier places 93.7% of variants at or below the Fulco OOF candidate-count p99 of 7,
and 97.6% at or below the broader Fulco full p99 of 13. This supports the tiered-candidate
redesign.

### Ranking stability

Global softmax is highly sensitive to removing direct-supported candidates:

| Comparison | Median TV | Top-gene agreement |
|---|---:|---:|
| Global vs supported-only | 0.8645 | 0.2593 |
| Global vs distance-only | 0.0378 | 0.7963 |
| Global vs promoter-proximal-only | 0.9970 | 0.0556 |

This confirms that global softmax is not a stable v2 object and that separate tier denominators
are justified.

### Perturbation ranking

On the direct-tier rows:

| Dataset | Model AUPRC | ABC AUPRC | Model minus ABC |
|---|---:|---:|---:|
| Fulco OOF | 0.5993 | 0.5099 | +0.0894 |
| Gasperini exposed | 0.2054 | 0.2069 | -0.0016 |

Fulco OOF has a positive model-vs-ABC point estimate, but the grouped-bootstrap CI is wide
and includes negative values: `[-0.1533, 0.2679]`.

Gasperini exposed validation is effectively tied with ABC by point estimate and does not show a
positive trend: `[-0.0313, 0.0229]`.

The model beats distance, degree-proxy, and assay-depth-proxy controls on Gasperini direct-tier
rows, but this is not enough to pass the sprint because ABC remains unbeaten.

## Interpretation

The sprint supports the structural redesign:

- use evidence tiers;
- separate direct-supported candidates from distance rescue;
- avoid a single global softmax;
- keep explicit unresolved/abstention behavior.

However, it does not support continuing the current score/model as a strong new method. The
critical missing evidence is a stable gain over ABC on a held-out or task-matched benchmark.

Recommended next step:

```text
freeze v1 as diagnostic framework
→ implement v2 tiered candidate object
→ acquire/freeze STING-seq or other task-matched labels
→ rerun the gate on a genuinely held-out task
```

Do not claim calibrated posterior probability, high-confidence assignment, or superiority over ABC
from this sprint.

