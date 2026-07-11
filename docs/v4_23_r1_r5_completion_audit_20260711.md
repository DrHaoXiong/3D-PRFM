# V4.23 R1-R5 completion audit

Date: 2026-07-11

## Scope

This audit closes the five statistical-contract defects identified in the external review and the
subsequent code audit. It distinguishes implementation completion from a scientific performance
claim. The completed implementation is an evaluation instrument; the current frozen diagnostic
dataset is not a registered Track B claim source.

## R1 — certified score object and leakage-safe split

- Primary score: `V419_query_score`; pair-level `M3_residual_score` is not certified.
- V4.19 now records a SHA-256 fingerprint of every model-training query.
- V4.23 checks that fingerprint against the input score table.
- V4.19 development queries remain `model_train`; never-trained external queries are split,
  without labels, into query-exclusive `calibration` and `evaluation` roles.
- Mixed roles, query overlap, missing lineage, or held-out-label use are hard failures.

Frozen canary evidence:

```text
model_train queries: 3941
calibration queries: 4275
evaluation queries: 4239
query overlap: 0
calibration/evaluation labels used for fitting: false
```

## R2 — explicit label and denominator object

- Primary label object: `any_assayed_positive`.
- Coverage event: the prediction set intersects the observed assayed-positive gene set.
- This is not an all-positive, all-causal-gene, or calibrated GWAS causal-gene statement.
- Only `positive` and `assayed_nonhit` rows enter supervised calibration/evaluation.
- Complete denominator status must come from the frozen source registry or an explicit future
  `candidate_denominator_complete=true` field. Unknown sources fail closed.
- Missing same-stratum calibration produces an explicit `NOT_IDENTIFIABLE` cell; pooled
  calibration is not used as a Mondrian fallback.

Frozen canary incomplete-denominator calibration/evaluation query count: `0`.

## R3 — conformal and LTT semantics

- Query scores are converted to query-softmax probabilities.
- Split-conformal uses the finite-sample `higher` order-statistic threshold.
- Formal eligibility is conditional on the frozen split contract and exchangeability.
- Empirical violation tests are named `no_empirical_*_violation_detected`; non-rejection never
  creates a formal guarantee.
- LTT uses the frozen probability-gap grid `0.00, 0.05, ..., 1.00`.
- Hoeffding-Bentkus calculations use the integer error count, not a rounded floating risk.
- `NO_VALID_LAMBDA` is retained in the registry and means non-trivial selective risk control is
  not identifiable; it is not silently omitted and is not called an implementation bug.

## R4 — matched-guarantee efficiency and multiplicity

- Set-size and abstention are separate endpoints.
- Comparisons use the same calibration/evaluation queries for baseline and primary methods.
- The frozen efficiency family is `3 registered source families x 2 endpoints x 4 primary
  strata = 24` hypotheses.
- The per-hypothesis alpha is `0.05 / 24 = 0.0020833333333333333`.
- The LTT failure budget is divided over source family, primary stratum, required method, and the
  21 fixed lambdas.
- Exploratory strata and unregistered sources cannot trigger a claim candidate.
- Bootstrap resampling is paired at query level and vectorized; production runs use 5000
  replicates.

## R5 — frozen protocol and Track B ledger

- Primary strata and protocol parameters cannot be changed in a formal run without a new dated
  protocol.
- Each registered Track B source can write one source-id/input-fingerprint ledger entry.
- Duplicate source runs invalidate ledger exhaustion.
- Exhaustion is derived from the three registered ledger roles; the former manual CLI exhaustion
  flag is ignored and is no longer exposed by the CLI.
- The method-contract manifest hashes the implementation, workflow wrapper, amended
  pre-registration and V4.19 model artifact, together with the frozen parameter object.

## Verification

```text
ruff check .                         PASS
pytest -q                            259 passed
V4.23 focused tests                  24 passed
split-contract audit                 PASS
coverage registry                    8/8 expected cells present
risk registry                        8/8 expected cells present
```

Code archive:

```text
D:/3D_RPFM/storage/processed/code_archives/rpfm_v4_23_r1_r5_complete_final.tar.gz
```

## Frozen diagnostic result and claim boundary

Output directory:

```text
D:/3D_RPFM/storage/processed/v4_23_conformal_risk_control_20260711_r1_r5_complete
```

Decision:

```text
V4_23_SET_COVERAGE_ELIGIBLE_SELECTIVE_RISK_NOT_IDENTIFIABLE_TRACK_B_CONTINUES
```

- Formal set-coverage eligibility: `true`, conditional on exchangeability and the recorded label
  object.
- Formal non-trivial selective-risk eligibility across every required cell: `false`; two small
  strata have no valid LTT lambda under the frozen global budget.
- A set-efficiency signal exists diagnostically in one primary stratum, but the current source is
  not a registered Track B source.
- Claim-qualified efficiency pass: `false`.
- Performance claim allowed: `false`.

R1-R5 are therefore implemented and auditable. Track B remains scientifically incomplete until
the registered task-matched sources are reconstructed and run once each through this unchanged
instrument.
