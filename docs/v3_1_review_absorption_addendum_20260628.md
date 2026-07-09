# 3D-RPFM v3.1 review-derived evaluation and claim-boundary addendum

Date: 2026-06-28

This addendum absorbs still-useful guidance from older V2-era reviews into the
frozen v3.1 diagnostic reporting framework. It does not replace or duplicate
`v3_1_residual_artifact_decontamination_plan_20260628.md`, and it must not be
used to revert the project to the old V2 `tiered_direct` or tiered-softmax
primary architecture.

The v3.1 primary scoring object remains:

```text
s(v,g) = s0_cal(v,g) + G_query(v) * G_pair(v,g) * Δθ(v,g)
```

with foldwise baseline logit calibration, constrained residual feature
policies, a two-level query/pair gate, four artifacts A/B/C/D, ENCODE-rE2G
held-out gating, GWAS integration only after held-out eligibility, and Phase 4b
/ Phase 4b-sanity checks.

## Review insights retained for v3.1

1. The wall is not only ABC. Distance is the harder global ranking baseline.
   Any residual model that beats ABC but not a calibrated distance/ABC/TSS
   baseline has not established a strong method claim.

2. Global pooled AUPRC is not sufficient as the only primary gate for a
   per-query or per-locus assignment method. It can be dominated by proximal
   labels, query size imbalance, and easy distance-driven cases. v3.1 must also
   report per-query top1/top3/MRR, distance-bin-matched metrics, log-loss,
   Brier score, selective risk, and precision-at-coverage.

3. V2 log-loss suggested a possible calibration/selective-assignment axis, but
   this must be re-tested under v3.1 using calibrated baseline `s0_cal`,
   held-out data, and matched null controls. Log-loss improvement alone cannot
   be reinterpreted as ranking superiority.

4. STING/beeSTING is perturbation-based external support. It is not, by itself,
   a validation of GWAS signal-to-gene assignment unless a valid GWAS-level
   truth object is pre-specified.

5. ABC-overlap ties should be interpreted as lack of independent residual
   information unless v3.1 Model B beats `s0_cal` and matched null controls in
   pre-specified held-out tests.

6. Candidate reduction is a triage metric, not a ranking-performance metric.
   It may support workflow utility or selective assignment, but it cannot be
   counted as proof of better gene ranking.

7. UNASSIGNED / abstention, retained-alpha QC, LD-reference sensitivity,
   coverage diagnostics, and falsifiable benchmark scaffolding remain legitimate
   fallback contributions if the performance-increment route fails.

## Required claim boundary

v3.1 must not claim a universal calibrated variant-gene posterior.

v3.1 must not claim global superiority over distance/ABC unless the primary
Model B proves it under pre-registered held-out tests, distance-matched strata,
calibration/selective-risk checks, and null controls.

The strongest plausible positive claim is stratum-specific and/or selective:

```text
contact-context residual evidence improves calibrated/selective target
assignment in pre-specified direct-supported, distal, distance-matched, or
LD-stable strata.
```

If Model B fails or only sensitivity Models C/D succeed, the allowed claim must
be downgraded to diagnostic, selective-callability, or framework/resource
language.
