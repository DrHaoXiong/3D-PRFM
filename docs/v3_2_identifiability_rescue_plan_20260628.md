# 3D-RPFM V3.2 Identifiability Rescue Sprint

Date: 2026-06-28

V3.2 is an identifiability audit, not a performance-claim evaluation. It starts
from the frozen V3.1 result `PARTIAL_GO_DIAGNOSTIC_ONLY` and asks whether a
formal contact/context residual evaluation is identifiable at all.

The primary architecture remains:

```text
s(v,g) = s0_cal(v,g) + G_query(v) * G_pair(v,g) * Δθ(v,g)
```

Model B `contact_context_primary` remains the only primary candidate. Models
A/C/D remain diagnostic/sensitivity artifacts and must not be promoted.

## Required gates

- contact/direct coverage: enough contact-supported positives, assayed
  non-hits, supported queries, and distal positives;
- label denominator: positives and assayed non-hits are explicit; missing or
  unassayed pairs are not negatives;
- orthogonality: primary residual features must not be reducible to
  distance/ABC/promoter and must have residual information after `s0_cal`;
- power/MDE: underpowered strata return `UNDERPOWERED`, not `NO_GO`;
- object hierarchy: ENCODE-rE2G tests element-gene residual behavior, GWAS pilot
  remains diagnostic unless a valid GWAS truth set is supplied.

## Default decision outputs

V3.2 supports:

```text
GO
PARTIAL_GO
NO_GO
UNDERPOWERED
COVERAGE_FAILED
OBJECT_MISMATCH
NOT_IDENTIFIABLE
```

If identifiability gates fail, formal Model B training/evaluation is skipped and
the allowed route is coverage/label rescue or framework fallback.

## Claim boundary

Allowed: identifiability, coverage, orthogonality, power, and falsifiable
benchmark diagnostics.

Forbidden: universal calibrated variant-gene posterior, global superiority over
distance/ABC, GWAS performance claim without a GWAS-level truth set, or
promotion of sensitivity models to primary.
