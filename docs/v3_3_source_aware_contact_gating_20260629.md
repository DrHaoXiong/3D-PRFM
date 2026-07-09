# 3D-RPFM V3.3 source-aware contact gating

V3.3 is a diagnostic gate before any performance-oriented V3.3 model work. It
addresses the V3.2/V3.2b finding that aggregating all contact evidence into one
`contact_log1p` feature can hide useful source-specific residual signal.

## Fixed gate design

Primary source selection is pre-registered at the assay/target group level:

- `assay_target:intact Hi-C|untargeted`
- `assay_target:in situ Hi-C|untargeted`
- `assay_target:ChIA-PET|RNAPII`

Individual resources can pass only as supporting diagnostics. They cannot be
promoted to primary unless the corresponding assay/target group passes.

Each source group is evaluated against the frozen baseline score with the same
offset-residual logic used in V3.2. A source group must satisfy:

- supported positives and explicit assayed non-hits above threshold;
- nonzero coverage above threshold;
- not fully collinear with distance, ABC, or promoter/TSS;
- positive residual association after baseline calibration;
- conditional AUPRC gain above the practical threshold and matched null;
- positive distance-bin-matched delta;
- log loss and Brier do not worsen.

## Current frozen result

Using `v3_2b_primary_contact_pair_scores.parquet`, the final run selected:

```text
assay_target:intact Hi-C|untargeted
```

Supporting individual resources:

```text
resource:ENCFF256ZMD
resource:ENCFF598CLH
```

The aggregate `ALL_PRIMARY` contact feature fails, as do in situ Hi-C and
RNAPII ChIA-PET under the current gate. Therefore V3.3 supports source-aware
gating, not broad contact aggregation.

## Interpretation boundary

This is not a method performance claim. It shows:

- source-aware contact selection can recover a contact feature that passes
  residual orthogonality;
- the selected source is narrower and currently triggers coverage/power limits
  when fed back into the V3.2 identifiability gate;
- the next step must decide whether to pursue a narrow stratum-specific
  source-aware model or keep the result as a diagnostic framework contribution.
