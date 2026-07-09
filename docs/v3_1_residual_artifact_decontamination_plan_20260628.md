# 3D-RPFM v3.1 Residual Artifact Decontamination Sprint

Date: 2026-06-28

Status: design report; not yet implemented as a training run.

## 1. Why v3.1 is needed

The current v3 residual model passed the mechanical integration checks:

- `final_score = baseline_score + direct_gate * residual_delta`;
- `direct_gate = 0` rows are exactly baseline-only;
- no suspicious v1/v2 score-path columns were detected in the GWAS integration table;
- an oracle direct residual spike-in is detectable by the Phase 4b-sanity metric stack.

Therefore the Phase 4b failure is unlikely to be a simple v1/v2 contamination or an evaluation stack that cannot detect signal. The stronger conclusion is narrower:

```text
The current residual artifact is not specific enough.
Observed residual shifts are comparable to artifact-only and matched/permutation null controls.
```

The most important warning sign is that the frozen residual artifact learned zero coefficients for the explicit 3D contact features:

```text
contact_log1p      0.0
pchic_score        0.0
hic_score          0.0
hichip_score       0.0
```

This does not prove that 3D/contact evidence is useless. It has several possible explanations:

- contact features may have low nonmissing or nonzero rate;
- contact features may be collinear with baseline distance/ABC;
- contact features may have no residual association after the baseline;
- scaling may be wrong;
- the gate may remove informative pairs before training;
- regularization may be too strong;
- ENCODE-rE2G labels may not be contact-sensitive enough;
- contact evidence cell types may mismatch the benchmark.

The next sprint must therefore diagnose contact/context residual informativeness before retraining constrained artifacts.

## 2. Core correction

v3.1 is not just “train the model again.” It is an artifact-decontamination sprint with three goals:

1. determine whether contact/PCHi-C/Hi-C/context features contain residual information beyond distance/ABC;
2. prevent coverage, assay quality, promoter degree, and source-count proxies from driving residual ranking;
3. determine whether any constrained residual model remains stronger than matched null controls.

The v3.1 target remains:

\[
s(v,g)=s_0^{cal}(v,g)+G_{query}(v)G_{pair}(v,g)\Delta_\theta(v,g)
\]

where:

- \(s_0^{cal}\) is a foldwise logit-calibrated baseline score;
- \(G_{query}\) controls whether a query has enough direct-evidence coverage to be fairly evaluated;
- \(G_{pair}\) controls whether a specific pair has direct evidence passing QC;
- \(\Delta_\theta\) is trained only on the policy-allowed residual features.

## 3. Step 0: feature residual informativeness audit

Before constrained model training, run a feature audit on the ENCODE-rE2G training/held-out denominator.

Required outputs:

```text
feature_nonmissing_rate.tsv
feature_nonzero_rate.tsv
feature_label_distribution.tsv
feature_residual_label_association.tsv
feature_collinearity_with_baseline.tsv
feature_collinearity_with_artifact_features.tsv
feature_fold_stability.tsv
feature_informativeness_report.md
feature_informativeness_decision.json
```

For each candidate residual feature, compute:

| Metric | Purpose |
|---|---|
| nonmissing rate | Whether the feature has enough coverage |
| nonzero rate | Whether the feature is mostly zero |
| positive vs non-hit distribution | Whether it separates labels |
| residual-label association after \(s_0^{cal}\) | Whether it adds information beyond baseline |
| per-chromosome stability | Whether signal exists outside isolated chromosomes |
| collinearity with ABC/distance | Whether baseline absorbs it |
| collinearity with coverage/degree | Whether it is artifact-prone |
| fold-specific coefficient sign | Whether direction is stable |

Recommended feature-audit gates:

```text
nonmissing_rate >= 0.05 for a feature to be trainable
nonzero_rate >= 0.01 for a feature to be trainable
same-sign residual association in >=60% chromosome folds
absolute correlation with artifact features <0.80 unless sensitivity-only
```

If contact/PCHi-C/Hi-C features have no residual association in this audit, constrained retraining is unlikely to rescue a 3D-contact-specific claim.

## 4. Baseline logit calibration

The previous residual formula used:

\[
P(y=1)=\sigma(s_0(v,g)+G(v,g)\theta^Tx_\Delta(v,g))
\]

This is only valid if \(s_0\) is already on logit scale. A raw ranking score should not be used directly as a logistic offset.

v3.1 must fit, inside each training fold:

\[
\operatorname{logit}P(y=1)=\beta_0+\beta_1s_0(v,g)
\]

and define:

\[
s_0^{cal}(v,g)=\hat{\beta}_0+\hat{\beta}_1s_0(v,g)
\]

Then residual training uses:

\[
P(y=1)=\sigma(s_0^{cal}(v,g)+G_{query}(v)G_{pair}(v,g)\theta^Tx_\Delta(v,g))
\]

Constraints:

- calibration is fit only inside the training fold;
- held-out data are never used to calibrate \(s_0\);
- final artifacts must store calibration coefficients and fold provenance;
- reports must compare residual improvement over \(s_0^{cal}\), not only over raw \(s_0\).

## 5. Two-level gate

The gate must not only ask whether a pair has direct evidence. It must also ask whether the query has enough direct-evidence coverage to compare candidates fairly.

### Pair eligibility gate

\[
G_{pair}(v,g)=1
\]

only if the candidate pair has reliable direct evidence passing QC.

### Query evaluability gate

\[
G_{query}(v)=1
\]

only if the query has a sufficiently complete direct-supported candidate universe.

Examples of query-level criteria:

```text
minimum number of direct-supported candidates >= 2
direct-supported candidate fraction >= predefined threshold
or enough direct-supported alternatives within the candidate set for fair ranking
```

The final gate is:

\[
G(v,g)=G_{query}(v)G_{pair}(v,g)
\]

This prevents the model from rewarding a single measured pair merely because all competing candidates are unmeasured.

Outputs required in GWAS integration:

```text
query_eligibility
pair_eligibility
direct_supported_candidate_count
direct_supported_candidate_fraction
query_gate_reason_codes
pair_gate_reason_codes
```

## 6. v3.1 model set

v3.1 should train four artifacts, not three.

### Model A: strict direct-only diagnostic

Allowed features:

```text
contact_log1p
pchic_score
hic_score
hichip_score
ccre_gene_link
enhancer_gene_link
contact_relative_rank
```

Role:

```text
Diagnostic strict test, not the paper primary model.
```

Purpose:

```text
Tests whether pure direct/contact/E2G features contain residual utility.
```

### Model B: contact-context primary candidate

Allowed features:

```text
contact_log1p
pchic_score
hic_score
hichip_score
ccre_gene_link
enhancer_gene_link
enhancer_activity_log1p
promoter_activity_log1p
contact_relative_rank
activity_relative_rank
```

Role:

```text
Primary v3.1 candidate.
```

Rationale:

```text
Enhancer-gene regulation is more plausibly driven by contact + activity + context than contact alone.
```

### Model C: source-meta sensitivity

Allowed features:

Model B plus:

```text
direct_evidence_source_count
evidence_agreement
```

Role:

```text
Sensitivity only; never primary.
```

Purpose:

```text
Tests whether source-meta features help or merely reintroduce assay-depth artifact.
```

### Model D: intercept-allowed sensitivity

Allowed features:

Model B, with residual intercept allowed.

Role:

```text
Sensitivity only.
```

Purpose:

```text
Tests whether the gain comes from G=1/direct-evidence-present prior rather than specific contact/context features.
```

Interpretation:

- If Model D is much stronger than Model B, the signal may support selective assignment of direct-evidence-supported candidates.
- It would not support a feature-specific 3D/contact/context mechanism claim.

## 7. Features forbidden from primary residual scoring

The following should not enter the primary residual score:

```text
coverage_score
assay_quality
mapping_confidence
context_compatibility
promoter_degree_percentile
evidence_conflict
direct_evidence_source_count   # sensitivity only
evidence_agreement             # sensitivity only
```

These may be used for:

- QC;
- gate pass/fail;
- abstention;
- diagnostics;
- sensitivity models.

They should not decide which gene wins in the primary residual score.

## 8. Training implementation plan

### Step 0: feature residual informativeness audit

Implement:

```text
rpfm v3-feature-audit
workflow/scripts/run_v3_feature_residual_informativeness_audit.py
```

Inputs:

```text
ENCODE-rE2G denominator
baseline score table
feature table
chromosome/group labels
artifact feature list
```

Outputs:

```text
feature_nonmissing_rate.tsv
feature_nonzero_rate.tsv
feature_label_distribution.tsv
feature_residual_label_association.tsv
feature_collinearity_with_baseline.tsv
feature_collinearity_with_artifact_features.tsv
feature_fold_stability.tsv
feature_informativeness_report.md
feature_informativeness_decision.json
```

### Step 1: implement `ResidualFeaturePolicy`

Artifact schema should include:

```json
{
  "model_type": "rpfm_v3_1_constrained_residual",
  "residual_feature_policy": "contact_context_primary_v1",
  "allowed_residual_features": [],
  "forbidden_residual_features": [],
  "baseline_calibration": "foldwise_logit_calibrated",
  "gate_level": ["query_eligibility", "pair_eligibility"],
  "residual_intercept_mode": "fixed_zero_or_sensitivity_allowed",
  "null_controls_required": true,
  "distance_matched_evaluation_required": true
}
```

### Step 2: train constrained residual artifacts

Implement:

```text
rpfm v3-train-constrained-residual
workflow/scripts/run_v3_constrained_residual_training.py
```

Train:

```text
strict_direct_only
contact_context_primary
contact_context_source_meta_sensitivity
contact_context_intercept_allowed_sensitivity
```

Outputs per model:

```text
model_artifact.json
training_metrics.parquet
heldout_metrics.parquet
coefficient_audit.tsv
baseline_calibration.tsv
query_gate_qc.tsv
feature_policy.json
provenance.json
```

### Step 3: held-out ENCODE-rE2G gate before GWAS

Do not go directly to GWAS after training.

First require constrained residual improvement on ENCODE-rE2G held-out:

```text
s0_cal + GΔθ > s0_cal
```

under:

- matched distance bins;
- ABC nonmissing/missing strata;
- candidate-count matched strata;
- promoter-degree matched strata;
- artifact/null controls.

If Model B cannot improve held-out ENCODE-rE2G over calibrated baseline and null controls, skip GWAS integration.

### Step 4: GWAS integration

Only artifacts passing Step 3 enter:

```text
rpfm v3-gwas-pilot
```

GWAS pair score output must add:

```text
query_eligibility
pair_eligibility
baseline_calibrated_score
residual_delta_raw
residual_delta_gated
residual_attribution
source_meta_present
artifact_feature_shadow_scores
```

### Step 5: Phase 4b and Phase 4b-sanity

Run:

```text
rpfm v3-phase4b
rpfm v3-phase4b-sanity
```

for each artifact.

Required comparisons:

| Comparison | Purpose |
|---|---|
| original v3 vs Model A | Whether original shift came from artifact features |
| Model A vs null | Whether pure direct/contact has real residual signal |
| Model B vs Model A | Whether activity/context adds information |
| Model C vs Model B | Whether source-meta reintroduces assay-depth artifact |
| Model D vs Model B | Whether direct-evidence-present prior dominates |

## 9. Revised GO / PARTIAL-GO / NO-GO criteria

### GO

All major conditions must hold:

```text
1. s0_cal + GΔθ improves over s0_cal, not merely over uncalibrated baseline.
2. Improvement survives distance/ABC/candidate-count/promoter-degree matched strata.
3. Top shifts are attributed mainly to contact/direct E2G/context activity.
4. Original residual shift is stronger than matched null controls.
5. >=3 biologically plausible residual-gain signals exist.
6. Model B has stable nonzero contact/context coefficients.
7. Model D is not the only successful model.
```

Recommended null score:

\[
Z_{null}=\frac{S_{observed}-\mu_{null}}{\sigma_{null}}
\]

where \(S\) can be:

- high-shift count;
- mean TV in direct-supported stratum;
- held-out AUPRC delta;
- log-loss delta;
- selective-risk delta.

### PARTIAL-GO

Allowed only for diagnostic/abstention framing if:

```text
direct-supported subset residual activity > background
matched null controls are weaker than observed
high-confidence abstention identifies more reliable subsets
top-gene improvement remains unstable
```

Permitted claim:

```text
abstention-aware / diagnostic framework
```

Not permitted:

```text
performance-increment method
```

### NO-GO

Stop performance-increment route if:

```text
Model B contact/context coefficients remain near zero;
Model B does not improve over s0_cal on held-out ENCODE-rE2G;
null controls are comparable or stronger;
Model D succeeds but Model B fails;
direct-supported-only gains are mostly candidate filtering;
top shifts remain coverage/degree/source-count driven.
```

## 10. Expected interpretation

Likely outcomes:

```text
Model A may be too strict and weak.
Model B is the biologically most plausible primary candidate.
Model C may reveal whether source-meta reintroduces artifact.
Model D tests whether direct evidence presence itself, not feature-specific biology, drives gains.
```

The decisive question is:

```text
After removing or quarantining coverage, assay quality, degree, and source-meta artifacts,
does contact-context residual evidence beat calibrated baseline and matched null controls?
```

If yes, 3D-RPFM v3.1 can proceed to a limited formal evaluation sprint.

If no, the performance-increment claim should stop, and the project should be reframed as a reproducible, LD-sensitive regulatory-path diagnostic framework.

