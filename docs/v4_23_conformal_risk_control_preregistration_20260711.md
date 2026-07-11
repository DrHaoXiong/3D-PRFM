# V4.23 pre-registration: conformal/risk-controlled selective assignment (Track A) and task-matched denominator rescue (Track B)

Date: 2026-07-11

Status: amended pre-registration (R1-R5 statistical-contract correction); frozen before any
formal V4.23 run is executed against real data. No formal V4.23 output existed when this
correction was made. This
document is the single source of truth for the decision rule that determines whether 3D-RPFM's
next manuscript is a **performance-increment method** (Track B succeeds) or a **validity-first
selective/set-valued assignment framework** (Track B is terminated per the rule in §5).

## 0. Why this document exists

Every prior sprint (V3.1 -> V3.3b, V4.14 -> V4.22) tested one estimand: *does gated 3D/contact
residual evidence beat a calibrated distance/ABC baseline in AUPRC or query-level ranking?* That
estimand is a **superiority claim**, and superiority claims need an effect size large enough to
clear a bootstrap CI at the available sample size. The repeated `UNDERPOWERED_FOR_PERFORMANCE_CLAIM`
and `NO_GO` outcomes documented in `docs/v3_2_foundation_and_future_rescue_report_20260629.md` are
not implementation failures; `contact_log1p` has a 2.95% nonzero rate and the primary
`direct_supported` stratum has ~127 positives, which puts the achievable AUPRC-delta CI width well
above the effect sizes observed (some of them negative: `delta_auprc = -0.0137` on
`selected_source_pairs`).

V4.23 changes the estimand, not the data. It asks a **validity** question instead of a
**superiority** question:

> Can 3D-RPFM emit set-valued gene assignments and abstention decisions with a *finite-sample,
> distribution-free guarantee* (marginal/Mondrian coverage, selective risk control), and -- only
> as a secondary question -- is that guaranteed output more *efficient* (smaller sets, less
> abstention) than the same guarantee applied to distance/ABC?

Formal validity is conditional, not "free": the score model must be frozen before calibration,
training/calibration/evaluation queries must be disjoint, calibration and evaluation queries must
be exchangeable within the claimed scope, and the assayed label object must be identical. Small
calibration sets can make a primary cell non-identifiable or yield no non-trivial risk-controlling
lambda. Efficiency is the part that additionally needs real signal and is exactly the part Track B
is trying to earn with new, task-matched data.

### 0.1 Frozen R1-R5 corrections

1. The V4.19 model remains frozen. V4.23 never calibrates on V4.19 development/training rows;
   previously unseen external queries are deterministically split at query level into calibration
   and evaluation roles. The V4.19 training-query fingerprint must match the score table.
2. The primary label object is `any_assayed_positive`: coverage means that the prediction set
   intersects the observed assayed-positive gene set. It is not all-causal-gene coverage. Only
   sources in the frozen complete-denominator registry, or future inputs carrying an explicit
   `candidate_denominator_complete=true` contract, may enter formal calibration/evaluation.
3. Missing same-stratum calibration produces `NOT_IDENTIFIABLE_MISSING_MONDRIAN_CALIBRATION`.
   Pooled calibration may support a separate marginal analysis but is never a Mondrian fallback.
4. LTT uses the frozen query-softmax top1-top2 probability-gap grid `0.00, 0.05, ..., 1.00`.
   Calibration values cannot define or change the grid.
5. Formal eligibility is separated from empirical diagnostics. Failure to reject an empirical
   coverage/risk violation is never called validation. Multiplicity is controlled over the frozen
   `3 data-source families x 2 efficiency endpoints x 4 primary strata = 24` claim family, and
   Track B exhaustion is derived only from the unique registered-source ledger.

## 1. Two parallel tracks, one shared instrument

- **Track A (this document, implemented as `rpfm.domain.v4_23`)**: build the conformal / selective
  risk-control evaluation instrument. It does not require new data; it runs on the existing
  V4.17/V4.19 frozen score tables. Track A's output is *always* usable: either as the yardstick
  that certifies Track B's efficiency claims, or, on its own, as the primary contribution of a
  validity-first manuscript.
- **Track B (data acquisition, tracked separately, not implemented as code in this sprint)**:
  acquire task-matched, variant-anchored, complete-denominator, blood/immune-context perturbation
  and QTL data (candidate sources enumerated in §6) and pass each new dataset through the *same*
  Track A instrument.

Because Track A is the measuring device for Track B, building it first is on the critical path for
both possible papers. No Track A code is discarded regardless of which branch below is taken.

## 2. Estimands (what V4.23 actually certifies)

### 2.1 Coverage guarantee (Mondrian split-conformal)

For a pre-registered stratum `s` (Mondrian group) and nominal target coverage `1 - alpha`, the
frozen V4.19 model scores external queries that are deterministically split, without labels, into
query-disjoint `D_cal(s)` and `D_eval(s)`:

```text
threshold(s) = -quantile_higher({-max_g p(g|q): g is an assayed positive},
                                ceil((n_cal(s)+1)*(1-alpha))/n_cal(s))
S(q) = {g in assayed candidates(q) : p(g|q) >= threshold(s)}
coverage event = [S(q) intersects the assayed-positive gene set]
```

Guarantee: `P(g*(q) in S(q)) >= 1 - alpha` for `q` drawn exchangeably with `D_cal(s)`. This is the
"least ambiguous set-valued classifier" (LAC) instance of split conformal (Sadinle et al. 2019),
generalized here to Mondrian groups so each pre-registered stratum gets its own calibration
threshold instead of one pooled threshold across strata with different base rates.

### 2.2 Selective risk control (Learn-then-Test / RCPS)

For the frozen confidence selector `c(q)` (query-softmax top1-top2 probability gap in `[0,1]`)
and nominal target selective risk `r`
("if I answer, how often am I wrong"), with risk-control failure budget `delta`:

```text
lambda_hat(s) = the most permissive lambda in Lambda={0.00,0.05,...,1.00} such that
  HB_pvalue(wrong_count(lambda), r, n_cal(lambda))
    <= delta / (3 sources * 4 strata * 2 methods * |Lambda|)
retain(q) = 1[c(q) >= lambda_hat(s)]
```

Guarantee: `P(risk(lambda_hat(s)) > r) <= delta`, using the Hoeffding-Bentkus combined p-value
(Bates et al. 2021, "Distribution-Free, Risk-Controlling Prediction Sets"; Angelopoulos et al.
2021, "Learn Then Test"). The frozen family budget controls the lambda search jointly over
registered sources, primary strata and required methods; see `_hoeffding_bentkus_pvalue` and
`select_risk_controlling_lambda` in
`rpfm/domain/v4_23/conformal_risk_control.py`.

### 2.3 Matched-guarantee efficiency (the only estimand that needs real signal)

At the *same* nominal coverage `1-alpha` (or risk `r`), calibrate the baseline method
(`M2_s0_score`, distance/ABC/promoter) and the primary method (`V419_query_score`, the
query-softmax residual object from V4.19, chosen deliberately over the pair-level `M3_residual_score`
so the certified object matches the object actually optimized for set/selective objectives) on the
same stratum, apply both to the same evaluation queries, and compare mean set size / abstention
fraction under a family-wise-corrected paired query bootstrap CI (see §4). Both methods must have
a valid, non-trivial LTT lambda for a selective-efficiency comparison.

`matched_guarantee_efficiency_pass(s)` requires:

- `|empirical_coverage_primary(s) - empirical_coverage_baseline(s)| <= matched_coverage_tolerance`;
- the family-wise-corrected `(1 - alpha_fw)` query-bootstrap CI for
  `relative_set_size_reduction` (coverage case) or `abstention_fraction` (risk case) excludes 0 in
  favor of the primary method;
- the stratum is in the pre-registered primary list (§3), not a post-hoc discovery.

## 3. Pre-registered primary strata (frozen; may not be edited after a run is executed)

Reused from V4.17-V4.22 to keep continuity with the frozen record:

```text
clean_external_eval
strict_heldout_eval
direct_supported_distal_ge_50kb
abc_missing_contact_covered
```

Any additional stratum computed by V4.23 (e.g. `contact_only_distal_ge_50kb`) is *exploratory* and
is reported but never counted toward a GO decision.

## 4. Multiplicity control (the termination rule needs this to be non-negotiable)

Two multiplicity budgets are fixed, not tuned per run:

1. **LTT family:** the total risk-control failure budget is divided over the fixed 3 registered
   source families, 4 primary strata, 2 required methods and 21 frozen lambda values.
2. **Efficiency family:** `alpha_per_test = 0.05 / (3 sources * 2 endpoints * 4 strata)`. A stratum
   can pass only on this 24-test-family-corrected CI. Exploratory strata cannot trigger a claim.

No manual re-running with a larger `family_wise_alpha`, a different stratum list, or a
different lambda grid after seeing a result is permitted without opening a new, separately dated
pre-registration document.

## 5. Termination rule (Track B -> Track A conversion)

This is the explicit, auditable trigger requested for "if Track B never produces an increment,
convert Track A into the paper."

Track B is considered **exhausted** once all of the following have been run once each through the
V4.23 instrument, on the pre-registered primary strata, with multiplicity control as in §4:

1. Morris et al. 2023 STING/beeSTING (GSE171452) reconstructed as a variant-anchored,
   complete-denominator pair table (§6.1);
2. at least one multi-context complete-denominator element screen distinct from the training
   source already in V4.17 (EngreitzLab CRISPR_comparison benchmark or the argschwind ENCODE4
   reanalysis, §6.2), used as an *independent* evaluation split, not for retraining the primary
   V4.19 model;
3. an eQTL Catalogue blood/immune fine-mapped credible-set bridge used to build a held-out,
   task-matched calibration/evaluation split for the Mondrian conformal and LTT procedures (§6.3).

**Decision:**

```text
IF formal_guarantee_eligible (coverage AND selective-risk contracts both pass; see §7)
   AND matched_guarantee_efficiency_pass is True for >=1 pre-registered primary stratum
   on >=1 of the exhausted Track B sources, under the frozen multiplicity budget in §4:
       -> "V4_23_TRACK_B_EFFICIENCY_CLAIM_CANDIDATE"
       -> proceed to a formal, separately pre-registered confirmatory sprint before any
          manuscript performance claim.

IF formal_guarantee_eligible is True for all exhausted Track B sources
   AND matched_guarantee_efficiency_pass is False in every pre-registered primary stratum
   across every exhausted Track B source:
       -> "V4_23_TRACK_B_TERMINATED_CONVERT_TO_TRACK_A_FRAMEWORK_PAPER"
       -> Track B is closed. The manuscript claim becomes the Track A contribution only:
          a distribution-free, finite-sample coverage- and selective-risk-controlled
          set-valued/abstention framework for post-fine-mapping regulatory-path assignment,
          evaluated (not superiority-claimed) against distance/ABC at matched guarantee level.

IF formal_guarantee_eligible is False for any required cell:
       -> "V4_23_GUARANTEE_VALIDITY_NOT_CONFIRMED_INVESTIGATE_IMPLEMENTATION"
       -> this is a bug/data-integrity signal, not a scientific result; must be fixed before
          either branch above can be reached.
```

Each registered source can write exactly one ledger entry, keyed by source id and input
fingerprint. Duplicate source runs invalidate exhaustion. The three-source checklist is aggregated
from ledger files; no CLI boolean can declare exhaustion. A local
`v4_23_track_b_ledger_entry.json` remains in each immutable run directory for provenance.

## 6. Track B candidate sources (pre-registered; roles frozen before acquisition)

These sources were already discovered and role-tagged by the existing `v4_2b` (eQTL/MPRA
selection) and `v4_6` (task-matched denominator discovery) modules; this section freezes which
role each plays in the V4.23 termination checklist and what additional data must be downloaded.

### 6.1 Variant-anchored primary target: Morris et al. 2023 STING/beeSTING (GSE171452)

- Role: **variant-to-gene truth bridge**, the only pre-registered source that is both
  variant-anchored (not element/region-anchored) and blood-lineage (erythroid/K562-related).
  Directly addresses the domain-shift gap identified in
  `docs/rpfm_v1_status_and_v2_problem_statement_20260625.md` (Sec. 6.4).
  Already flagged `usable_for_external: True` in `v4_6`'s pre-registered source list
  (`src/rpfm/domain/v4_6/task_matched_denominator_discovery.py`, `priority_rank=4`).
- What to download: the GEO series supplementary directory
  (`https://ftp.ncbi.nlm.nih.gov/geo/series/GSE171nnn/GSE171452/suppl/`) plus the RAW tar (manual
  rescue required per the existing `notes` field) to reconstruct a positive + assayed-non-hit pair
  table with an explicit tested-candidate denominator per variant/cCRE query.
- Constraint carried over unchanged from V1-V4: assayed non-hit only; unassayed/untested candidates
  must never be treated as negatives.

### 6.2 Multi-context complete-denominator element screens (independent evaluation, not retraining)

- **EngreitzLab `CRISPR_comparison` / ENCODE-rE2G benchmark**
  (`https://github.com/EngreitzLab/CRISPR_comparison`, GRCh38, K562 + 5 held-out cell types,
  `has_full_tested_denominator: True`, directly downloadable per `v4_6` `priority_rank=2`).
- **argschwind ENCODE4 distal-regulation CRISPR reanalysis**
  (`https://github.com/argschwind/ENCODE_CRISPR_data`, multi-context, GRCh38 liftover pipeline,
  `priority_rank=5`).
- Role: give V4.23 a genuinely out-of-domain (non-K562) evaluation split so the Mondrian coverage
  and selective-risk guarantees are checked under a real distribution shift, not just a random
  train/test split of the same K562 pool that trained V4.19.

### 6.3 Blood/immune eQTL bridge for domain-matched calibration

- **eQTL Catalogue** fine-mapped credible sets, filtered to blood/immune sample groups already
  implemented in `_blood_immune_mask` in `src/rpfm/domain/v4_2b/qtl_mpra_selection.py`
  (monocyte/macrophage/T cell/B cell/NK/neutrophil/PBMC/megakaryocyte/platelet/erythroid/K562).
  Manifest sources already pre-registered:
  `EQTL_TABIX_MANIFEST_URL` and `EQTL_IMPORTED_MANIFEST_URL` (GTEx-imported) in the same module.
- Role: build the calibration split used to (a) check that the Mondrian coverage guarantee
  transfers to a blood-context variant-to-gene silver-label set, and (b) serve as the
  domain-matched evaluation split referenced in the termination checklist item 3 (§5).
- **Guardrail (non-negotiable):** eQTL colocalization/fine-mapping labels are *silver labels*, not
  perturbation truth. They are used only for (i) conformal/LTT calibration and (ii) an efficiency
  *evaluation* split. They must never be used to train the primary V4.19 residual model, and the
  degree/depth/source-count-matched permutation nulls already implemented in
  `rpfm.domain.v4_17.calibration_controls.permutation_controls` must be re-run on any V4.23 result
  that uses this bridge, to rule out shared-annotation circularity with ABC/distance.

### 6.4 Explicitly excluded from the variant-to-gene truth role

- MPRA sources already ingested (`sat-mut MPRA` / `MPRAVarDB`, `v4_2b`/`v4_3`) give
  variant-to-element reporter activity but `has_target_gene_label: False`. They remain a
  variant-to-element evidence channel only and cannot independently populate a variant-to-gene
  calibration or evaluation split.

## 6.5 Empirical checks are diagnostics, not formal-validity proofs

The one-sided binomial fields are named `no_empirical_coverage_violation_detected` and
`no_empirical_risk_violation_detected`. A large p-value means only that this evaluation realization
did not detect a significant shortfall; it does not prove the formal guarantee. Formal eligibility
comes from the frozen-score lineage, disjoint split contract, same-stratum calibration,
complete method-by-stratum registry and conformal/LTT algorithms, and remains explicitly
conditional on exchangeability.

## 7. Implementation checklist mapped to this document

- `rpfm.domain.v4_23.conformal_risk_control.build_mondrian_conformal_sets` implements §2.1.
- `rpfm.domain.v4_23.conformal_risk_control.select_risk_controlling_lambda` and
  `_hoeffding_bentkus_pvalue` implement §2.2.
- `rpfm.domain.v4_23.conformal_risk_control.matched_guarantee_set_efficiency` and
  `matched_guarantee_selective_efficiency` implement §2.3 with the §4 multiplicity budget.
- `rpfm.domain.v4_23.conformal_risk_control.build_decision` implements the per-run verdict in §5
  (`formal_guarantee_eligible`, `matched_guarantee_efficiency_pass`, and the decision strings).
- `assign_v423_split_roles` and the V4.19 training-query fingerprint enforce the three-way split
  and score-lineage contract.
- `read_track_b_ledger` derives source exhaustion from unique registered ledger entries.
- `PRIMARY_STRATA` in the same module is frozen to the list in §3 and must not be edited without a
  new dated pre-registration document.

## 8. Claim boundary

- V4.23 does not retrain the V4.19 model and does not use held-out or external rows for model
  fitting, tuning, or threshold search outside the frozen calibration/evaluation split contract.
- A passing coverage or selective-risk *validity* check is a statement about the implementation,
  not about biology; it is expected to pass even when the underlying model is weak.
- A passing `matched_guarantee_efficiency_pass` is the only claim that supports "3D-RPFM's
  selective/set-valued output is more efficient than distance/ABC at the same guarantee level" for
  the pre-registered stratum and dataset it was computed on. It does not generalize to other
  strata, datasets, or targets without re-running under this same pre-registration.
- Under no circumstance does a V4.23 result support "3D-RPFM outputs a calibrated causal
  variant-gene-cell posterior" or "3D-RPFM's regulatory mechanism is confirmed"; both remain
  outside the claim boundary established since V1.
