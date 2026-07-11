# R6 (Track B) implementation plan: task-matched denominator acquisition and frozen-model scoring

Date: 2026-07-11

Audience: an autonomous coding agent (Codex) executing R6 against the frozen R1-R5 V4.23 instrument
already on `main` (`src/rpfm/domain/v4_23/conformal_risk_control.py`,
`docs/v4_23_conformal_risk_control_preregistration_20260711.md`,
`docs/v4_23_r1_r5_completion_audit_20260711.md`).

This plan is prescriptive. Where it says MUST, deviating breaks the pre-registered contract and
invalidates the Track B ledger. Where it says SHOULD, follow it unless there is a recorded reason.

## 0. What R6 is and is not

R6 does **not** build a new evaluator, retrain any model, or change any V4.23 parameter. The V4.23
instrument is frozen. R6 produces, for each of the three **already-registered** Track B source ids,
a score table in the exact schema the frozen instrument consumes, then runs the unchanged
`rpfm v4-23-conformal-risk-control` once per source and lets the append-only ledger drive the
Section-5 termination decision.

The three registered source ids are frozen in code
(`REGISTERED_TRACK_B_SOURCES` in `conformal_risk_control.py`) and MUST be produced verbatim:

```text
sting_beesting_gse171452
independent_multicontext_element_screen
eqtl_catalogue_blood_immune_bridge
```

R6 is complete when each of these three has exactly one ledger entry written by a formal V4.23 run
over a frozen-model-scored, complete-denominator, GRCh38, held-out score table, and the resulting
`registered_source_checklist` reads `COMPLETED` for all three with no `DUPLICATE_INVALID`.

## 1. The binding output contract (read this before writing any code)

Each Track B source MUST ultimately be expressed as **new rows appended to the frozen V4.17 and
V4.19 score tables**, not as a parallel scoring path. Concretely, the frozen instrument
(`run_v4_23_conformal_risk_control`) reads:

- `<v417_output_dir>/v4_17_calibrated_score_table.parquet`
- `<v419_output_dir>/v4_19_score_table.parquet`
- `<v419_output_dir>/v4_19_model_artifact.json`

and then, in `run_v4_23_conformal_risk_control`, it:

1. recomputes the V4.19 model-training query fingerprint from the rows with
   `is_development_train == True` and requires it to equal
   `model_artifact["model_training_query_fingerprint"]`;
2. splits every row with `is_development_train == False` into query-exclusive `calibration` /
   `evaluation` roles without reading labels;
3. requires `candidate_denominator_complete == True` (or membership in
   `FROZEN_COMPLETE_DENOMINATOR_DATASETS`) for any calibration/evaluation query, otherwise that
   query is dropped as `NOT_IDENTIFIABLE`.

Two consequences that MUST be honored:

- **Do not touch development rows.** Track B rows MUST have `is_development_train = False`. Because
  the training fingerprint is computed only over development rows, appending held-out Track B rows
  leaves the fingerprint unchanged and the frozen-model check keeps passing. Never add a Track B
  query with `is_development_train = True`.
- **Do not retrain.** Track B `M2_s0_score`, `M3_residual_score`, `M3_residual_delta`, and
  `V419_query_score`/`V419_query_delta` MUST be produced by *applying the already-fitted frozen
  model artifacts* (V4.15/V4.17 baseline+residual and V4.19 query-softmax), not by fitting anything
  on Track B data.

### 1.1 Required columns of the appended V4.17-shaped score table

The union required by `rpfm.domain.v4_17.calibration_controls._read_scores`,
`rpfm.domain.v4_20.decomposition_gate.read_scores`, and
`rpfm.domain.v4_18.query_artifact_validation.build_strata` (which V4.23 imports) is:

```text
dataset_id                     # MUST equal the registered Track B source id for Track B rows
assay_context
leakage_role
query_id
gene_id
gene_symbol
pair_id
label_status                   # only "positive" or "assayed_nonhit"
label_value                    # 1 for positive, 0 for assayed_nonhit
distance_to_tss                # signed or abs; V4.23 uses abs
distance_bin
is_development_train           # MUST be False for all Track B rows
is_clean_external_eval         # see 1.3
is_strict_heldout_eval         # see 1.3
primary_direct_supported
contact_available
primary_re2g_available
nasser_hic_contact_available
encode_contact_available
abc_missing_contact_covered
abc_available
candidate_gene_count
source_count_primary_direct
candidate_denominator_complete # MUST be True for Track B rows (see Sec. 3 guardrail)
M2_s0_score                    # frozen V4.15/V4.17 baseline applied
M3_residual_score              # frozen gated residual applied
M3_residual_delta              # M3_residual_score - M2_s0_score; 0 where not primary_direct_supported
M2_calibrated_probability      # frozen V4.17 Platt applied
M3_calibrated_probability      # frozen V4.17 Platt applied
```

The appended V4.19-shaped table MUST additionally carry `V419_query_score` and `V419_query_delta`
plus a stable merge key (`row_id_v4_15` or `denominator_row_id`) that is unique and shared with the
V4.17-shaped table, so `read_scores` merges them with `validate="one_to_one"`.

### 1.2 Strata columns must be honestly populated

The four pre-registered primary strata are computed by `build_strata` from
`primary_direct_supported`, `distance_to_tss >= 50_000`, `is_strict_heldout_eval`,
`is_clean_external_eval`, and `abc_missing_contact_covered`. Track B rows MUST set these from real
evidence overlap (Sec. 2 step 4), never hard-coded to force a stratum to be non-empty.

### 1.3 Leakage-role assignment for Track B rows

- STING/beeSTING and the eQTL bridge: `leakage_role` MUST mark them as never-trained external
  (e.g. prefix `external_heldout_*`), and `is_strict_heldout_eval = True`,
  `is_clean_external_eval = True`.
- The independent multi-context element screen: MUST be a dataset/cell-type disjoint from every
  V4.19 development query. If any query overlaps a development query key
  (`dataset_id|assay_context|query_id`), it MUST be excluded, because the split-role exclusivity
  check in `assign_v423_split_roles` will otherwise hard-fail the whole run.

## 2. Shared library first (`rpfm.domain.v4_24.track_b`)

Before the per-source adapters, implement one shared package so all three sources are scored by the
identical frozen path. Suggested layout:

```text
src/rpfm/domain/v4_24/__init__.py
src/rpfm/domain/v4_24/frozen_scoring.py     # apply frozen artifacts; no fitting
src/rpfm/domain/v4_24/track_b_schema.py     # the Sec. 1.1 contract + validator
src/rpfm/domain/v4_24/denominator.py        # complete-denominator + candidate-universe helpers
tests/v4_24/...
```

### 2.1 `frozen_scoring.py`

Implement pure "apply" functions that reuse the existing artifacts, not the fitting code:

- `apply_frozen_v415_baseline(graph, v415_artifact) -> M2_s0_score`: replicate
  `rpfm.domain.v4_15.evaluation_scaffold.add_fixed_features` feature construction, then apply the
  stored `baseline_scaler_mean/scale`, `baseline_intercept`, `baseline_coefficients` (a linear
  `decision_function`). Do not call `LogisticRegression.fit`.
- `apply_frozen_v415_residual(graph, v415_artifact) -> (M3_residual_delta, M3_residual_score)`:
  apply the stored residual scaler + `residual_intercept`/`residual_coefficients` through the
  gated offset form in `rpfm.learning.offset.OffsetLogisticRegression.decision_function`
  (`offset + gate * (intercept + x @ coef)`), gated by `primary_direct_supported`. Assert the
  no-direct invariant: `M3_residual_delta == 0` wherever `primary_direct_supported == False`.
- `apply_frozen_v417_platt(scores, v417_calibration_artifact) -> M2/M3_calibrated_probability`:
  apply the stored Platt intercept/coef.
- `apply_frozen_v419_query_model(graph, v419_artifact) -> (V419_query_delta, V419_query_score)`:
  replicate `rpfm.domain.v4_19.query_objective_rescue.fit_query_models`' *scoring* path using
  stored `direct_residualizer_coefficients`, `direct_scaler_mean/scale`,
  `direct_model_intercept`, `direct_model_coefficients`, gated by `primary_direct_supported`.
  Assert the no-direct invariant on `V419_query_score` too.

`frozen_scoring.py` MUST expose `score_track_b_denominator(graph, artifacts) -> pd.DataFrame` that
returns the full Sec. 1.1 column set for a Track B augmented denominator graph, and MUST raise if
any artifact file is missing (fail closed — never silently fall back to distance-only).

### 2.2 `track_b_schema.py`

- `TRACK_B_SCORE_COLUMNS`: the frozen list from Sec. 1.1.
- `validate_track_b_score_table(df, source_id)`: hard-checks that (a) all columns present and typed,
  (b) `dataset_id == source_id` on every row, (c) `is_development_train` is all False, (d)
  `candidate_denominator_complete` is all True, (e) `label_status` in {positive, assayed_nonhit},
  (f) every query has >= 1 positive and >= 1 assayed_nonhit (so it is a usable Mondrian query), (g)
  `M3_residual_delta == 0` wherever not `primary_direct_supported`. Raise `ValueError` on any
  violation. This validator is the single gate every adapter output must pass before it can be
  appended and run.

### 2.3 `denominator.py`

- `assert_complete_denominator(graph)`: verify that for each `query_id` the candidate gene set is
  the *full tested* gene set (no unassayed genes silently treated as non-hits). The rule: a gene may
  be a row only if it was assayed for that query; `assayed_nonhit` means "assayed, no effect", never
  "not tested". Reuse the label-status discipline already enforced in
  `rpfm.domain.v4_13` / `rpfm.domain.v4_14`.
- `attach_direct_evidence(graph, evidence_roots)`: thin wrapper that reuses the existing evidence-
  overlap machinery — `attach_re2g_support` and `finalize_direct_flags` from
  `rpfm.domain.v4_14.direct_evidence_overlap`, and `attach_nasser_abc_contact` /
  `attach_encode_contact` from `rpfm.domain.v4_10.tapseq_specific_graph` (which v4_14 itself imports)
  — so contact / rE2G / ABC overlap and the derived `primary_direct_supported`,
  `abc_missing_contact_covered`, `source_count_primary_direct` columns are computed by the same code
  path as the K562 training data. Do not reimplement evidence overlap.

## 3. Non-negotiable guardrails (apply to every source)

1. **Assayed non-hit only.** Unassayed / untested candidate genes MUST NOT become negatives. This is
   the invariant carried since V1; `assert_complete_denominator` enforces it.
2. **Frozen-model-holdout only.** No fitting on Track B data. All scores from `frozen_scoring.py`.
3. **GRCh38 only.** Every source must be coordinate-harmonized to GRCh38 before evidence overlap;
   record liftover provenance. Reuse `rpfm.ingest.harmonize` / the existing liftover chain where a
   build conversion is needed.
4. **Silver-label non-circularity (eQTL bridge specifically).** eQTL colocalization/fine-mapping
   labels share information with functional annotations that feed ABC/distance. The eQTL bridge MUST
   be run through the degree/depth/source-count-matched permutation nulls already implemented in
   `rpfm.domain.v4_17.calibration_controls.permutation_controls` (or an equivalent recorded call),
   and the ledger entry for it MUST record that the permutation-null check was executed. If a
   matched-guarantee-efficiency signal appears only on the eQTL bridge and does not survive the
   matched null, it is not a claim candidate.
5. **Prior-exposure honesty.** Gasperini (`gasperini_2019_at_scale`) is already exposed and is in
   `FROZEN_COMPLETE_DENOMINATOR_DATASETS` as a *development/diagnostic* set; it MUST NOT be reused as
   the `independent_multicontext_element_screen` source. The independent screen MUST be a
   genuinely disjoint dataset/cell-type set (EngreitzLab held-out 5 cell types or the argschwind
   ENCODE4 reanalysis multi-context release).
6. **One run per source.** Each registered source id gets exactly one formal V4.23 run and one
   ledger entry. Re-running a source id writes a duplicate and sets `DUPLICATE_INVALID`, which
   invalidates exhaustion. If a source must be rebuilt, delete its stale ledger entry deliberately
   and record why.
7. **Exchangeability is recorded, not assumed.** For each source, emit a short distribution-shift
   diagnostic (candidate-count, distance, direct-support-rate distributions of Track B calibration
   vs evaluation queries) so the conditional nature of the coverage guarantee is auditable.

## 4. Per-source adapters

Each adapter lives in its own module, reuses the shared library, and emits a validated Track B score
table tagged with its registered id. Each MUST end by calling
`track_b_schema.validate_track_b_score_table(df, source_id)`.

### 4.1 `sting_beesting_gse171452` (highest priority: variant-anchored, blood lineage)

- Module: `src/rpfm/domain/v4_24/sources/sting_beesting.py`.
- Acquisition: GEO series `GSE171452` supplementary directory
  (`https://ftp.ncbi.nlm.nih.gov/geo/series/GSE171nnn/GSE171452/suppl/`) plus the RAW tar where the
  processed supplement does not expose a positive + assayed-non-hit pair table. Reuse the GEO
  supplement-parsing pattern already in `rpfm.domain.v4_8`/`v4_9` (TAP-seq reconstruction) and the
  STING scaffold in `rpfm.domain.sting` rather than writing a new downloader.
- Query unit: variant / cCRE region. Build the tested-gene denominator per query from the assayed
  genes; `positive` = significant regulatory effect, `assayed_nonhit` = assayed with no effect.
- Coordinate build: detect and liftover to GRCh38.
- Evidence + features: `attach_direct_evidence` then `frozen_scoring.score_track_b_denominator`.
- `is_strict_heldout_eval = True`, `is_clean_external_eval = True`, `is_development_train = False`,
  `candidate_denominator_complete = True`.

### 4.2 `independent_multicontext_element_screen` (independent, non-K562 out-of-domain)

- Module: `src/rpfm/domain/v4_24/sources/independent_multicontext_screen.py`.
- Source: EngreitzLab `CRISPR_comparison` / ENCODE-rE2G benchmark held-out 5 cell types
  (`https://github.com/EngreitzLab/CRISPR_comparison`, GRCh38, complete tested denominator) OR the
  argschwind ENCODE4 reanalysis (`https://github.com/argschwind/ENCODE_CRISPR_data`, multi-context).
  Pick one and record which; the other becomes a future sensitivity source.
- MUST exclude any query whose `dataset_id|assay_context|query_id` collides with a V4.19 development
  query (Sec. 1.3), otherwise the split-role exclusivity check hard-fails.
- Purpose in the family: provides the genuinely out-of-domain (non-K562) evaluation split so the
  coverage/selective-risk guarantees are checked under real distribution shift.

### 4.3 `eqtl_catalogue_blood_immune_bridge` (domain-matched calibration bridge; silver labels)

- Module: `src/rpfm/domain/v4_24/sources/eqtl_blood_bridge.py`.
- Source: eQTL Catalogue fine-mapped credible sets filtered to blood/immune sample groups. Reuse the
  already-implemented blood/immune filter `rpfm.domain.v4_2b.qtl_mpra_selection._blood_immune_mask`
  and the frozen credible-set logic in `rpfm.domain.v4_2c.qtl_freeze`; do not re-invent the
  manifest parsing.
- variant->gene positives from colocalized/fine-mapped credible sets; assayed_nonhit from genes
  tested in the same locus window that are not credible-set targets, subject to
  `assert_complete_denominator` (a locus is only usable if its candidate gene set is well defined).
- Silver-label handling: apply guardrail Sec. 3.4 (matched-null permutation must be run and
  recorded). This source's role is domain-matched calibration/evaluation, not perturbation truth.

## 5. Execution and verification sequence (what Codex runs)

For each `SOURCE_ID` in the three registered ids, in this order (STING first, eQTL last):

1. Build the adapter output and validate it:
   `df = build_<source>() ; validate_track_b_score_table(df, SOURCE_ID)`.
2. Append `df` to the frozen V4.17-shaped and V4.19-shaped tables, preserving all existing
   development rows byte-for-byte, into a **new** output directory
   (`.../v4_24_track_b_<SOURCE_ID>_<date>/`). Never overwrite the R1-R5 frozen dirs.
3. Run the unchanged instrument once:
   `rpfm v4-23-conformal-risk-control --v417-output-dir <appended_v417_dir> --v419-output-dir <appended_v419_dir> --track-b-source-id <SOURCE_ID> --output-dir <run_dir> --ledger-dir <shared_ledger_dir>`.
4. Confirm the run wrote exactly one ledger entry for `SOURCE_ID` and that
   `v4_23_split_contract_audit.json` shows `status = PASS`, zero query overlap, and zero
   incomplete-denominator calibration/evaluation queries.

After all three:

5. Run one final `rpfm v4-23-conformal-risk-control` (any registered source id already run is fine,
   or add a read-only ledger summary step) and read `registered_source_checklist`: it MUST be
   `COMPLETED` for all three with no `DUPLICATE_INVALID`, and `track_b_sources_exhausted` MUST be
   True.
6. Record the final `overall_decision`. Per the pre-registration Sec. 5 it will be exactly one of:
   - `V4_23_TRACK_B_EFFICIENCY_CLAIM_CANDIDATE` (>= 1 registered source shows a claim-qualified
     matched-guarantee-efficiency pass under the frozen Bonferroni budget) -> proceed to a separate,
     newly dated confirmatory pre-registration; do NOT claim performance in this sprint;
   - `V4_23_TRACK_B_TERMINATED_CONVERT_TO_TRACK_A_FRAMEWORK_PAPER` (validity holds everywhere, no
     efficiency increment anywhere) -> convert to the Track A framework paper;
   - `V4_23_GUARANTEE_VALIDITY_NOT_CONFIRMED_INVESTIGATE_IMPLEMENTATION` -> an implementation/data
     integrity bug, not a scientific result; fix before concluding.

## 6. Tests Codex MUST add (synthetic fixtures; no network in unit tests)

- `tests/v4_24/test_frozen_scoring.py`: applying the frozen artifacts to a copy of the training
  rows reproduces the stored `M2_s0_score` / `M3_residual_score` / `V419_query_score` within 1e-8
  (proves "apply" matches "fit-then-predict"); no-direct invariants hold.
- `tests/v4_24/test_track_b_schema.py`: the validator rejects development rows, incomplete
  denominators, unassayed-as-negative, missing columns, and wrong `dataset_id`.
- One synthetic adapter test per source: a tiny hand-built raw fixture -> adapter -> validated table
  -> appended -> `run_v4_23_conformal_risk_control(testing_mode=True)` completes and writes one
  ledger entry.
- `tests/v4_24/test_ledger_exhaustion.py`: three synthetic source runs produce
  `registered_source_checklist` all `COMPLETED` and `track_b_sources_exhausted == True`; a duplicate
  run flips the source to `DUPLICATE_INVALID` and exhaustion to False.

Run `pytest -q` and `ruff check .` and require both green before any commit, matching the R1-R5
verification bar (259 passed).

## 7. Definition of done

- Three adapters produce validated, GRCh38, complete-denominator, frozen-model-scored, held-out
  score tables tagged with the three registered source ids.
- Each has been run once through the unchanged V4.23 instrument, writing one ledger entry each.
- The ledger checklist is `COMPLETED x3`, exhaustion is True, and the final `overall_decision` is
  recorded with its claim boundary.
- No V4.23 parameter, primary stratum, label object, or lambda grid was changed.
- A short completion audit (mirroring `docs/v4_23_r1_r5_completion_audit_20260711.md`) records the
  per-source counts, the distribution-shift diagnostics, the eQTL matched-null result, and the final
  decision.

## 8. Ordering / milestones for Codex

1. Shared library (`v4_24.frozen_scoring`, `track_b_schema`, `denominator`) + their tests. This is
   on the critical path for all three sources; do it first and prove frozen-scoring reproducibility
   before touching any real data.
2. `sting_beesting_gse171452` adapter (variant-anchored, highest scientific value) + test + one
   real run + ledger entry.
3. `independent_multicontext_element_screen` adapter + test + run + ledger entry.
4. `eqtl_catalogue_blood_immune_bridge` adapter (with the matched-null guardrail) + test + run +
   ledger entry.
5. Final exhaustion check, decision recording, completion audit doc, PR.

Each milestone is independently committable and PR-able; do not batch all three sources into one
commit.
