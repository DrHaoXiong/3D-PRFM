# 3D-RPFM Phase 4b domain-aware selective assignment

## Frozen decision

Phase 4b is frozen as `diagnostic_only_not_identifiable`. The model may be used to
produce reproducible diagnostic path assignments, but the current evidence does not
support claims of calibrated assignment probabilities, performance superiority,
cross-cell-type transfer, or formal high-confidence calls.

The frozen model SHA-256 is
`125335877de9071a85d9f9171fb6e78c152e519d26982cdfed04a6dce67f9133`.
The original freeze manifest remains immutable. Its amendment corrects the confirmatory
dataset metadata to `Schraivogel2020_TAPseq_K562`, with role
`independent_study_same_cell_type` and `cross_cell_type_validation=false`; it does not
change model parameters or thresholds.

## Training-domain audit

- Fulco reconstruction: 171 queries, 1,132 candidate pairs, 828 assayed pairs, and 304
  masked unassayed pairs. Masked pairs were never used as negatives.
- Ninety-three queries reached assay completeness >=0.80.
- Only 12 development queries met the discrimination eligibility contract (2 positive,
  10 negative). Discrimination and temperature estimation were therefore not
  identifiable; the discrimination component is neutral.
- Of 114,620 inference queries, 65,513 were weakly out of domain and 49,107 strongly out
  of domain; none were classified in domain.
- Of 300 signal components, 246 were unassessable, 41 strongly out of domain, and 13
  weakly out of domain.

The combined continuous confidence remains
`a_coverage * a_discrimination * a_domain`. The 0.80 threshold is used only for call-set
and precision-abstention annotations.

## Diagnostic and path-complexity results

Across 54 primary signals, probability mass was conserved with maximum error
`2.220446049250313e-16`.

- Median assigned mass, conditional gene ranking only: 1.000000.
- Median assigned mass, coverage-only gate: 0.271995.
- Median assigned mass, domain-only gate: 0.000433.
- Median assigned mass, legacy gate: 0.012595.
- Median assigned mass, combined Phase 4b gate: 0.000112.
- Removing distance-only candidates gave top-gene agreement 0.259 and median total
  variation distance 0.864. This sensitivity is diagnostic only.

## External validation

Gasperini remains previously exposed re-validation only. Its selective-vs-ABC AUPRC
difference had 95% CI `[-0.0220, 0.0143]`; the gain gate failed.

The untouched Schraivogel TAP-seq confirmation is K562, not HCT116, and is an independent
study in the same cell type rather than cross-cell-type validation. The Nasser-overlap
evaluation contained 286 pairs, 33 positives, 253 assayed non-hits, and 167 queries. Only
42 queries were multi-candidate, with 15 positives and 146 non-hits, below the frozen
minimum of 20 positives and 200 non-hits. The confirmation is therefore
`UNASSESSABLE_INSUFFICIENT_MULTI_CANDIDATE_OVERLAP`. Its selective-vs-ABC AUPRC difference
had 95% CI `[-0.0751, -0.0110]`.

PIP x ABC was not evaluable in either element-screen dataset because variant PIP was not
defined for those perturbation pairs.

## Phase 5 diagnostic rerun

The frozen Phase 4b model was applied without trait-specific fitting to Platelet and
Lymphocyte loci in a distinct output directory. Results include 30 assessed loci, 29
primary-inference-eligible loci, 54 primary signals, and 45 matched sensitivity signals.
Eighteen signals passed provisional LD-reference stability, but formal high-confidence
calls remain zero because the 1000G reference is sensitivity-only and not all loci passed
the minimum LD QC contract.

All 99 primary and sensitivity signal distributions passed the following audit:

- maximum mass-conservation error: `2.220446049250313e-16`;
- negative probability count: 0;
- non-finite probability count: 0;
- assignment-component product error: 0;
- component out-of-bounds count: 0.

The earlier Phase 5 output was not overwritten. Its run-summary SHA-256 remains
`42e4175e2c8950fd238a25672149db174476bd309746acc20cd218a46a5fad2e`, and its provenance
SHA-256 remains
`040795d3bdb2b13c02a92283ce961430e103796bd04d74d0135b9f211e8cb9a6`.

During finalization, the new Phase 4b model exposed a provenance compatibility error: the
artifact intentionally omitted the legacy top-level `training_unit` key. All scientific
tables had completed, but provenance writing failed and the run lock remained. Recovery
validated all required root tables, all 29 locus partitions, and the 54-signal summary
before writing provenance and removing the lock. Future runs derive the missing value from
the frozen Phase 4b element-first artifact contract and record that derivation explicitly.
