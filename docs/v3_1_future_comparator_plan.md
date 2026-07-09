# 3D-RPFM v3.1 future strong-comparator and negative-control plan

Date: 2026-06-28

This is a planning note for future manuscript-level evaluation. It is not a
mandatory dependency for the current v3.1 residual artifact decontamination
sprint, and it must not be used to block or tune the current diagnostic run.

## Candidate comparators

Use these only where input compatibility, locus overlap, build harmonization,
and allele/provenance requirements can be audited.

- nearest gene
- inverse distance
- ABC
- PIP × ABC
- Open Targets L2G-style score
- cS2G, if input-compatible
- TGFM, if input-compatible
- cTWAS, if input-compatible

Missing comparator inputs should be reported as not evaluable. They should not
be imputed into artificial scores.

## Negative and artifact controls

Future formal evaluation should include:

- contact-permuted graph
- cell-type-permuted regulatory map
- degree-preserving permutation
- distance-bin-matched enhancer/gene swap
- source-meta-only artifact control

These controls are intended to distinguish true residual regulatory information
from distance, degree, assay-depth, source-count, or coverage artifacts.
