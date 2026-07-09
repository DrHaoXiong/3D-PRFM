# Phase 5 Platelet + Lymphocyte pilot — 2026-06-24

## Status

The frozen Phase 4 model was run end to end across the 30 prespecified blood-trait loci. The software execution is complete, but the result remains provisional: the 1000G reference failed the minimum LD QC gate and the frozen assignability model produced severe low-assignment mass outside its experimental training domain.

No formal high-confidence calls or superiority/calibration claims are permitted from this run.

## Inputs and frozen decisions

- Lymphocyte count: GCST90002316 (multi-cohort EUR) and GCST90002388 (UKB British).
- Platelet count: GCST90002357 (multi-cohort EUR) and GCST90002402 (UKB British).
- Primary LD/fine-mapping: Broad/PolyFun UKBB British, schema 2.0 signal contract.
- Sensitivity LD/fine-mapping: 1000G 30x GRCh38 EUR, retained as `sensitivity_only` because locus-level LD QC failed.
- Path graph: the frozen 30-locus Phase 2 build.
- Model: the frozen Phase 4 Fulco/Nasser K562 L2 element-first artifact; no trait-level fitting, calibration, or threshold tuning.
- Assignment threshold 0.80 is used only for call-set annotation. Continuous assignment confidence is used in probability calculations.

## Completion counts

- Frozen loci assessed: 30.
- Loci with at least one signal passing the primary signal contract: 29.
- Excluded locus: `GCST90002357:EUR_LDetect_b37_chr7:22507630-23471442` (`NO_SIGNAL_PASSED_SIGNAL_CONTRACT_QC`).
- Primary signals inferred: 54.
- Primary–1000G one-to-one component matches: 45.
- Provisional stability passes: 22/45.
- Formal high-confidence calls: 0.
- Variant–gene probability rows: 24,339,846.
- Variant-level UNASSIGNED rows: 376,415.

All signal distributions passed the production inference mass-conservation check at tolerance `1e-12`.

## Assignment-domain diagnostic

Median assigned probability by accession was:

| Accession | Trait | Median | 10th–90th percentile |
|---|---|---:|---:|
| GCST90002316 | Lymphocyte | 0.00356 | 0.00033–0.03464 |
| GCST90002357 | Platelet | 0.02443 | 0.00524–0.16400 |
| GCST90002388 | Lymphocyte | 0.00784 | 0.00088–0.08160 |
| GCST90002402 | Platelet | 0.01140 | 0.00024–0.03746 |

These values imply that most probability mass is assigned to `UNASSIGNED`. This is not interpreted as biological evidence that the loci lack regulatory targets. It is an experimental-domain warning: the Phase 4 assignability model was not probability-calibrated and the Phase 5 candidate/path summaries are outside the small Fulco K562 query domain.

The next model step must be a frozen-feature domain audit (training OOF versus trait inference for max score, score gap, entropy, candidate count, coverage, missingness, and assay quality). Any model revision must return to Phase 4 and be pre-registered; it must not be tuned against blood-trait biology.

## LD-reference stability

| Accession | Matched signals | Provisional pass | Median TV | High-confidence eligible |
|---|---:|---:|---:|---:|
| GCST90002316 | 10 | 7 | 0.00069 | 0 |
| GCST90002357 | 7 | 4 | 0.00386 | 0 |
| GCST90002388 | 15 | 9 | 0.00181 | 0 |
| GCST90002402 | 13 | 2 | 0.01111 | 0 |

Small TV values are partly driven by the shared, very large `UNASSIGNED` mass and therefore cannot be presented as strong biological robustness. The full TV, Jensen–Shannon, top-gene, top-3, and UNASSIGNED-delta fields are retained in the stability table.

## Baselines and context diagnostics

The overlap-comparable nearest, distance, ABC, PIP×ABC, and PIP×ABC×activity baselines were evaluable for all 54 primary signals. They are probability-normalized outputs only; trait-level performance is not claimed until curated Grade A/B labels are joined.

Depth-matched permutation used 500 replicates. Cell-support versus assay-depth Spearman correlations were 0.015, 0.411, -0.056, and 0.061 for GCST90002316, GCST90002357, GCST90002388, and GCST90002402 respectively; all depth-matched permutation p-values exceeded 0.05.

One HGNC annotation conflict was explicitly recorded for `ENSG00000197302` (`KRABD5` versus `KRBOX5`). The Ensembl gene key remains valid; HGNC is left unresolved rather than selected silently.

## Output contract

The run is stored under `D:/3D_RPFM/storage/processed/pilot/phase5_blood_traits_20260624`.

Key outputs:

- `run_summary.json` and `provenance.json`
- `locus_eligibility.parquet`
- `signal_diagnostics.parquet`
- `signal_gene_probabilities.parquet`
- `gene_credible_sets.parquet`
- `baseline_gene_probabilities.parquet`
- `ld_reference_stability.parquet`
- `cell_support.parquet`
- `context_assay_depth.parquet` and `cell_depth_diagnostics.parquet`
- `gene_annotations.parquet` and `gene_annotation_conflicts.parquet`
- `loci/*/variant_gene.parquet` and `loci/*/unassigned.parquet`

The production entry point is `rpfm benchmark --blood-pilot`; the two workflow scripts remain thin HPC-friendly wrappers around the same Python implementation.

## Verification

- Ruff: passed.
- Pytest: 67 passed.
- New tests cover the frozen Phase 2→Phase 4 feature adapter, continuous assignment confidence, and one-to-one alpha-cosine component matching.
