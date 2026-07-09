# Pan-UKBB EUR locus LD pilot

## Frozen scope

The pilot uses the public Pan-UKBB EUR dosage-based, covariate-adjusted signed
Pearson correlation BlockMatrix. The whole 14.1 TB matrix is never downloaded.
Extraction must run on an AWS worker in `us-east-1`; local WSL reads of matrix
parts are prohibited by configuration.

Thirty loci are selected from frozen EUR LDetect GRCh37 blocks. A block must:

- contain at least one primary-QC variant with `p <= 5e-8`;
- contain no more than 5,000 primary-QC, harmonization-passed GWAS variants;
- remain intact—variants are never removed by P value to meet the limit.

Quotas are seven loci each for GCST90002316 and GCST90002357, and eight each
for the UKB-only GCST90002388 and GCST90002402 analyses. Within each trait,
selection deterministically covers variant-count quantiles while preferring
different chromosomes and non-duplicated LDetect blocks.

## Request and output contracts

Each cloud request carries the original normalized GRCh37 Pan-UKBB lookup key
and the corresponding normalized GRCh38 GWAS representation. The extractor
matches exact GRCh37 REF/ALT keys, sorts by the Pan-UKBB matrix index, and emits:

- `ld.packed_upper.float64.npy`: `numpy.triu_indices` row-major packed values;
- `ld.variants.parquet`: strict zero-based matrix order and both genome builds;
- `ld.missing.parquet`: every requested key not present in the index or AF table;
- `ld.extract.json`: source URIs, checksums, coverage, and extraction diagnostics.

The matrix allele is normalized GRCh38 ALT dosage. Allele-order changes are
applied as `R_target = S R_pan S`; no PSD repair is allowed.

## QC gates

Downloaded bundles fail unless all of the following pass:

- exact request/manifest and GRCh38 coordinate/REF/ALT consistency;
- strictly increasing Pan-UKBB indices and unique normalized variant IDs;
- variant coverage at least 0.95;
- symmetry error at most `1e-8` and diagonal error at most `1e-6`;
- minimum eigenvalue at least `-1e-8`, with severe failure below `-1e-4`;
- no allele-frequency mismatch above 0.10;
- Z-LD outlier fraction at most 0.01.

The eigendecomposition is reused for rank, condition-number, and Z-LD
diagnostics. A failed matrix is reported and excluded, never repaired.

## Execution boundary

`prepare_panukbb_pilot.py` and all bundle tests run locally. The actual Hail
extractor is `extract_panukbb_locus.py` and must run on an AWS-local worker with
an IAM role that can read the public Pan-UKBB bucket and write to a user-owned
staging bucket. Cloud submission remains blocked until that execution identity,
staging bucket, and cost boundary are explicitly available.
