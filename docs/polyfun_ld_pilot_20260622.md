# Broad/PolyFun UKBB LD pilot, 2026-06-22

The 3D-RPFM canonical coordinate system remains GRCh38.  Thirty frozen loci
were matched to public Broad/PolyFun UKBB British-ancestry 3 Mb LD blocks in
their native GRCh37 coordinates.  All 30 matrix/manifest pairs were downloaded
by HTTPS without an AWS account.

## Data and build adaptation

- Matrix files: 30, total 30.287 GiB.
- Native manifest variants: 625,550.
- Strict one-to-one GRCh37 to GRCh38 passes: 625,018 (99.915%).
- Failed variants retain overlapping reason codes and are never repaired.
- Matrix rows and columns remain in source order until the ordered GWAS subset
  is extracted and oriented to normalized GRCh38 ALT dosage.

PolyFun manifests are ordered with `allele1` as the source reference allele.
For left-anchored indels, both alleles may match the reference prefix; the
adapter preserves the ordered manifest contract and must not infer REF from
allele length.

## Preregistered shrinkage

Only `R_lambda = (1-lambda)R + lambda I` is permitted.  The original matrix,
its PSD diagnostics, the complete lambda grid, and all post-shrinkage results
are retained.  Nearest-PSD projection and eigenvalue clipping are prohibited.

All 30 loci passed coverage plus post-shrinkage PSD and Z-LD preliminary QC:

- 11 loci selected `lambda <= 0.02`;
- 16 loci selected `0.02 < lambda <= 0.05`;
- 3 loci selected `lambda = 0.075`.

## SuSiE gates

SuSiE-RSS 0.14.2 was run with `L=10`, no residual-variance estimation, and the
selected lambda plus its frozen sensitivity range.  Twenty-nine loci passed
convergence, credible-set purity, retained alpha mass, and complete lambda
sensitivity reporting.

One locus, `GCST90002357:EUR_LDetect_b37_chr7:22507630-23471442`, converged but
returned no 95% credible set.  It therefore failed the purity gate and is
excluded from main results; it is not repaired or promoted by its nominal
genome-wide-significant anchor.

No numerical threshold for PIP-vs-lambda stability was invented during this
pilot.  Spearman correlation, maximum absolute PIP difference, and top-50
Jaccard overlap are emitted for preregistration before the definitive analysis.
