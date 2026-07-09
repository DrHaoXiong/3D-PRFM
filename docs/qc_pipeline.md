# Summary-statistics, harmonization, and LD QC

## Frozen public inputs

- GRCh37/hg19 FASTA: UCSC initial assembly, MD5
  `806c02398f5ac5da8ffd6da2d1d5d1a9`.
- GRCh38/hg38 FASTA: UCSC initial assembly, MD5
  `1c9dcaddfa41027f17cd8f7a82c7293b`.
- hg19 to hg38 chain: UCSC `hg19ToHg38.over.chain.gz`, MD5
  `35887f73fe5e2231656504d1f6430900`.
- LD panel: IGSR 1000G 30x phased SNV/INDEL/SV release directory
  `20220422_3202_phased_SNV_INDEL_SV` and `20220804_manifest.txt`.
- LD samples: the 503 unique EUR samples in
  `integrated_call_samples_v3.20130502.ALL.panel`. Related samples present in
  the 3202-sample VCF are not used for LD.

The machine-readable URLs and checksums are frozen in
`config/public_data_sources.yaml`.

## Hard gates

Stage 1 uses MAF >= 0.01 for all four traits and INFO >= 0.80 where INFO is
provided. INFO is never inferred for the meta-analysis files. The extended
GRCh37 MHC interval chr6:25,000,000-34,000,000 is retained in the annotated
Stage-1 table but excluded from the primary analysis set.

Harmonization requires all of the following:

1. Source REF/ALT parses and agrees with effect/other allele when the source
   provides a REF/ALT label.
2. REF matches the GRCh37 FASTA, allowing an explicit reverse-complement
   orientation.
3. The chain produces exactly one same-chromosome primary-assembly target
   mapping; cross-primary-chromosome, ALT, random, and other non-primary contig
   mappings are excluded with distinct reason codes.
4. REF matches the GRCh38 FASTA after strand transformation.
5. `bcftools norm` produces a left-aligned minimal biallelic representation.
6. The normalized target key is unique within the trait.

Failures receive overlapping reason codes and are never silently repaired.

LD QC uses normalized `chrom:pos:ref:alt` IDs. Effect sizes and frequencies are
reoriented to LD ALT dosage. Palindromic SNPs are retained only when the two
frequency-based orientations differ by at least 0.10 and the chosen alignment
has absolute frequency difference <= 0.10. The minimum variant overlap is
0.95. EUR monomorphic and low-frequency variants are removed at `MAF < 0.01`
before matrix construction, and the resulting coverage loss remains part of
the overlap diagnostic. LD matrices must meet symmetry, unit-diagonal and PSD thresholds; a
minimum eigenvalue below -1e-4 is explicitly severe. A pseudoinverse is used
only for null-variant Z-LD diagnostics and never as a repaired fine-mapping
matrix.

The v1 dense-matrix runner has a hard limit of 5,000 harmonized GWAS variants
per extraction locus. Larger loci receive
`locus_exceeds_dense_ld_variant_limit` and are excluded rather than truncated,
pruned, or silently split. This limit is recorded in the run report and may be
changed only as an explicit frozen configuration choice.

## Code archiving

After final QC, `rpfm archive-code` archives source, tests, configuration,
workflow code, environment locks and documentation. Caches and bytecode are
excluded. The external manifest records every file SHA256 and the final archive
SHA256 so the exact QC implementation can be reconstructed without a Git
repository.
