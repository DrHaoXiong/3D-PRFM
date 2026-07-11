# 3D-RPFM

3D-RPFM is a research implementation of signal-conditioned regulatory-path
probabilities. It preserves QC-conditioned SuSiE signal mass, assigns part of
that mass to candidate genes, and retains the remainder as `UNASSIGNED`.

The software does **not** claim a causal-mechanism posterior or a calibrated
real-data variant-gene-cell posterior.

## Current milestone

Implemented and testable:

- versioned table contracts;
- SuSiE alpha retained-mass QC and conditional renormalization;
- gene softmax with temperature, entropy, `UNASSIGNED`, and credible sets;
- continuous assignability probabilities and threshold-only call sets;
- safeguards for nested cross-fitting inputs;
- basic LD and baseline feasibility audits;
- run provenance and checksums;
- Parquet I/O through `pyarrow`;
- streaming summary-statistics QC with dataset-specific MAF/INFO handling;
- official `susieR` wrapper and modular Snakemake toy workflow;
- CLI entry points and a toy end-to-end inference test.
- schema-2.0 LD-to-SuSiE signal contracts for the frozen 30-locus pilot;
- 30-locus Nasser/Javierre/GENCODE path construction and mathematical toy inference;
- leakage-safe Fulco element-first training with auditable OOF lineage;
- a sealed Gasperini external validation run.
- v3 baseline-plus-gated-residual scoring, where distance/ABC/promoter features
  form a frozen baseline and direct regulatory evidence can only act as a gated
  residual increment.
- v4.23 query-exclusive Mondrian split-conformal coverage and Learn-then-Test
  selective risk control. Formal eligibility is conditional on a frozen model,
  disjoint calibration/evaluation queries, same-stratum representation and
  exchangeability; empirical non-rejection is not called validation. Its
  matched-guarantee-efficiency family is Bonferroni-corrected across the frozen
  source × endpoint × stratum registry and is the shared evaluation instrument
  for the task-matched denominator rescue tracked in
  `docs/v4_23_conformal_risk_control_preregistration_20260711.md`).

Phase 4b adds full-query reconstruction, a deterministic coverage gate, a
robust-scaled kNN domain gate, and leakage-safe OOF discrimination. The current
artifact is intentionally `diagnostic_only_not_identifiable`: too few complete
Fulco development queries supported discrimination, and the untouched TAP-seq
overlap did not establish an advantage over ABC. The software must therefore be
described as a reproducible path-assignment framework, not as calibrated or
performance-superior.

Unimplemented external steps fail explicitly; they never emit placeholder
scientific results.

## Package architecture

Scientific code is organized by responsibility rather than by CLI command:

```text
src/rpfm/
├── contracts/   # versioned schemas and Parquet boundaries
├── ingest/      # GWAS/regulatory ingestion and harmonization
├── loci/        # locus definitions and ordered variant universes
├── finemap/     # backend adapters and retained-alpha QC
├── paths/       # variant-element-gene-context candidate construction
├── learning/    # ranking, assignability, calibration, cross-fitting
├── inference/   # distributions, R/U probabilities, credible sets
├── qc/          # LD, allele, coverage, and signal QC
├── ld/          # packed signed-LD storage and Pan-UKBB interoperability
├── baselines/   # comparator registry and feasibility audit
├── benchmark/   # simulation, metrics, controls, toy benchmark
├── reporting/   # evidence tiers and claim-safe summaries
├── runtime/     # provenance, configuration, checksums, logging
└── cli/         # thin command-line adapter only
```

Dependency flow is one-way: data and backend modules feed inference; benchmark
and reporting consume inference. The CLI contains no statistical model logic.

## Development commands

From WSL/Linux:

```bash
PYTHONPATH=src python3 -m rpfm --help
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m rpfm benchmark --toy --output results/toy.json
```

Stage-1 summary-statistics QC is streamed into a QC-annotated GRCh37 Parquet
file without modifying the raw source:

```bash
rpfm qc-sumstats \
  --input /path/to/GCST90002388_buildGRCh37.tsv \
  --accession GCST90002388 \
  --output /path/to/interim/qc_grch37/GCST90002388.parquet \
  --report /path/to/interim/qc_reports/GCST90002388.stage1.json
```

Schema 1.1 retains source-declared REF/ALT when available. Harmonization then
requires reference matches on both builds, excludes multiple/unmapped chain
results, normalizes with bcftools, and excludes all duplicate target keys:

```bash
rpfm harmonize \
  --input /path/to/interim/qc_grch37/GCST90002388.stage1.parquet \
  --output /path/to/interim/harmonized/GCST90002388.grch38.parquet \
  --report /path/to/interim/qc_reports/GCST90002388.harmonize.json \
  --grch37-fasta /path/to/hg19.fa \
  --grch38-fasta /path/to/hg38.fa \
  --chain /path/to/hg19ToHg38.over.chain.gz
```

The 1000G 30x GRCh38 panel download and Phase 3 EUR (503 unrelated samples)
conversion scripts are under `workflow/scripts`. Every VCF is installed only
after its release-manifest MD5 passes. Locus LD bundles are audited with
allele-frequency alignment, explicit palindromic resolution, null-variant
Z-LD diagnostics, symmetry/diagonal checks, eigenspectrum and PSD gates.

After a QC run, `rpfm archive-code` creates a source tarball plus an external
manifest containing a SHA256 for the archive and every included source file.

The Pan-UKBB EUR pilot is documented in `docs/panukbb_ld_pilot.md`. Its Hail
extractor runs only on an AWS-local worker; local BlockMatrix reads are outside
the frozen workflow.

Create or update the reproducible WSL/Linux environment with Miniforge:

```bash
conda env create -f environment.yml
conda activate rpfm
python -m pip install --no-deps -e .
```

The checked-in `environment.resolved.yml` records the solved package versions,
while `conda-linux-64.lock.txt` is the exact Linux-64 package lock. Verify the
environment with:

```bash
conda activate rpfm
pytest -q
snakemake -s workflow/Snakefile -n --cores 1
```

The environment includes official `susieR`, Snakemake, PLINK2, bcftools,
bedtools, and the Python scientific stack. FINEMAP remains a separately
installed external binary.

## Scientific contract

For a QC-passed SuSiE signal, the implementation computes

```text
R_k(v,g) = alpha_qc(k,v) * a(v) * r(g|v)
U_k(v)   = alpha_qc(k,v) * (1-a(v))
```

and enforces total signal mass equal to one within `1e-12`. The original
alpha values, retained mass, and QC-renormalized alpha values are all retained
in outputs. See `docs/methodology.md` for definitions and claim boundaries.
