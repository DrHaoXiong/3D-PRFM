# Pan-UKBB EUR pilot preparation 2026-06-22

## Completed locally

- Frozen the EUR LDetect block file at commit
  `ac125e47bf7ff3e90be31f278a7b6a61daaba0dc` and verified SHA256
  `b6cb0a108b88bc56d4a4b19f3e5c5a4b75562e346d0e096d286c228d4d6a1561`.
- Scanned the four primary-QC, GRCh38-harmonized GWAS tables while retaining
  their normalized GRCh37 Pan-UKBB lookup keys.
- Found 2,505 signal-containing EUR blocks: 1,041 complete blocks passed the
  5,000-variant limit and 1,464 were explicitly excluded without truncation.
- Froze 30 non-duplicated blocks across 17 chromosomes with quotas 7/7/8/8
  for GCST90002316, GCST90002357, GCST90002388, and GCST90002402.
- Selected loci contain 2,219 to 4,880 variants (median 3,982.5), totaling
  115,507 request rows and an estimated 1,859,555,552 bytes of packed float64
  LD before any transfer compression.
- The independent plan validator passed with no failures. Thirty request files,
  the plan tables, LDetect source, and validation report are covered by a
  36-entry SHA256 manifest.

## Extractor verification

The separate `rpfm-panukbb-cloud` environment uses Hail 0.2.138 and Java 11.
A synthetic end-to-end test created a local upper-triangular Hail BlockMatrix,
an exact GRCh37 index, and an allele-frequency Hail Table. The production
extractor then generated the packed float64 matrix and ordered GRCh38 manifest;
coverage, symmetry, diagonal, PSD, allele-frequency, and Z-LD QC all passed.

The smoke test does not read any remote Pan-UKBB matrix part.

## External execution blocker

No AWS/GCP CLI, credential file, cloud credential environment variable, or
configured staging bucket was present when checked. Consequently no Pan-UKBB
matrix block has been downloaded and no cloud charge has been incurred.

Actual pilot extraction requires an AWS `us-east-1` execution identity and a
user-owned S3 staging prefix. Static credentials must not be placed in the
repository; an IAM EC2/Batch role is preferred. Expansion beyond these 30 loci
remains prohibited until all real-data QC reports pass and the user separately
authorizes expansion.

## Frozen paths

- Plan: `storage/interim/ld/panukbb_eur_pilot_20260621/`
- Plan validation:
  `storage/interim/qc_reports/panukbb_eur_pilot_plan_validation_20260621.json`
- Hail smoke validation:
  `storage/interim/qc_reports/panukbb_extractor_smoke_20260622.json`
- Plan checksums:
  `storage/checksums/panukbb_eur_pilot_plan_20260621.sha256`
