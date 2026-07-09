# 3D-RPFM V3.2b contact and label evidence rescue

Date: 2026-06-28

This sprint tries to rescue the V3.2 `COVERAGE_FAILED_NOT_IDENTIFIABLE`
decision by adding task-matched K562 contact evidence and auditing alternative
label denominators. It remains non-claiming: no model training, no tuning, and
no performance conclusion.

## Download policy

Automatic downloads are restricted to small official processed files under 10
MB. Large `.hic`, raw pairs, FASTQ, or matrix files are registered but not
downloaded without explicit future approval.

## Contact resources

Primary automatic resources:

- ENCODE K562 intact Hi-C loop BEDPE files from `ENCSR479XDG`;
- ENCODE K562 CTCF ChIA-PET loop BEDPE files from `ENCSR597AKG`, sensitivity
  only because CTCF is architectural rather than enhancer-promoter primary;
- ENCODE K562 H3K27ac ChIA-PET loop TSV files from `ENCSR000FDG`, download-only
  because they are hg19 and require liftover before attachment.

Local canary resource:

- Fulco / ABC example K562 Hi-C bedgraph files, treated as source-example
  canary evidence because coverage is narrow.

## Attachment rule

GRCh38 BEDPE loops are attached only when one loop anchor overlaps the candidate
element interval and the other overlaps the candidate gene promoter/TSS window.
The default promoter window is ±2 kb.

hg19 resources are not attached until liftover is implemented and audited.

## Outputs

- `v3_2b_external_contact_resource_manifest.tsv`
- `v3_2b_download_manifest.tsv`
- `v3_2b_rescued_contact_pair_scores.parquet`
- `v3_2b_rescued_contact_coverage_audit.tsv`
- `v3_2b_label_denominator_inventory.tsv`
- `v3_2b_contact_label_rescue_decision.json`

If rescued contact-supported positives and assayed non-hits remain below the
V3.2 gates, the next action is manual download/liftover or new label denominator
search, not model training.
