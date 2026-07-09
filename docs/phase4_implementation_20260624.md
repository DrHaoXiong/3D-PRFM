# Phase 4 implementation record (2026-06-24)

## Frozen training inputs

- Labels: Fulco 2019 CRISPRi-FlowFISH Supplementary Table 3a.
- Positive: valid pair, significant, and expression fraction change below zero.
- Negative: valid assayed non-hit with at least 0.80 power to detect a 25% effect.
- Significant expression increases and underpowered non-hits are excluded, never relabeled.
- Gene IDs: versionless GENCODE v49 Ensembl IDs. HGNC previous/alias symbols resolve
  `H1FX` and `C19orf43`; all alias decisions and checksums are recorded.
- Regulatory features: Nasser 2021 K562-Roadmap decomposed contact, enhancer activity,
  promoter activity, distance, and contact coverage. ABC score is baseline-only.

The primary comparable-domain input contains 828 pairs across 171 assayed elements:
29 positive pairs and 799 assayed non-hits. The broader Fulco Table 6 sensitivity model is
retained separately and is not used for Gasperini comparison.

## Leakage controls and calibration status

- The gene-ranking model is L2 logistic regression with chromosome-blocked nested CV.
- Every assignability summary is generated from out-of-fold gene-ranking scores.
- Query assignability is defined by any successful assayed candidate being a hit; it does
  not depend on the predicted top candidate.
- Split assignments, fold fingerprints, OOF pair scores, and OOF assignability rows are
  persisted as Parquet artifacts.
- Only four chromosomes are available. Holding chromosome 12 for calibration leaves three
  development folds. The calibration set contains two assignable queries, below the
  preregistered 50-per-class threshold. Platt calibration and temperature estimation are
  therefore not identifiable. The continuous output remains experimental-domain
  assignment-confidence, not a calibrated biological probability.
- Experimental batch metadata are unavailable in the released Fulco table, so batch-held-out
  sensitivity is not evaluable.

## Sealed Gasperini external validation

Gasperini was not used for fitting, feature selection, regularization selection, or
calibration. The one-time external run used the official 664 positive enhancer-gene pairs
from Supplementary Table S2B and assayed top-two DHS pairs absent from that list as non-hits.
Nasser-domain overlap produced 23,126 evaluable pairs, 400 positives, and 2,098 targeted DHS
elements (29.5% of the complete assayed pair table).

| Metric | 3D-RPFM gene model | ABC |
|---|---:|---:|
| AUPRC | 0.1706 | 0.1771 |
| Log loss | 0.0814 | 0.1242 |

Grouped bootstrap differences (model minus ABC):

- AUPRC: -0.0065, 95% CI [-0.0314, 0.0156].
- Log loss: -0.0428, 95% CI [-0.0580, -0.0272].

The preregistered gain gate requires improvement in both metrics with confidence intervals
excluding zero. It failed because AUPRC did not improve. No performance-superiority claim is
permitted. Phase 5 may continue as a reproducible regulatory-path assignment pilot, with all
outputs and manuscript language carrying this limitation.
