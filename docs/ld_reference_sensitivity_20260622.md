# LD reference sensitivity pilot, 2026-06-22

This analysis compares the primary Broad/PolyFun UKBB LD results against the
frozen 1000 Genomes 30x EUR GRCh38 panel at the same 30 loci.  The 1000G panel
is a perturbation/sensitivity reference, not a replacement primary LD source.

## 1000G LD QC

- All matrices were generated as signed Pearson correlations in float64.
- 26/30 loci retained at least 95% of requested variants; 4/30 did not.
- 0/30 passed the complete raw LD gate.
- Every locus had at least one allele-frequency mismatch above 0.10.
- 29/30 had Z-LD inconsistency.
- No diagonal shrinkage or nearest-PSD repair was applied to 1000G.

SuSiE-RSS was still run at `lambda=0` for descriptive sensitivity.  Twenty-eight
loci converged; two reached 1,000 iterations without convergence.  Every output
remains labelled `sensitivity_only` regardless of convergence.

## Primary-vs-sensitivity differences

- Same top-PIP variant: 9/30 loci.
- Median PIP Spearman correlation: 0.320.
- PIP Spearman at least 0.8: 7/30 loci.
- Negative PIP Spearman: 5/30 loci.
- Median top-50 PIP Jaccard overlap: 0.156.
- Primary credible sets: 54; 1000G credible sets: 161.
- Median best credible-set Jaccard for a primary signal: 0.0104.
- Primary signals with best credible-set Jaccard at least 0.5: 23/54.

These results show substantial LD-reference sensitivity and support retaining
UKBB LD as primary for UKB-derived traits.  They do not establish a calibrated
stability cutoff; the metrics are descriptive until thresholds are frozen.

Gene-assignment stability is pending `rpfm infer` outputs.  The comparison
contract requires complete per-signal probability distributions, including
`UNASSIGNED`, from both references.  It reports total-variation distance,
Jensen-Shannon divergence, top-gene agreement, top-3 Jaccard, and change in
unassigned probability.  Only calls satisfying the future frozen stability
rule may enter the high-confidence call set.
