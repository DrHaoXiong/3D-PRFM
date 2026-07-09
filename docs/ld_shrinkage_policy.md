# Preregistered LD shrinkage policy

The canonical 3D-RPFM build remains GRCh38.  An LD source may use another
native build only when its ordered variant manifest is converted to GRCh38 by
strict one-to-one mapping and bidirectional reference-allele validation.

## Permitted transform

The only permitted LD regularization is diagonal shrinkage:

\[
R_{\lambda}=(1-\lambda)R+\lambda I.
\]

Nearest-PSD projection, eigenvalue clipping, and unreported matrix repair are
prohibited.  The unmodified matrix, its minimum eigenvalue, and its full QC
report are retained next to every shrunk result.

The frozen lambda grid is `0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05,
0.075, 0.10`.  The candidate value is the smallest grid value passing PSD and
Z-LD QC.  It is not releasable until SuSiE also converges, every reported
credible set passes the frozen purity threshold, retained alpha mass is at
least 0.95, and the lambda-sensitivity report is complete.

## Interpretation

| Lambda and QC state | Interpretation |
|---|---|
| `lambda <= 0.02`, all gates pass | Primary analysis |
| `0.02 < lambda <= 0.05`, all gates pass | Primary analysis with strong sensitivity |
| `0.05 < lambda <= 0.10`, all gates pass | Downgraded, cautious interpretation |
| `lambda > 0.10` or any gate fails | Excluded or sensitivity-only |

Selection and interpretation are performed per locus.  A high-confidence
variant-gene call must additionally be stable under the frozen 1000 Genomes
30x EUR GRCh38 sensitivity reference.
