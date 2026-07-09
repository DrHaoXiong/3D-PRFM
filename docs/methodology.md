# 3D-RPFM v1.2 methodology contract

## Signal conditioning

For signal `k`, let `Q_k` be variants passing harmonization, allele, LD, and
fine-mapping QC. The retained mass is

`m_k = sum(alpha_original[k,v] for v in Q_k)`.

Signals below `min_retained_alpha_mass` are excluded. Otherwise
`alpha_qc[k,v] = alpha_original[k,v] / m_k` for `v in Q_k`. All downstream
probabilities are conditional on the QC-passed set. Original and retained
masses must remain visible in every result manifest.

## Assignment model

For candidate set `G(v)`:

`r(g|v) = softmax(score(v,g) / temperature)`.

The default candidate universe is the union of contact, PCHi-C, ABC-generated,
and TSS-window candidates. ABC may generate candidates and serve as a baseline,
but its composite score is not a feature of the decomposed primary model.

`a_v = P(A_v=1 | X_v)` is a calibrated assignability probability. It describes
whether the available evidence and candidate universe support a gene assignment;
it is not biological targetability. Continuous `a_v` is used in all probability
outputs. A frozen threshold is used only for call sets, precision-abstention,
and reason-code annotation.

Features derived from gene ranking (maximum score, top-score gap, entropy, or
top probability) must be generated out of fold. The assignability model rejects
training records not marked as out-of-fold.

## Outputs

`UNASSIGNED` is probability mass. Missing coverage, coding/splicing,
promoter-proximal status, low support, and no candidate gene are overlapping
metadata reason codes and must never be summed as probabilities.

Cell-context values are an exploratory support distribution conditional on a
variant-gene assignment. Triplet scores are not described as calibrated
real-data probabilities.

## Benchmark tiers

- Tier 1A: platelet and lymphocyte traits.
- Tier 1B: IBD.
- Tier 2: height.
- Tier 3: schizophrenia and diabetic retinopathy, demonstration only.

Pooled conclusions are reported separately for Tier 1A and Tier 1A+B.
Observed false-assignment rates are restricted to perturbation datasets with
assayed non-hit pairs. Trait analyses use explicitly named proxies.

