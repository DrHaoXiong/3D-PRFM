

### 1. Project goal

3D-RPFM aims to combine GWAS fine-mapping signals with 3D regulatory evidence to assign signal-level probability mass from variants to candidate genes and regulatory paths.

The intended output is deliberately named:

```text
signal-conditioned regulatory-path probability
```

It is **not** intended to be a full Bayesian posterior and should not be described as a calibrated real-world causal variant-gene-cell posterior unless the required calibration and validation evidence exists.

The current v1 framework uses:

- GWAS summary statistics;
- signed LD matrices;
- SuSiE-RSS fine-mapping;
- retained SuSiE component alpha mass after variant QC;
- variant-element-gene-context path graphs;
- Nasser ABC decomposed evidence;
- Javierre PCHi-C;
- GENCODE gene annotation;
- Fulco CRISPRi-FlowFISH labels for training;
- Gasperini CRISPR screen for external validation;
- platelet and lymphocyte GWAS loci as an initial blood-trait pilot.

### 2. Current v1 mathematical object

For each SuSiE signal `k`, v1 computes QC-renormalized component alpha:

```text
alpha_qc[k, v] = alpha_original[k, v] / retained_alpha_mass[k]
```

where the retained mass is computed only over QC-passed variants.

For each variant `v`, the model defines a candidate gene distribution:

```text
r(g | v) = softmax(score(v, g) / temperature)
```

and an assignment-confidence score:

```text
a_v = P(A_v = 1 | X_v)
```

In v1, `a_v` is meant to represent whether the available evidence and candidate universe support a gene assignment. It is not supposed to mean “the variant truly has a 3D regulatory mechanism.”

The final signal-level output is:

```text
R_k(v, g) = alpha_qc[k, v] * a_v * r(g | v)
U_k(v)    = alpha_qc[k, v] * (1 - a_v)
```

with:

```text
sum_{v,g} R_k(v,g) + sum_v U_k(v) = 1
```

`UNASSIGNED` is treated as probability mass. Missingness, low coverage, promoter-proximal status, coding/splicing status, low support, and missing candidate genes are overlapping reason codes and are not separate probability components.

Cell-context support is computed only after gene assignment and should be treated as exploratory support, not as a calibrated triplet posterior.

### 3. Current software status

The v1 software framework is already implemented and reproducible. It includes:

- schema-versioned Parquet contracts;
- LD-to-SuSiE schema 2.0 signal contracts;
- separation of SuSiE component alpha and marginal PIP;
- retained-alpha-mass QC;
- diagonal LD shrinkage only, not arbitrary nearest-PSD repair;
- LD-reference sensitivity reporting;
- build-independent LD adapter;
- variant-element-gene-context path construction;
- toy and production inference using the same mathematical implementation;
- mass-conservation property tests;
- Fulco element-first training;
- Gasperini external validation;
- Phase 4b domain-aware selective assignment diagnostics;
- platelet and lymphocyte pilot outputs;
- failure-attribution audit.

The probability equations are implemented correctly. The production audit found maximum mass-conservation error around:

```text
2.22e-16
```

with no negative or non-finite probabilities.

### 4. Key empirical findings

#### 4.1 Fine-mapping / LD layer

The primary Broad/PolyFun UKBB LD and SuSiE layer is not the dominant failure point.

Observed pilot diagnostics:

- 30 frozen loci assessed;
- 29/30 primary loci passed;
- 54 primary passing SuSiE signals;
- SuSiE convergence rate approximately 1.0;
- median CS purity around 0.919;
- retained alpha mass approximately 1.0 for passing signals;
- lambda stability was strong:
  - alpha cosine median approximately 0.999997;
  - PIP Spearman median approximately 0.997306;
  - top-50 Jaccard median approximately 0.961;
  - CS Jaccard median approximately 1.0.

However, the 1000G 30x GRCh38 EUR sensitivity LD reference failed the current LD QC:

- 28/30 loci converged;
- 0/30 passed LD QC;
- common failures included allele-frequency mismatch, Z-LD inconsistency, and insufficient overlap.

This prevents formal cross-reference high-confidence calls but does not explain the main assignment collapse.

#### 4.2 Gene ranking

Conditional gene ranking can produce concentrated rankings, but current evidence does not prove incremental value over ABC.

Observed diagnostics:

- median conditional entropy approximately 1.94;
- median top-gene probability approximately 0.40;
- median top-3 cumulative probability approximately 0.75.

Gasperini validation did not establish superiority over ABC:

- 3D-RPFM gene model AUPRC around 0.1706;
- ABC AUPRC around 0.1771;
- AUPRC difference CI crossed zero;
- log loss improved, but the pre-registered gain gate required improvement in both AUPRC and log loss.

#### 4.3 Assignment confidence collapse

The Phase 4b gate collapsed most mass into `UNASSIGNED`.

Median assigned mass under different gates:

| Gate | Median assigned mass |
|---|---:|
| Conditional gene ranking only, `a=1` | 1.000000 |
| Coverage only | 0.271995 |
| Domain only | 0.000433 |
| Legacy gate | 0.012595 |
| Combined Phase 4b gate | 0.000112 |

The dominant issue is severe domain shift: K562 perturbation training labels do not identify assignment confidence for blood-trait GWAS inference queries.

#### 4.4 Candidate universe explosion

The current candidate set is:

```text
G(v) = G_contact ∪ G_PCHiC ∪ G_ABC ∪ G_±1Mb
```

This creates a single global softmax over heterogeneous evidence tiers.

Failure-attribution diagnostics:

- Fulco candidate-count p95/p99: about 10/13;
- 100% of inference variants exceeded the Fulco p99 candidate count;
- full vs supported-only top-gene agreement: about 0.259;
- median total-variation distance between full and supported-only distributions: about 0.864;
- 42/54 signals had supported-only TV distance > 0.5.

This suggests distance-only rescue, promoter-proximal rescue, and directly supported 3D/ABC candidates should not compete in one global softmax denominator.

#### 4.5 Training-label identifiability

Current perturbation labels support **element-gene supervision**, not full **variant-gene assignability**.

Fulco reconstructed training domain:

- 171 queries;
- 1,132 candidate pairs;
- 828 assayed pairs;
- 29 positives;
- 799 assayed non-hits;
- 304 masked/unassayed pairs;
- only 12 development queries met the frozen discrimination eligibility contract.

Gasperini is useful for element-gene re-validation but has already been exposed and should not be reused as an untouched confirmatory dataset.

The current labels do not identify:

- variant-to-element effects;
- query-level complete candidate-gene truth;
- calibrated assignment probability;
- calibrated `UNASSIGNED` probability;
- cross-context transfer from K562 to blood traits.

### 5. Current interpretation

The current failure is **not** primarily due to:

- a code bug in the probability formula;
- failure of mass conservation;
- primary Broad/PolyFun SuSiE/LD;
- alpha/PIP mixing;
- retained alpha mass semantics.

The current failure is primarily due to:

1. the target v1 probability object being only weakly identifiable from available element-gene labels;
2. severe K562-to-blood-trait domain shift;
3. candidate-universe explosion from putting distance-only and directly supported candidates into one global softmax;
4. an overly strong multiplicative gate:

```text
a_v = a_coverage * a_discrimination * a_domain
```

where the components are not all identifiable or jointly calibrated;

5. lack of demonstrated improvement over ABC or PIP×ABC.

### 6. Important constraints

Please follow these constraints in your analysis:

1. Do not claim the v1 output is a calibrated causal posterior.
2. Do not interpret `UNASSIGNED` as a biological probability of no target gene.
3. Do not solve the issue by tuning the 0.80 threshold; the threshold is only for call sets.
4. Do not propose arbitrary nearest-PSD LD repair; only diagonal shrinkage is allowed if LD repair is needed.
5. ABC must remain a primary baseline.
6. Gasperini cannot be treated as an untouched confirmatory dataset anymore.
7. Trait-level false-assignment rates are only proxies unless curated trait-gene labels are complete.
8. Cell-context support is exploratory unless task-matched calibration data exists.
9. A v2 method-paper claim requires external evidence that improves over ABC in both AUPRC and log loss with grouped-bootstrap confidence intervals excluding zero.

### 7. Main question

Given the above, how should 3D-RPFM v2 be redesigned so that it becomes statistically identifiable and potentially publishable as a methodology paper?

Please address all of the following.

#### A. Mathematical object / estimand

What should v2 estimate?

Options may include, but are not limited to:

- tier-aware conditional gene ranking;
- selective assignment / abstention;
- unresolved mass;
- evidence-tier-specific path support;
- a hierarchical candidate model;
- a calibrated assignment probability only if justified by data.

Should v2 abandon the direct interpretation of:

```text
R_k(v,g) = alpha_qc[k,v] * a_v * r(g|v)
```

as a calibrated assignment probability until new labels are obtained?

#### B. Candidate universe

How should the candidate set be redesigned?

Should the model separate:

- direct 3D/ABC/cCRE-supported candidates;
- promoter/TSS rescue candidates;
- distance-only rescue candidates;
- unsupported or out-of-domain candidates?

Should these tiers have separate softmax distributions rather than sharing one global denominator?

#### C. Label strategy

What new labels are required to identify the v2 object?

Please identify concrete types of datasets that could help, such as:

- multi-context CRISPRi/CRISPRa enhancer-gene screens;
- Perturb-seq / TAP-seq with target-gene panels;
- MPRA with gene-expression readout;
- variant-overlapping perturbation data;
- blood/immune-cell perturbation data;
- eQTL fine-mapping, colocalization, or allele-specific expression benchmarks;
- complete-query candidate-gene assays with assayed non-hits.

For each proposed label source, explain:

- what mathematical object it can identify;
- what it cannot identify;
- whether it supports ranking, abstention, calibration, or only sanity checking;
- whether it can serve as untouched validation.

If you have web access, please search for relevant public datasets and provide citations or links. If you cannot search, clearly label dataset suggestions as hypotheses.

#### D. Model redesign

Propose a v2 model architecture that avoids the current identifiability failure.

In particular, address whether to:

- separate gene ranking from abstention;
- report coverage, domain support, candidate ambiguity, and assay quality as separate diagnostics;
- avoid multiplying all gate components into a single probability;
- use a hierarchical or tiered model;
- keep `UNASSIGNED` as abstention/unresolved score rather than calibrated probability;
- retain SuSiE alpha conditioning while weakening downstream probability claims.

#### E. Benchmark and claims

Design a benchmark protocol that is fair and publishable.

It should specify:

- mandatory baselines: nearest, distance, ABC, PIP×ABC where applicable;
- overlap-mandatory strong comparators: L2G, PIP×L2G, cS2G, TGFM, cTWAS where inputs overlap;
- how to handle PIP×ABC when perturbation data have no variant PIP;
- how to evaluate ranking vs abstention separately;
- how to use grouped bootstrap;
- what success criteria would justify a method-paper claim;
- what claims must be forbidden if those criteria fail.

#### F. Practical rescue roadmap

Provide a prioritized v2 plan with:

1. immediate changes that can be made with existing data;
2. new data that must be found or generated;
3. experiments needed to test the redesigned mathematical object;
4. minimum evidence required before claiming improvement over ABC;
5. reasons why the project should be continued, downgraded, or stopped.

### 8. Desired output format

Please structure your answer as:

1. **Executive decision**
   - Can this project still become a methodology paper?
   - Under what conditions?

2. **Failure diagnosis**
   - Rank the failure causes from most to least important.

3. **Recommended v2 estimand**
   - Define the mathematical object precisely.

4. **Recommended data/label strategy**
   - List candidate public datasets or experimental designs.

5. **Recommended model architecture**
   - Include equations if appropriate.

6. **Benchmark and claim boundary**
   - Define success/failure criteria.

7. **Concrete next actions**
   - Give a short prioritized checklist.

8. **Red flags**
   - List ideas that sound attractive but would likely be statistically invalid.

Be explicit about uncertainty. If a claim requires data that are not currently available, say so.

---

## Short version prompt

If you need a shorter version, use this:

```text
I am developing 3D-RPFM, a GWAS regulatory-path fine-mapping method that combines SuSiE-RSS signal alpha with 3D regulatory evidence to assign signal-conditioned variant-gene probability mass.

v1 computes R_k(v,g)=alpha_qc[k,v]*a_v*r(g|v) and U_k(v)=alpha_qc[k,v]*(1-a_v), with exact mass conservation. The software works, but failure attribution shows the main problem is statistical identifiability, not implementation.

Current labels are mostly K562 element-gene perturbation labels from Fulco/Gasperini. They can weakly support element-gene ranking but cannot identify calibrated variant-gene assignability, UNASSIGNED probability, or blood-trait cross-context transfer. Phase 4b assigned almost all blood-trait GWAS mass to UNASSIGNED because domain support collapsed. Candidate sets also exploded: direct 3D/ABC candidates, promoter rescue candidates, and distance-only rescue candidates were placed into one global softmax, causing severe instability. Current evidence does not show improvement over ABC.

I need you to redesign v2. Please propose:
1. a statistically identifiable v2 estimand;
2. whether to replace the calibrated assignment probability with tier-aware ranking plus selective abstention;
3. how to split candidate genes into evidence tiers;
4. what new public or experimental labels are required;
5. what model architecture should replace the multiplicative gate;
6. how to benchmark fairly against ABC, PIP×ABC, nearest/distance, and strong comparators;
7. what evidence would be required before this can be claimed as a methodology paper.

Do not suggest simple threshold tuning. Do not claim calibrated posterior probabilities without task-matched calibration data. Be explicit about what is identifiable from current labels and what requires new data.
```

---

## Specialist prompt: data discovery

```text
Focus only on the data-label problem for 3D-RPFM v2.

The current labels are Fulco/Gasperini-style K562 element-gene perturbation labels. They do not identify calibrated variant-gene assignment or cross-context blood-trait assignment. I need public or feasible datasets that support one or more of the following:

1. element-gene ranking;
2. variant-element projection;
3. complete-query candidate-gene assays;
4. query-level assignability or abstention;
5. multi-context or blood/immune-cell transfer;
6. untouched external validation;
7. calibration of assignment confidence.

Search for public CRISPRi/CRISPRa, Perturb-seq, TAP-seq, MPRA, enhancer-gene, variant perturbation, eQTL fine-mapping, colocalization, or allele-specific expression datasets. For each dataset, report:

- citation/link;
- cell type/tissue;
- perturbation unit;
- target readout;
- whether non-hit pairs are assayed;
- whether candidate-gene coverage is complete enough for abstention;
- whether it can identify ranking, abstention, calibration, or only validation;
- limitations for GWAS variant-gene assignment.
```

---

## Specialist prompt: mathematical redesign

```text
Focus only on the mathematical object for 3D-RPFM v2.

v1 used R_k(v,g)=alpha_qc[k,v]*a_v*r(g|v) and U_k(v)=alpha_qc[k,v]*(1-a_v). This conserves mass, but a_v is not identifiable from current element-gene perturbation labels and collapses under domain shift.

Design a v2 estimand that is statistically identifiable. Consider:

- tier-aware conditional gene ranking;
- hierarchical evidence tiers;
- selective prediction / abstention;
- unresolved mass as a diagnostic rather than calibrated probability;
- separate reporting of coverage, domain support, candidate ambiguity, and assay quality;
- conditions under which a calibrated assignment probability could be restored.

Provide equations, required labels, and claim boundaries.
```

---

## Specialist prompt: candidate universe redesign

```text
Focus only on the candidate gene universe in 3D-RPFM v2.

v1 used G(v)=G_contact ∪ G_PCHiC ∪ G_ABC ∪ G_±1Mb and applied one global softmax. Failure attribution showed candidate explosion: all inference variants exceeded the Fulco training p99 candidate count, and full vs supported-only gene distributions were highly unstable.

Design a tiered candidate universe. Address:

- direct 3D/ABC/cCRE-supported candidates;
- promoter/TSS rescue;
- distance-only rescue;
- unsupported/out-of-domain candidates;
- when distance-only rescue should be activated;
- whether tiers should have separate denominators;
- how to prevent promoter degree, assay depth, or distance from driving spurious assignments;
- what ablations and negative controls should be required.
```

---

## Specialist prompt: benchmark and manuscript claims

```text
Focus only on benchmark design and manuscript claim boundaries for 3D-RPFM v2.

Current evidence does not show superiority over ABC. Gasperini AUPRC did not improve over ABC, TAP-seq overlap was underpowered, and trait-level labels are incomplete.

Design a rigorous benchmark protocol including:

- mandatory baselines: nearest, distance, ABC, PIP×ABC where applicable;
- overlap-mandatory strong comparators: L2G, PIP×L2G, cS2G, TGFM, cTWAS;
- how to evaluate perturbation-domain ranking separately from GWAS trait-level proxies;
- how to evaluate selective assignment/abstention;
- grouped bootstrap design;
- negative controls: contact permutation, cell permutation, degree-preserving permutation, distance-matched controls, assay-depth-matched controls, enhancer swap;
- minimum success criteria for claiming method improvement;
- what language must be used if success criteria fail.
```

