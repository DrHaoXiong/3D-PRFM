# 3D-RPFM v3: Distance/ABC-Calibrated Residual Evidence Model

Date: 2026-06-28

## Motivation

The v2 STING/beeSTING frozen sprint produced a `NO_GO` for the fixed
`tiered_direct` scorer. The decisive failure was not probability algebra. It was
that direct 3D evidence was absent for the median query, so the method often
degenerated into promoter/distance rescue and still perturbed the distance
baseline.

v3 therefore changes the gene-ranking object. 3D/direct evidence is no longer a
replacement for distance/ABC. It is a gated residual increment on top of a
frozen strong baseline.

## Mathematical object

The outer GWAS fine-mapping probability remains:

```text
R_k(v,g) = alpha_qc(k,v) * a(v) * r(g|v)
U_k(v)   = alpha_qc(k,v) * (1-a(v))
```

v3 only changes the utility used to compute `r(g|v)`:

```text
s(v,g) = s0(v,g) + G(v,g) * Delta_theta(v,g)
r(g|v) = softmax_g(s(v,g) / tau)
```

where:

- `s0(v,g)` is a frozen distance/ABC/promoter/TSS baseline.
- `G(v,g)` is a deterministic direct-evidence reliability gate.
- `Delta_theta(v,g)` is the residual direct-regulatory evidence model.
- If `G(v,g)=0`, then `s(v,g)=s0(v,g)` exactly.

This guarantees that no-direct candidates are baseline-only candidates. The
residual path may add or subtract only when reliable direct evidence exists.

## Baseline features

The baseline uses only strong non-3D comparators:

- absolute distance and `log1p(abs_distance)`;
- distance rank and nearest-TSS flag;
- promoter overlap, within-2kb TSS, promoter-proximal flag;
- ABC score, ABC missing indicator, ABC rank, ABC relative-to-max;
- candidate-set relative baseline features.

It must not use contact, PCHi-C, Hi-C, HiChIP, cCRE-gene, or other direct
regulatory evidence.

## Residual features

The residual module uses direct evidence only:

- contact / Hi-C / HiChIP / PCHi-C;
- cCRE-gene or enhancer-gene links;
- enhancer/promoter activity;
- evidence source count and source agreement;
- contact/activity relative rank;
- promoter degree correction;
- coverage, assay quality, mapping confidence, context compatibility;
- evidence conflict flag.

The first v3 implementation uses a deterministic gate. Learned gates are
deferred.

## Claim boundary

v3 does not claim a calibrated triplet posterior. It tests whether direct
regulatory evidence provides incremental value over a frozen strong baseline in
pre-registered strata.

Allowed future performance claim:

```text
baseline + gated residual improves over baseline in a biologically coherent,
pre-registered stratum under grouped bootstrap and control permutations.
```

Not allowed:

```text
3D-RPFM globally beats distance/ABC or outputs calibrated causal posterior.
```

## Implementation entry points

Core code:

- `rpfm.inference.residual`
- `rpfm.learning.offset`
- `rpfm.benchmark.v3`

CLI:

```bash
rpfm v3-export-default-model --output model.json
rpfm v3-score --input candidates.parquet --model model.json --output scored.parquet
rpfm v3-benchmark --input candidates.parquet --model model.json --output-dir out
```

## Required invariants

- `direct_gate=0` gives exact baseline equality.
- Residual does not change SuSiE alpha, retained alpha mass, or `UNASSIGNED`.
- Candidate order does not change scores.
- Missing ABC is represented by `abc_missing`; it is not silently treated as
  observed zero.
- Cell/context support remains exploratory and cannot change gene probability.

