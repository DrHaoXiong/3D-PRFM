# 3D-RPFM v3.1 framework-fallback manuscript outline

Date: 2026-06-28

Use this outline if v3.1 returns PARTIAL-GO or NO-GO for the
performance-increment route. The manuscript boundary is a reproducible,
signal-conditioned post-finemapping assignment framework, not a claim of
superior gene-ranking performance.

## Working title

3D-RPFM: a signal-conditioned, LD-sensitive framework for regulatory-path
assignment with explicit abstention

## Central contribution

3D-RPFM standardizes the path from GWAS fine-mapping signals to candidate
variant-gene regulatory assignments while exposing uncertainty, missingness,
LD-reference sensitivity, and benchmark falsifiability.

## Core sections

1. Problem definition
   - post-finemapping signal-conditioned assignment
   - distinction between variant probability, gene assignment, and
     exploratory context support

2. Statistical object
   - retained SuSiE alpha mass after variant QC
   - `R_k(v,g)` and `U_k(v)` mass conservation
   - explicit `UNASSIGNED` / abstention

3. Data contracts and provenance
   - harmonized GRCh38 variant manifests
   - LD-reference sensitivity
   - path evidence schema and coverage diagnostics

4. v3.1 residual diagnostic lesson
   - strong distance/ABC-calibrated baseline
   - gated residual evidence model
   - negative or partial result against distance/ABC as a useful benchmark
     lesson

5. Falsifiable benchmark scaffold
   - held-out ENCODE-rE2G element-gene residual behavior
   - STING/beeSTING as perturbation-based external support
   - GWAS integration as software/distribution-shift diagnostic unless a valid
     GWAS truth set is available
   - negative controls and null specificity

6. Practical outputs
   - signal-level assignment tables
   - retained-alpha QC
   - LD-reference stability
   - coverage and reason-code audit
   - abstention-aware call sets

## Strict claim boundary

Do not claim performance superiority over distance/ABC.

Do not claim a calibrated universal 3D-aware variant-gene posterior.

Allowed fallback claim:

```text
3D-RPFM is a reproducible, LD-sensitive, abstention-aware framework for
signal-conditioned regulatory assignment and falsifiable evaluation of
3D/path-evidence increments.
```
