# 3D-RPFM V3.2 冻结报告：底层数学逻辑、实现方法、失败归因与未来性能增量可能性

日期：2026-06-29

本文档记录 3D-RPFM V3.2 Identifiability Rescue Sprint 的数学对象、软件实现、审计结果和当前困境。它的用途不是形成论文结论，而是把项目状态冻结成一份可交给同事或未来 AI 系统继续推理的技术说明。

## 1. 一句话结论

V3.2 的核心价值不是“证明 3D-RPFM 有效”或“证明 3D-RPFM 无效”，而是把问题从“模型是否表现不好”推进为更清楚的可识别性问题：

```text
在当前 ENCODE-rE2G / CRISPR perturbation 标签、当前 contact/ABC 覆盖、当前 strong distance/ABC baseline 下，
3D/contact/context residual evidence 尚未达到 performance-increment method 所需的可识别条件。
```

V3.2 的冻结状态是：

- label denominator 基本可审计，positive 与 assayed non-hit 没有被混淆；
- 原始 V3.2 中 contact/PCHi-C/Hi-C/HiChIP 覆盖为 0，因此无法训练或评价真正的 3D/contact residual；
- V3.2b 补入 K562 contact loops 后，contact 支持的 positive/non-hit 数量明显改善；
- 经过 V3.3 source-aware gating 选择 intact Hi-C 后，`contact_log1p` 通过 feature orthogonality audit；
- 但 V3.2 rerun 仍然因为 direct-supported query fraction 低、power/MDE 不足而返回 `COVERAGE_FAILED_NOT_IDENTIFIABLE`；
- V3.3b 对 selected intact Hi-C residual 做单特征 OOF feasibility 后，primary source-covered strata 仍未显示可主张增益。

因此，当前合理路线是：

```text
不要再把当前 V3.2/V3.3 contact residual 直接包装成性能增量方法。
可以保留 3D-RPFM 作为 LD-sensitive、abstention-aware、falsifiable regulatory assignment framework。
如果要重启性能增量路线，必须先引入真正 task-matched、覆盖充分、与 distance/ABC 弱相关的新证据通道或新标签 denominator。
```

## 2. 项目总目标

3D-RPFM 的长期目标是构建 GWAS fine-mapping 后的 regulatory-path assignment 方法。它不是单纯做 enhancer-gene prediction，而是试图把 fine-mapped signal、variant、regulatory element、gene 和 cell/context evidence 连接成一个可审计的概率分配框架。

原始目标对象是：

```text
GWAS locus / SuSiE signal
  -> fine-mapped variant alpha
  -> candidate regulatory paths
  -> variant-gene assignment probability
  -> optional context support
  -> signal-level gene credible set / UNASSIGNED mass
```

项目一开始的理想输出不是“真实完整 Bayesian posterior”，而是更保守的：

```text
signal-conditioned regulatory-path probability
```

也就是说，GWAS/SuSiE 层给出 signal 内 variant 证据，path model 只负责在 candidate gene universe 中分配 variant-to-gene probability，并允许 UNASSIGNED。

## 3. 底层概率对象

### 3.1 Signal-conditioned variant-gene probability

对通过 SuSiE / LD / QC 的 signal \(k\)，使用 QC 后归一化的 alpha：

\[
\alpha^{QC}_{k,v}
\]

variant-gene 分配仍保留原始 3D-RPFM 结构：

\[
R_k(v,g)=\alpha^{QC}_{k,v}a_vr(g\mid v)
\]

\[
U_k(v)=\alpha^{QC}_{k,v}(1-a_v)
\]

其中：

- \(R_k(v,g)\)：signal \(k\) 中 variant \(v\) 分配到 gene \(g\) 的 signal-conditioned probability；
- \(U_k(v)\)：variant \(v\) 的 unassigned mass；
- \(\alpha^{QC}_{k,v}\)：SuSiE component alpha，经 variant QC retained mass 过滤和条件归一化；
- \(a_v\)：assignability / assignment confidence，不解释为真实生物学机制存在概率；
- \(r(g\mid v)\)：给定 variant \(v\) 的 candidate gene 条件分布。

质量守恒约束为：

\[
\sum_{v,g}R_k(v,g)+\sum_vU_k(v)=1
\]

这条约束是 3D-RPFM 相比普通 enhancer-gene scorer 的核心区别之一：它必须在 signal 层保留 probability mass accounting，并显式允许 `UNASSIGNED`。

### 3.2 V3 residual formulation

V3 的关键修改是：不要让 3D/contact/path evidence 与 distance/ABC baseline 正面对抗，而是在强 baseline 上学习 residual increment。

gene-ranking score 被拆成：

\[
s(v,g)=s_0(v,g)+G(v,g)\Delta_\theta(v,g)
\]

\[
r(g\mid v)=\operatorname{softmax}_{g\in G(v)}(s(v,g)/\tau)
\]

其中：

- \(s_0(v,g)\)：冻结或 foldwise 校准的 strong baseline；
- \(G(v,g)\)：direct evidence reliability gate；
- \(\Delta_\theta(v,g)\)：只在可靠 direct evidence 存在时允许生效的 residual；
- \(\tau\)：gene softmax temperature。

硬约束：

\[
G(v,g)=0 \Rightarrow s(v,g)=s_0(v,g)
\]

这个约束防止 residual model 在没有 direct evidence 的 candidate 上任意扰动 distance/ABC baseline。

### 3.3 V3.2 的定位

V3.2 不直接追求训练最强模型。它的任务是先回答：

```text
当前数据、标签、contact/ABC/context coverage 和统计功效，是否足以识别一个可信的 residual 3D/contact effect？
```

如果不可识别，则正式训练和论文性能主张都应暂停。

## 4. Strong baseline \(s_0\)

V3 路线要求 \(s_0\) 先吸收最强、最稳定、最容易混杂的证据：

- distance：
  - absolute distance；
  - `log1p(abs_distance)`；
  - distance rank；
  - nearest-TSS flag；
- promoter/TSS：
  - promoter overlap；
  - within 2 kb TSS；
  - promoter-proximal flag；
- ABC：
  - ABC score；
  - ABC missing indicator；
  - ABC rank / relative score；
- query-relative confidence：
  - top1-top2 gap；
  - baseline rank；
  - low baseline confidence。

V3.2 的核心判断是：如果 residual feature 不能在 \(s_0\) 之后仍然解释标签，那么它不能支撑“3D/direct evidence 提供增量”的主张。

## 5. Primary residual object：Model B

V3.2 继承 V3.1 的 primary model hierarchy：

```text
Model B = contact_context_primary
```

Model B 是唯一允许进入 primary performance route 的候选。其他模型：

- Model A；
- Model C；
- Model D；

只能作为 diagnostic / sensitivity / artifact analysis，不能因为结果好而事后升级为 primary。

V3.2 对 primary residual feature 的要求是：

```text
coverage pass
not fully collinear with distance / ABC / promoter
positive residual association after s0_cal
survives matched null
not an artifact-only source-meta / depth / degree feature
```

禁止进入 primary residual 的 artifact-only feature 包括：

- coverage score；
- assay quality；
- mapping confidence；
- context compatibility；
- promoter degree percentile；
- evidence conflict；
- direct evidence source count；
- evidence agreement。

这些 feature 可以用于 QC、gate、reason code 或 sensitivity，但不能作为 primary residual score 的主要性能来源。

## 6. V3.2 软件实现

### 6.1 主要模块

V3.2 主实现位于：

```text
src/rpfm/domain/v3_2.py
workflow/scripts/run_v3_2_identifiability_rescue.py
```

CLI 入口：

```text
rpfm v3-2-identifiability-rescue
```

核心配置对象：

```python
V32IdentifiabilityConfig
```

主要参数：

- `output_dir`
- `v3_1_root`
- `rescued_contact_pairs`
- `seed`
- `audit_mode`
- `null_replicates`
- `bootstrap_replicates`
- `min_contact_supported_positives`
- `min_contact_supported_nonhits`
- `min_direct_supported_query_fraction`
- `min_distal_contact_supported_positives`
- `min_primary_positive_count`
- `max_delta_auprc_ci_width`
- `collinearity_threshold`
- `min_feature_nonzero_rate`
- `run_formal_evaluation`

audit mode 预设：

```text
quick:    null=3,   bootstrap=5
standard: null=20,  bootstrap=50
final:    null=100, bootstrap=500
custom:   使用显式参数
```

### 6.2 输入

V3.2 默认读取 V3.1 frozen outputs：

```text
D:/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628
```

核心输入包括：

```text
encode_re2g_v3_1_candidates.parquet
models/contact_context_primary/oof_scores.parquet
models/contact_context_primary/heldout_scores.parquet
```

如果有 rescued contact evidence，则通过：

```text
--rescued-contact-pairs
```

接入，典型文件为：

```text
D:/3D_RPFM/storage/processed/v3_3_source_aware_contact_gating_final_20260629/v3_3_selected_primary_contact_pairs.parquet
```

或 V3.2b 产生的：

```text
D:/3D_RPFM/storage/processed/v3_2_evidence_label_rescue_20260628/v3_2b_primary_contact_pair_scores.parquet
```

### 6.3 输出契约

V3.2 输出目录示例：

```text
D:/3D_RPFM/storage/processed/v3_2_identifiability_rescue_20260628
D:/3D_RPFM/storage/processed/v3_3_selected_contact_v3_2_rerun_standard_20260629
```

主要输出：

```text
v3_2_resource_manifest.tsv
v3_2_contact_coverage_audit.tsv
v3_2_abc_coverage_audit.tsv
v3_2_label_denominator_audit.tsv
v3_2_feature_orthogonality_audit.tsv
v3_2_power_mde_audit.tsv
v3_2_bootstrap_ci_width_audit.tsv
v3_2_identifiability_decision.json
v3_2_claim_boundary_decision.json
v3_2_label_registry.parquet
v3_2_label_registry.tsv
v3_2_evaluable_query_registry.tsv
v3_2_evaluable_pair_registry.tsv
v3_2_direct_supported_strata.tsv
v3_2_distance_matched_sets.tsv
v3_2_negative_control_metrics.tsv
v3_2_freeze_manifest.json
provenance.json
```

## 7. V3.2 审计逻辑

### 7.1 Label denominator audit

V3.2 强制区分：

```text
positive
assayed_nonhit
masked_unassayed
ambiguous
unusable
```

只有 `positive` 和 `assayed_nonhit` 能进入 supervised evaluation。missing、unassayed、ambiguous 不能被当作 negative。

当前 label denominator 主要来自 V3.1 ENCODE-rE2G candidate table。V3.2b 同时盘点了其他候选 denominator：

```text
ENCODE-rE2G V3.1 candidates: 14,734 pairs, 5,638 queries, 661 positives, 14,073 assayed non-hits
Fulco 2019: 4,522 pairs, 852 queries, 64 positives, 4,458 non-hits
Fulco + Nasser K562 subset: 828 pairs, 171 queries, 29 positives, 799 non-hits
Gasperini 2019 sealed validation: 23,126 pairs, 2,098 queries, 400 positives, 22,726 non-hits
STING/beeSTING scaffold: 8,783 pairs, 599 queries, 0 positives reconstructed, 8,610 non-hits
```

V3.2 的 label denominator gate 通过，但这只说明标签可审计，不说明 contact residual 可识别。

### 7.2 Contact coverage audit

默认 coverage gate：

```text
contact/direct-supported positives >= 50
contact/direct-supported assayed non-hits >= 200
direct-supported query fraction >= 0.05
distal direct-supported positives >= 20
contact/direct evidence nonzero in both positives and non-hits
```

原始 V3.2 结果：

```text
contact_log1p nonzero_rate = 0
pchic_score nonzero_rate = 0
hic_score nonzero_rate = 0
hichip_score nonzero_rate = 0
```

因此原始 V3.2 的 coverage failures 为：

```text
aggregate_contact_supported_positives_below_threshold
aggregate_contact_supported_nonhits_below_threshold
aggregate_contact_supported_query_fraction_below_threshold
```

决策：

```text
COVERAGE_FAILED_NOT_IDENTIFIABLE
```

### 7.3 V3.2b contact rescue

V3.2b 尝试补入 K562 contact evidence，输出目录：

```text
D:/3D_RPFM/storage/processed/v3_2_evidence_label_rescue_20260628
```

决策：

```text
CONTACT_RESCUE_READY_FOR_V3_2_RERUN
```

关键数字：

```text
primary_rescued_contact_pair_count = 3,788
rescued_contact_pair_count = 4,045
rescued_contact_positive_count = 396
rescued_contact_nonhit_count = 1,853
```

K562 coverage：

```text
pair_count = 12,274
positive_pair_count = 589
assayed_nonhit_pair_count = 11,685
rescued_contact_pair_count = 2,249
rescued_contact_positive_count = 396
rescued_contact_nonhit_count = 1,853
rescued_contact_pair_fraction = 0.1832
coverage_gate_status = PASS
```

但非 K562 contexts 仍基本无 contact rescue：

```text
WTC11 / Jurkat / GM12878 / HCT116 = STILL_INSUFFICIENT
```

这说明 V3.2b 解决了一部分 K562 coverage 问题，但没有解决全任务、跨 context、跨 benchmark 的 coverage collapse。

### 7.4 Feature orthogonality audit

V3.2 对每个 candidate residual feature 计算：

- nonmissing rate；
- nonzero rate；
- correlation with distance；
- correlation with ABC；
- correlation with promoter/TSS；
- residual label correlation after \(s_0\)；
- distance-bin-matched delta AUPRC；
- conditional delta log loss；
- conditional delta Brier；
- matched null specificity；
- artifact-only exclusion。

原始 V3.2 中，contact/PCHi-C/Hi-C/HiChIP feature 因 nonzero rate 为 0 被排除。允许进入 primary Model B 的 feature 为：

```text
ccre_gene_link
enhancer_gene_link
enhancer_activity_log1p
```

在 V3.3 selected contact rerun 中，`contact_log1p` 通过 orthogonality audit：

```text
contact_log1p:
  nonzero_rate = 0.0295
  correlation_with_distance = -0.1660
  residual_label_correlation_after_s0_cal = 0.1773
  distance_bin_matched_delta_auprc = 0.0290
  conditional_delta_auprc = 0.0210
  conditional_delta_log_loss = -0.00473
  conditional_delta_brier = -0.00111
  matched_null_max_delta_auprc = 0.00051
  orthogonality_status = PASS
```

同期通过的非-contact direct features：

```text
ccre_gene_link:
  nonzero_rate = 0.6297
  conditional_delta_auprc = 0.0484
  matched_null_max_delta_auprc = 0.00018
  PASS

enhancer_gene_link:
  nonzero_rate = 0.8988
  conditional_delta_auprc = 0.0130
  matched_null_max_delta_auprc = 0.00064
  PASS

enhancer_activity_log1p:
  nonzero_rate = 0.9868
  conditional_delta_auprc = 0.0865
  matched_null_max_delta_auprc = 0.00096
  PASS
```

但 artifact-like features 被禁止：

```text
coverage_score: FAIL
assay_quality: FAIL
promoter_degree_percentile: FAIL
direct_evidence_source_count: FAIL
evidence_agreement: FAIL
```

特别注意：有些 artifact-like feature 的 conditional delta 并不小，例如 coverage 或 promoter degree；V3.2 的设计明确防止模型把这些技术/图谱覆盖特征伪装成 biological residual gain。

### 7.5 ABC coverage audit

在当前 V3.2 label universe 上，ABC overlap 仍然严重不足。

代表性结果：

```text
Gasperini2019 K562 positives: ABC available fraction = 0
Gasperini2019 K562 non-hits: ABC available fraction = 0
Nasser2021 K562 positives: ABC available fraction = 0
Xie K562 positives/non-hits: ABC available fraction = 0
```

输出状态多为：

```text
LOW_OVERLAP_NOT_EVALUABLE
```

这意味着“baseline + residual 是否优于 ABC”在 V3.2 当前 universe 中没有被充分检验。更准确地说，V3.2 的 \(s_0\) 结构理论上支持 ABC，但当前标签/坐标/元素匹配下 ABC coverage 没有形成可靠的 overlap benchmark。

### 7.6 Power / MDE audit

原始 V3.2：

```text
all_heldout:
  query_count = 1,697
  pair_count = 4,378
  positive_pair_count = 190
  assayed_nonhit_pair_count = 4,188
  decision = UNDERPOWERED_FOR_PERFORMANCE_CLAIM

contact_supported:
  query_count = 0
  pair_count = 0
  decision = COVERAGE_FAILED_NOT_IDENTIFIABLE
```

V3.3 selected contact 后 rerun：

```text
contact_supported:
  query_count = 402
  pair_count = 435
  positive_pair_count = 127
  assayed_nonhit_pair_count = 308
  decision = UNDERPOWERED_FOR_PERFORMANCE_CLAIM

distal_contact_supported:
  query_count = 397
  pair_count = 430
  positive_pair_count = 124
  assayed_nonhit_pair_count = 306
  decision = UNDERPOWERED_FOR_PERFORMANCE_CLAIM

primary_evaluable_contact_supported:
  query_count = 402
  pair_count = 435
  positive_pair_count = 127
  assayed_nonhit_pair_count = 308
  decision = UNDERPOWERED_FOR_PERFORMANCE_CLAIM
```

V3.2 的关键判断是：即使 contact feature 通过 orthogonality audit，当前可评价 stratum 的 bootstrap CI width 仍然过宽，不能支持正式性能主张。

## 8. V3.2 决策状态

### 8.1 原始 V3.2

输出：

```text
D:/3D_RPFM/storage/processed/v3_2_identifiability_rescue_20260628/v3_2_identifiability_decision.json
```

核心状态：

```text
identifiability_decision = COVERAGE_FAILED_NOT_IDENTIFIABLE
performance_increment_decision = COVERAGE_FAILED
selective_assignment_decision = PARTIAL_GO_DIAGNOSTIC_ONLY
calibration_decision = PARTIAL_GO_DIAGNOSTIC_ONLY
framework_fallback_decision = READY
formal_model_b_evaluation = skipped_identifiability_gate_failed
label_denominator_pass = true
power_problem = true
has_contact_primary_feature = false
```

### 8.2 V3.3 selected contact 后 V3.2 rerun

输出：

```text
D:/3D_RPFM/storage/processed/v3_3_selected_contact_v3_2_rerun_standard_20260629/v3_2_identifiability_decision.json
```

核心状态：

```text
identifiability_decision = COVERAGE_FAILED_NOT_IDENTIFIABLE
performance_increment_decision = COVERAGE_FAILED
selective_assignment_decision = PARTIAL_GO_DIAGNOSTIC_ONLY
calibration_decision = PARTIAL_GO_DIAGNOSTIC_ONLY
framework_fallback_decision = READY
formal_model_b_evaluation = skipped_identifiability_gate_failed
label_denominator_pass = true
power_problem = true
has_contact_primary_feature = true
coverage_failures = aggregate_contact_supported_query_fraction_below_threshold
```

这说明 V3.2b/V3.3 改善了 feature availability，但仍未让整个 evaluation object 达到可识别条件。

## 9. 为什么 V3.2 没有进入正式 Model B evaluation

V3.2 的设计是 gate-first，而不是 train-first。

正式 Model B evaluation 只有在以下条件同时满足时才运行：

```text
contact/direct coverage PASS
label denominator PASS
feature orthogonality PASS
power/MDE PASS
primary Model B features available
negative/null controls planned
```

当前失败点：

```text
contact-supported query fraction 仍低于预设 threshold；
primary evaluable stratum 统计功效不足；
ABC overlap 不能支撑强 ABC comparison；
跨 context contact coverage 不足；
formal Model B training/evaluation 若强行运行，容易形成 underpowered 或 coverage-selected conclusion。
```

所以 V3.2 没有“模型训练失败”。它是按预注册规则阻止了不可靠训练和不可靠 performance claim。

## 10. V3.2 和 V3.3 / V3.3b 的关系

V3.2 后续分出两个更窄的诊断：

### 10.1 V3.3 source-aware contact gating

目的：

```text
不要把所有 contact source 混在一起；按 source / assay / target 评估哪个 contact source 最可能携带 residual 信息。
```

V3.3 选择的 primary source group：

```text
assay_target:intact Hi-C|untargeted
```

对应资源：

```text
ENCFF256ZMD
ENCFF598CLH
```

V3.3 的作用是帮助 V3.2 rerun 获得 `contact_log1p` pass 的 feature audit。但它没有解决 V3.2 的 power 和 query coverage gate。

### 10.2 V3.3b intact-HiC-gated residual feasibility

V3.3b 对 V3.3 选出的 intact Hi-C contact 做更严格的单特征 OOF feasibility：

\[
s_{\text{final}} = s_0 + G_{\text{intact Hi-C}}\Delta(\text{contact\_log1p})
\]

结果：

```text
decision = NO_GO_V3_3B
no_contact_rows_exact_baseline = true
folds_converged = true
```

关键 primary strata：

```text
selected_source_pairs:
  baseline_auprc = 0.5317
  v3_3b_auprc = 0.5180
  delta_auprc = -0.0137

distal_selected_source_pairs:
  delta_auprc = -0.0195

multi_gene_selected_queries:
  delta_auprc = -0.0352
```

这说明：V3.2 中 `contact_log1p` 的 conditional audit pass 并不自动转化为 source-covered ranking improvement。V3.3b 是对 V3.2 “feature-level promise” 的更严格下游检验。

## 11. 当前困境的精确定义

### 11.1 信息冗余

V3.2 试图避免 residual model 学到 distance/ABC/promoter 的重复信息。

问题是：当前可用的 direct evidence 多数仍与已有 baseline 或技术覆盖相关。真正 orthogonal、可重复、可解释的 3D/contact signal 很弱。

V3.2 的 feature audit 显示，某些非-contact feature 在 AUPRC 上看起来有增益，但它们可能更接近已有 enhancer annotation / activity signal，而不是独立 3D residual。

### 11.2 Contact coverage collapse

原始 V3.2 contact feature 为 0。V3.2b 后 K562 coverage 改善，但 query-level coverage 仍不足。

核心矛盾：

```text
pair-level rescued contact count 可以看起来不少；
但进入 primary source-covered, multi-gene, distal, low-baseline-confidence strata 后，有效 query 数和 positive 数迅速下降。
```

这让模型很难回答真正的问题：

```text
在 gene competition 强、distance baseline 不确定、distal regulatory assignment 场景下，
contact 是否提供独立帮助？
```

### 11.3 Benchmark 对象错配

ENCODE-rE2G / CRISPR perturbation label 本质上是 element-gene 或 region-gene label。3D-RPFM 的最终对象是：

```text
GWAS signal -> fine-mapped variant -> regulatory path -> gene
```

两者只在 element/region-to-gene ranking 子任务上重叠。

V3.2 的合理解释是：

```text
如果 element-gene residual 子任务都不可识别，则不应宣称 GWAS-level 3D-RPFM performance gain。
但 element-gene benchmark 的失败也不能完全证伪 signal-level 3D-RPFM 框架。
```

### 11.4 Distance 混杂

很多 perturbation positives 偏 promoter-proximal 或距离较近。distance baseline 在这类任务上天然强。

因此 V3.2 不看全局 pooled AUPRC，而强调：

```text
distance-bin-matched residual association
distal stratum
promoter-proximal excluded stratum
multi-gene query
low baseline confidence query
```

这些 strata 才更接近 3D/contact residual 的可检验场景。

### 11.5 统计功效不足

V3.2 明确避免把 underpowered result 解释为 NO_GO。

当前状态更准确地说是：

```text
not identifiable / underpowered for performance claim
```

而不是：

```text
contact has no effect in biology
```

不过 V3.3b 进一步显示：即使在 selected intact Hi-C source-covered pairs 中，observed ranking shift 也不是正向。这降低了继续押注当前 contact residual 路线的优先级。

### 11.6 ABC / cell context 覆盖不足

当前 ABC overlap 低，无法形成大规模强 ABC comparison。

同时，contact/cell context 主要集中在 K562；跨 WTC11、Jurkat、GM12878、HCT116 等 context 的 contact evidence 不足。

这会导致：

```text
模型名义上是 context-aware；
实际可评价区域多半是 K562-specific 或 coverage-selected。
```

## 12. 什么结论可以说，什么不能说

### 12.1 允许说

```text
V3.2 建立了一个可审计的 identifiability gate，用于判断 residual 3D/contact evidence 是否有资格进入正式 evaluation。
```

```text
当前数据下，performance-increment route 未通过 coverage / power / source-covered stratum gates。
```

```text
当前项目可以作为 LD-sensitive、abstention-aware、falsifiable regulatory assignment framework 的基础。
```

```text
V3.2/V3.3/V3.3b 对 contact residual 的失败归因更偏向 data/coverage/task-match/orthogonality/power，而不是概率公式质量守恒错误。
```

### 12.2 禁止说

```text
3D-RPFM 已经证明优于 distance/ABC。
```

```text
3D/contact evidence 在生物学上没有任何作用。
```

```text
当前输出是 calibrated variant-gene posterior。
```

```text
当前 GWAS 层有 performance claim。
```

```text
在没有 GWAS-level truth set 的情况下，signal-level top gene shifts 等于真实发现。
```

## 13. 未来可能成为性能增量论文的突破口

以下方向按优先级排列。

### 13.1 寻找真正 task-matched 的 label denominator

最需要的是同时满足：

```text
positive 明确；
assayed non-hit 明确；
region/variant/element coordinate 清楚；
candidate gene universe 可重建；
cell context 与 regulatory map 匹配；
distance/proximal bias 可分层；
direct contact/evidence 覆盖 positive 和 non-hit；
query 数足以支撑 grouped bootstrap。
```

潜在数据方向：

- large-scale CRISPRi perturb-seq with full tested enhancer-gene denominator；
- enhancer tiling screens with explicit tested non-hit genes；
- CRISPR base-editing / saturation perturbation with gene-level effects and tested denominator；
- context-matched promoter-capture Hi-C / HiChIP / Micro-C plus perturbation labels；
- allele-aware perturbation data if available。

关键不是“更多 positives”，而是“positive + assayed non-hit + candidate universe + contact coverage 同时存在”。

### 13.2 引入与 distance/ABC 弱相关的第四证据通道

如果 residual feature 只是 distance/ABC/activity 的重包装，理论上不应期待明显超过强 baseline。

可能更正交的通道包括：

- perturbation-derived enhancer-gene priors；
- allele-specific chromatin effects；
- variant-to-element molecular QTL / caQTL / hQTL；
- TF motif disruption with experimentally matched TF dependency；
- gene regulatory network dependency；
- cell-state-specific perturbation effect；
- time-course response；
- physical contact dynamics under stimulation / disease state；
- promoter competition learned from perturbation denominator rather than degree proxy。

这些通道必须通过 V3.2 式 orthogonality audit，而不是直接加入模型。

### 13.3 把主张改成 selective assignment，而不是 ranking superiority

V3.2/V3.3b 中某些结果显示 log loss / Brier 可能改善，但 ranking AUPRC 在 primary strata 不改善。

这提示一个可能更现实的论文主张：

```text
不是“更会排 top gene”，而是“更知道什么时候 abstain / unassigned / low-confidence”。
```

可检验指标：

- selective risk；
- precision-at-coverage；
- calibration within identifiable strata；
- UNASSIGNED 是否富集于 unsupported / low-coverage / LD-unstable signals；
- high-confidence subset 是否更可审计。

这更接近 framework paper 或 diagnostic method，但仍可能有方法学价值。

### 13.4 回到 GWAS signal-level，但必须有 truth set

3D-RPFM 最独特的部分其实是：

```text
SuSiE alpha + LD reference sensitivity + path evidence + UNASSIGNED mass
```

ENCODE-rE2G 只检验其中的 element/region-to-gene ranking 子模块。

如果要证明 GWAS-layer value，需要更接近 GWAS truth 的验证集：

- fine-mapped GWAS loci with experimentally validated causal gene；
- Mendelian coding anchor loci；
- perturbation-supported disease-relevant loci；
- colocalized eQTL/sQTL/pQTL with careful non-circularity；
- curated gold/silver loci with chromosome bootstrap；
- LD-reference-stable signal subset。

没有这类 truth set，GWAS pilot 只能 diagnostic，不能 performance claim。

### 13.5 更强 source-aware / context-aware map，但先过 V3.2 gates

V3.2b/V3.3 说明“混合所有 contact”不可靠。未来如果继续 contact 路线，应采用：

```text
source-aware gate
cell-context matched map
assay-specific reliability
distance-matched null
degree-preserving null
source-meta-only null
```

但 V3.3b 的 NO_GO 表明：当前 selected intact Hi-C 单源不足以支撑性能路线。需要新的 contact 类型或更 task-matched map，而不是继续调 intact Hi-C 权重。

### 13.6 层级模型，但不能跳过 identifiability

未来可考虑 hierarchical residual model：

```text
query-level identifiable gate
pair-level direct evidence gate
source-level reliability prior
context-level compatibility
signal-level LD stability
```

但任何复杂模型都必须满足：

```text
no held-out tuning
no missing-as-negative
foldwise baseline calibration
out-of-fold residual feature construction
artifact-only feature exclusion
matched null specificity
```

否则复杂模型只会放大当前不可识别性。

## 14. 给未来 AI / 同事的具体任务清单

如果未来要重新寻找性能增量路线，建议按以下顺序执行。

### Task 1：重建 label denominator inventory

目标：

```text
找出 positive + assayed non-hit + coordinate + context + candidate universe 同时齐全的数据。
```

输出：

```text
dataset
context
query_count
positive_count
assayed_nonhit_count
coordinate_build
candidate_universe_reconstructable
contact_map_available
ABC_available
heldout_status
prior_use_status
```

### Task 2：先跑 V3.2 coverage gate

不要先训练模型。

必须先问：

```text
direct/contact-supported positives 是否 >= 50？
direct/contact-supported non-hits 是否 >= 200？
direct-supported query fraction 是否 >= 0.05？
distal direct-supported positives 是否 >= 20？
positive 和 non-hit 是否都有非零 direct evidence？
```

如果失败，停止 performance route。

### Task 3：跑 feature orthogonality audit

对每个新 evidence feature：

```text
nonzero rate
correlation with distance
correlation with ABC
correlation with promoter/TSS
residual association after s0
distance-bin-matched delta
matched-null max delta
artifact-only flag
```

只有通过者才能进入 primary residual。

### Task 4：跑 power/MDE gate

不要把 wide CI 的结果解释为 NO_GO 或 GO。

至少要求：

```text
primary evaluable stratum positive_count >= 100
CI width for delta AUPRC <= 0.05
grouped bootstrap by query/chromosome/dataset
```

### Task 5：正式 Model B evaluation

只有前面 gates 都通过，才训练/evaluate：

```text
s(v,g)=s0_cal(v,g)+G_query(v)G_pair(v,g)Δθ(v,g)
```

必须包含：

- baseline \(s_0\)；
- baseline + gated residual；
- distance-only；
- ABC-only；
- degree control；
- assay-depth control；
- source-meta-only control；
- gate permutation；
- distance-bin-matched enhancer/gene swap；
- degree-preserving permutation。

### Task 6：决定主张类型

根据结果进入不同 claim boundary：

```text
ranking improves -> stratum-specific contact/context residual assignment improvement
calibration/selective improves only -> abstention-aware selective assignment framework
coverage/power fails -> framework/resource paper
all fails -> freeze performance route
```

## 15. 当前最重要的技术资产

以下资产应保留，不建议删除。

### V3.2 core

```text
src/rpfm/domain/v3_2.py
workflow/scripts/run_v3_2_identifiability_rescue.py
```

### V3.2 outputs

```text
D:/3D_RPFM/storage/processed/v3_2_identifiability_rescue_20260628
D:/3D_RPFM/storage/processed/v3_3_selected_contact_v3_2_rerun_standard_20260629
```

### V3.2b rescue outputs

```text
D:/3D_RPFM/storage/processed/v3_2_evidence_label_rescue_20260628
```

### V3.3 / V3.3b follow-up outputs

```text
D:/3D_RPFM/storage/processed/v3_3_source_aware_contact_gating_final_20260629
D:/3D_RPFM/storage/processed/v3_3b_intact_hic_residual_feasibility_final_20260629
```

### 关键报告

```text
v3_2_identifiability_report.md
v3_2b_contact_label_rescue_report.md
v3_3b_feasibility_report.md
```

## 16. 对项目未来定位的建议

当前证据不支持：

```text
3D-RPFM 是一个已经能稳定超过 distance/ABC 的性能增量方法。
```

当前证据支持：

```text
3D-RPFM 是一个严谨的、LD-sensitive、abstention-aware、可证伪的 regulatory assignment framework。
```

如果未来能补上新的 task-matched denominator 和正交 evidence source，项目仍可能重新进入性能增量路线。但必须通过 V3.2 式 gates 后再训练模型。

最现实的近期论文形态可能是：

```text
A falsifiable, LD-sensitive, abstention-aware framework for regulatory gene assignment after GWAS fine-mapping.
```

更强的性能增量论文形态只有在未来满足以下条件时才成立：

```text
baseline + gated residual 在预注册 direct-supported / distal / multi-gene / LD-stable strata 中，
相对 calibrated distance/ABC baseline 获得 bootstrap CI 排除 0 的增量，
且增量不能被 distance、degree、assay depth、source meta 或 coverage null 解释。
```

## 17. 最终冻结判断

V3.2 的最大贡献是把项目从“调模型”转向“先判断是否可识别”。

冻结判断如下：

```text
V3.2 did not kill the 3D-RPFM idea.
V3.2 killed the practice of making a performance claim before coverage, denominator, orthogonality, and power are adequate.
```

换成中文：

```text
V3.2 没有证明 3D-RPFM 这个方向没有未来。
V3.2 证明了：在当前证据条件下，不能诚实地宣称 3D/contact residual 带来了稳定性能增量。
```

这份报告的主要用途，是让未来任何继续推进项目的人先面对这些约束，再决定是寻找真正的新证据、重构标签 denominator，还是把项目降级为 framework / diagnostic paper。
