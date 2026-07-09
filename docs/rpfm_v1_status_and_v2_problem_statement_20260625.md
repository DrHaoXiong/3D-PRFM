# 3D-RPFM 项目现状、v1 架构与 v2 突破问题报告

日期：2026-06-25  
项目目录：`D:/3D_RPFM/public`  
状态：v1 已形成可复现软件框架与诊断性结果，但当前证据不足以支撑方法学论文中的“性能提升”或“真实数据校准概率”主张。

## 0. 核心结论

“继续推进为方法学论文，但必须寻找/构建新标签，并重构 v2 数学对象”这个判断是正确的。不过更精确地说，v2 不应先简单追加标签再沿用 v1 的概率对象，而应按下面顺序推进：

1. 先重新定义可识别的数学对象：到底要估计 conditional gene ranking、selective assignment confidence、domain validity、还是完整 variant-gene assignment probability。
2. 再明确每个对象需要什么类型的监督标签和验证数据。
3. 最后才决定是否能构建可校准概率、是否能做方法学论文中的性能提升声明。

目前 v1 的主要问题不是代码错误，也不是概率质量守恒错误。当前失败主要来自统计对象和训练数据之间不匹配：

- 训练标签主要是 K562 element-gene perturbation labels，而目标应用是 GWAS variant-gene assignment，且包含血液性状和跨细胞上下文迁移。
- 当前标签能支持 element-gene ranking 的弱监督，但不能识别 variant-gene assignability 或 calibrated abstention probability。
- 候选基因集合过大，distance-only rescue、3D/ABC-supported candidates、promoter-proximal rescue 被放进同一个 softmax 后，模型语义变得不稳定。
- v1 的 multiplicative gate 把 coverage、domain support、discrimination 等不可充分识别或 out-of-domain 的分量相乘，导致绝大部分质量坍缩到 `UNASSIGNED`。
- 当前证据不足以证明模型相对 ABC 或 PIP×ABC 的增益。

因此，v2 的关键不是“微调阈值”或“换一个更强机器学习模型”，而是重新定义目标变量、候选宇宙、监督信号和评价协议。

## 1. 项目目标

3D-RPFM，即 3D Regulatory Path Fine-Mapping，目标是把 GWAS fine-mapping 信号与 3D 调控证据结合，输出信号条件下的 regulatory-path assignment。

v1 的主输出被有意降级命名为：

> signal-conditioned regulatory-path probability

这意味着它不是完整贝叶斯后验，不宣称真实世界中“该 variant 通过该 cell context 调控该 gene”的校准生物学概率。当前软件的理想目标是：

1. 从 GWAS summary statistics 和 LD 中提取 SuSiE 信号级变异概率。
2. 在每个 fine-mapped signal 内，把 SuSiE alpha 质量分配到候选 variant-gene 路径，保留无法可靠分配的质量为 `UNASSIGNED`。
3. 用 3D contact、ABC 分解证据、PCHi-C、promoter/TSS 距离、activity、coverage、assay quality 等证据构建 variant-element-gene-context 候选路径。
4. 输出可审计、可复现、可进行 baseline 对比和 negative control 的概率表。
5. 在方法学论文中，如果未来满足预注册门槛，则主张该框架在特定 trait/domain 下优于 ABC、PIP×ABC 或其他强基线。

当前应避免的主张：

- 不宣称完整 causal posterior。
- 不宣称 calibrated real-data variant-gene-cell triplet posterior。
- 不宣称当前模型已优于 ABC。
- 不把 `UNASSIGNED` 解释为真实生物学上“没有调控靶基因”的概率。
- 不把血液性状 pilot 当成正式 high-confidence call set。

## 2. 当前软件与数据流架构

v1 软件架构已经按研究软件标准进行了模块化。核心是 Python + R + Snakemake，在 Linux/HPC/WSL 中运行，不开发 GUI。

主要模块职责如下：

| 模块 | 作用 |
|---|---|
| `contracts` | versioned schema、Parquet 表契约、schema 验证 |
| `ingest` | GWAS 和 regulatory input ingestion |
| `loci` | locus 定义、variant universe 管理 |
| `finemap` | SuSiE-RSS、LD-to-SuSiE contract、retained alpha mass QC |
| `ld` | packed signed LD、LD reference adapter、shrinkage 策略 |
| `paths` | variant-element-gene-context 候选路径构建 |
| `learning` | gene-ranking、assignability、calibration、cross-fitting |
| `inference` | R/U 概率、gene credible set、cell support |
| `qc` | allele、build、coverage、LD、Z-LD、signal QC |
| `baselines` | nearest、distance、ABC、PIP×ABC 等 comparator |
| `benchmark` | simulation、pilot、metric、negative control |
| `reporting` | claim-safe summary、evidence tier、provenance |
| `cli` | 薄 CLI 层，不放统计模型逻辑 |

v1 已实现的关键能力包括：

- schema 2.0 LD-to-SuSiE signal contract；
- SuSiE component alpha 与 marginal PIP 的分离；
- retained alpha mass 的正确记录与 QC 后归一化；
- diagonal LD shrinkage 策略和 shrinkage tier 解释规则；
- 30 个 frozen loci 的 PolyFun/UKBB LD pilot；
- 30 个 frozen loci 的 Nasser/Javierre/GENCODE path construction；
- toy/prod 共用 infer 实现，并通过质量守恒测试；
- Fulco element-first training；
- Gasperini 外部验证；
- Phase 4b domain-aware selective assignment 诊断；
- Platelet + Lymphocyte Phase 5 pilot；
- 失败归因报告与 v2 rescue feasibility audit。

## 3. v1 数学对象

### 3.1 SuSiE signal conditioning

对 SuSiE 信号 `k`，设 `Q_k` 为通过 harmonization、allele、LD、fine-mapping QC 的变异集合。

保留质量定义为：

```text
m_k = sum(alpha_original[k, v] for v in Q_k)
```

如果 `m_k` 低于预设阈值，则该信号被排除。否则：

```text
alpha_qc[k, v] = alpha_original[k, v] / m_k,  for v in Q_k
```

注意：

- `alpha_raw` 是 selected-lambda SuSiE component alpha。
- `alpha_retained_norm` 是 QC 后条件归一化 alpha。
- `variant_pip` 是 marginal PIP，单独保存，不能与 component alpha 混用。

### 3.2 Gene-ranking model

对每个 variant `v` 的候选基因集合 `G(v)`：

```text
r(g | v) = softmax(score(v, g) / temperature)
```

候选集合原始定义为：

```text
G(v) = G_contact ∪ G_PCHiC ∪ G_ABC ∪ G_±1Mb
```

路径特征包括：

- transformed contact；
- enhancer activity；
- promoter activity；
- genomic distance；
- promoter degree；
- coverage；
- assay quality；
- source flags；
- context support。

ABC composite score 不作为主模型特征，只作为 baseline 或候选来源之一。

### 3.3 Assignability model

v1 设计中，`a_v` 被解释为 assignment-confidence，而不是“真实存在 3D 调控机制”的生物学概率：

```text
a_v = P(A_v = 1 | X_v)
```

连续 `a_v` 用于所有概率输出。阈值，例如 `assignment_call_threshold = 0.80`，只用于：

- high-confidence call set；
- precision-abstention analysis；
- reason-code annotation。

### 3.4 Signal-level probability output

对通过 QC 的 SuSiE signal `k`：

```text
R_k(v, g) = alpha_qc[k, v] * a_v * r(g | v)
U_k(v)    = alpha_qc[k, v] * (1 - a_v)
```

保证：

```text
sum_{v,g} R_k(v,g) + sum_v U_k(v) = 1
```

v1 属性测试已经验证：

- 概率非负；
- 概率有限；
- signal mass conservation 误差小于 `1e-12`；
- `G(v)=∅` 时 `a_v=0`；
- `UNASSIGNED` 是 gene credible set 合法成员；
- reason codes 不参与概率求和；
- cell support 不改变 variant-gene probability；
- 输入 variant/candidate/source 顺序不改变结果。

### 3.5 Cell support

cell/context support 是在 gene assignment 之后计算的探索性支持分布。`R_k(v,g)t(c|v,g)` 只能作为 exploratory triplet score，不是 calibrated triplet posterior。

## 4. v1 训练设计

v1 Phase 4 采用 element-first 训练路线：

```text
element-gene model
→ variant-element projection
→ variant-gene aggregation
→ assignability calibration
```

### 4.1 Fulco training

Fulco CRISPRi-FlowFISH 被用于训练 element-gene model。

当前重构后的 Fulco training domain：

- 171 reconstructed queries；
- 1,132 candidate pairs；
- 828 assayed pairs；
- 29 positives；
- 799 assayed non-hits；
- 304 masked/unassayed pairs。

关键原则：

- assayed non-hit 才能作为负例；
- unassayed candidate 不得伪装成负例；
- significant expression increase 不作为 positive；
- underpowered non-hit 不作为 reliable negative；
- 训练按 chromosome-blocked nested CV；
- gene-ranking summary features 必须 out-of-fold 生成；
- assignability 不得读取 in-fold ranking summaries。

### 4.2 Gasperini validation

Gasperini CRISPR screen 被作为外部验证，但当前已经被暴露使用过，因此未来不能再作为 untouched confirmatory set。

现有结果：

- Nasser-domain overlap：23,126 evaluable pairs；
- positives：400；
- targeted DHS elements：2,098；
- 3D-RPFM gene model AUPRC：0.1706；
- ABC AUPRC：0.1771；
- AUPRC 差值 95% CI：[-0.0314, 0.0156]；
- log loss 优于 ABC，但 AUPRC 未优于 ABC。

预注册增益门槛要求 AUPRC 和 log loss 同时改善且 CI 排除 0。当前未满足。

### 4.3 Phase 4b domain-aware selective assignment

Phase 4b 引入：

- full-query reconstruction；
- deterministic coverage gate；
- robust-scaled kNN domain gate；
- leakage-safe OOF discrimination。

但 frozen 状态为：

```text
diagnostic_only_not_identifiable
```

原因：

- Fulco calibration/discrimination 可识别性不足；
- 只有 12 个 development queries 满足 discrimination eligibility；
- calibration set 正负类数量远低于预设门槛；
- TAP-seq K562 confirmation overlap 不足，且结果未支持优于 ABC；
- blood-trait inference 全部 out-of-domain。

## 5. GWAS/LD 与 Phase 5 pilot 状态

当前 frozen 30-locus pilot 使用：

- primary LD/fine-mapping：Broad/PolyFun UKBB British blocks；
- sensitivity LD/fine-mapping：1000G 30× GRCh38 EUR；
- 内部统一 GRCh38；
- UKBB GRCh37 LD manifest 通过 adapter 转换到 GRCh38；
- 1000G 当前仅作为 `sensitivity_only`，不能产生 formal high-confidence calls。

### 5.1 SuSiE/LD 层结果

失败归因审计显示：

- primary loci passing：29/30；
- primary passing signals：54；
- SuSiE convergence rate：1.000；
- passing-signal CS purity median：0.919；
- retained alpha mass median：约 1.0；
- lambda stability 良好：
  - alpha cosine median：0.999997；
  - PIP Spearman median：0.997306；
  - top-50 Jaccard median：0.961；
  - CS Jaccard median：1.0。

结论：

```text
Primary Broad/PolyFun SuSiE/LD layer is not the dominant failure point.
```

但 1000G sensitivity reference 失败严重：

- 28/30 loci converged；
- 0/30 passed LD QC；
- frequent failures：allele-frequency mismatch、Z-LD inconsistency、insufficient overlap。

这会阻止正式 cross-reference high-confidence calls，但不是当前 assignment collapse 的主因。

### 5.2 Platelet + Lymphocyte pilot

Phase 5 blood pilot 已完成端到端运行：

- assessed loci：30；
- primary eligible loci：29；
- primary signals：54；
- matched sensitivity signals：45；
- provisional stability pass：18 或 22，取决于 Phase 4b rerun 版本定义；
- formal high-confidence calls：0。

所有概率分布均通过 production mass conservation audit：

- maximum mass error：`2.220446049250313e-16`；
- negative probability count：0；
- non-finite probability count：0；
- assignment component product error：0。

主要问题不是 inference 公式实现，而是大部分质量被 Phase 4/4b gate 推到 `UNASSIGNED`。

## 6. 当前困境：失败归因

### 6.1 不是主要失败点：概率公式和代码实现

当前 v1 的数学公式在工程上是正确执行的：

- `R_k(v,g)` 和 `U_k(v)` 的质量守恒成立；
- `alpha` 与 `PIP` 已分离；
- retained alpha mass 语义已修正；
- `UNASSIGNED` 质量与 reason codes 已分离；
- threshold 不改变概率；
- cell support 不改变 gene probability。

因此，不能把当前失败归因于简单 bug 或质量守恒错误。

### 6.2 不是主要失败点：primary SuSiE/LD

Broad/PolyFun primary LD/SuSiE 层在 30-locus pilot 中基本可用。虽然第二 LD reference 1000G 当前失败，影响正式 robustness claim，但 primary layer 本身不解释 assignment mass collapse。

### 6.3 主要失败点 1：训练标签不能识别目标对象

当前 Fulco/Gasperini 标签本质上是 element-gene perturbation labels。它们回答的问题类似：

> 在特定实验细胞状态中，扰动某个 regulatory element 是否影响某个 gene？

但 v1 试图回答的问题更复杂：

> 在真实 GWAS signal 中，某个 variant 的 fine-mapping alpha 质量应分配给哪个 gene，或者应作为 unresolved/UNASSIGNED？

两者之间缺少关键桥梁：

- variant→element 的实验标注不足；
- query-level candidate gene set 没有完整 assay；
- negative labels 只在 assayed non-hit 上成立；
- K562 element-gene labels 不能校准 blood-trait variant-gene assignment；
- 现有 labels 不能支持 calibrated abstention probability。

因此，目前最多能训练/验证 element-gene ranking 的一部分能力，不能充分识别 variant-gene assignability。

### 6.4 主要失败点 2：K562 到 blood trait 的 domain shift

Phase 4b 发现，血液性状 inference query 基本全部 out-of-domain：

- inference queries 中没有被分类为 in-domain；
- domain support 接近 0；
- median combined assigned mass 约 `0.000112`；
- domain gate 是主要限制分量。

对比不同 gate：

| Gate | Median assigned mass |
|---|---:|
| conditional ranking only, `a=1` | 1.000000 |
| coverage only | 0.271995 |
| domain only | 0.000433 |
| legacy gate | 0.012595 |
| combined Phase 4b gate | 0.000112 |

解释：

- gene ranking 本身可以输出集中分布；
- coverage 会降低一部分 assigned mass；
- 真正造成几乎全 `UNASSIGNED` 的是 domain support collapse；
- 这不是可靠的生物学结论，而是训练域不匹配警告。

### 6.5 主要失败点 3：候选基因集合爆炸

当前 `G(v)` 把 contact、PCHi-C、ABC、±1Mb distance-only 候选合并为一个全局 softmax。失败归因显示：

- Fulco candidate-count p95/p99：10/13；
- inference variants 超过 Fulco p99 的比例：100%；
- full vs supported-only top-gene agreement：0.259；
- supported-only median TV distance：0.864；
- 42/54 signals 的 supported-only TV > 0.5。

这说明：

- 训练时 query 的候选规模远小于 inference；
- distance-only candidates 对 softmax 影响过大；
- evidence-supported candidates 与 rescue candidates 不应放在同一竞争层；
- global softmax 的统计语义不稳定。

### 6.6 主要失败点 4：multiplicative gate 语义不可辨识

v1/Phase 4b 将多个分量相乘：

```text
a_v = a_coverage * a_discrimination * a_domain
```

这种形式工程上简单，但统计上存在问题：

- coverage 反映数据可用性；
- discrimination 反映模型能否在候选中区分正负；
- domain support 反映 inference query 是否类似训练域；
- 这三者不是同一个概率事件；
- 其中部分分量在现有标签下不可识别；
- 相乘会让任一弱分量把所有 assigned mass 压到近 0。

因此，v2 应把这些分量拆开报告，除非有足够数据证明它们可以联合校准为同一个可解释概率。

### 6.7 主要失败点 5：尚未证明优于 ABC

Gasperini 结果显示：

- log loss 优于 ABC；
- AUPRC 没有优于 ABC；
- grouped bootstrap AUPRC CI 跨 0；
- TAP-seq overlap 不足且 selective-vs-ABC 为负。

因此当前不能宣称：

- 3D-RPFM 优于 ABC；
- selective assignment 优于 ABC；
- PIP×ABC 已被击败；
- v1 已达到方法学论文性能门槛。

## 7. 对论文创新性的影响

当前项目仍有方法学论文潜力，但论文定位必须调整。

### 7.1 可保留的创新点

1. GWAS fine-mapping signal 与 regulatory-path evidence 的严格表契约。
2. SuSiE component alpha retained-mass 语义修正。
3. alpha 与 PIP 分离，避免常见 fine-mapping downstream 混淆。
4. build-independent LD adapter 和 LD-reference sensitivity 设计。
5. diagonal shrinkage 策略及 LD QC 后解释分级。
6. variant-element-gene-context path graph 的可审计构建。
7. `UNASSIGNED` mass 与 reason codes 分离。
8. threshold only for call sets，连续概率不被阈值污染。
9. cell support 作为 exploratory conditional support，而非过度宣称。
10. 系统性失败归因和 claim-safe reporting。

### 7.2 暂时不能作为论文主张的点

1. 当前不能宣称性能优于 ABC。
2. 当前不能宣称真实数据 variant-gene assignment probability 已校准。
3. 当前不能宣称 K562 training 可迁移到 blood-trait inference。
4. 当前不能正式生成 high-confidence call set。
5. 当前不能把 `UNASSIGNED` 解释为生物学无靶点概率。
6. 当前不能宣称 cell-specific triplet posterior。

### 7.3 方法学论文的可能定位

如果不引入新标签，论文更适合定位为：

> 一个可复现、可审计、claim-safe 的 GWAS regulatory path assignment framework，并展示现有公开 perturbation labels 对 variant-gene assignment 的不可识别性。

如果引入新标签并重构 v2 成功，论文可以重新定位为：

> 一个基于 fine-mapping signal、3D regulatory evidence 和 task-matched perturbation labels 的 selective gene assignment 方法，并在预注册基准上优于 ABC/PIP×ABC。

## 8. v2 应该重构的数学对象

### 8.1 不建议继续沿用的对象

不建议继续把下面对象直接作为主概率：

```text
R_k(v,g) = alpha_qc[k,v] * a_v * r(g|v)
U_k(v)   = alpha_qc[k,v] * (1-a_v)
```

原因不是公式计算错误，而是 `a_v` 当前不可识别。若没有 task-matched labels，`a_v` 只能是 heuristic confidence 或 diagnostic score，不能是 calibrated assignment probability。

### 8.2 建议 v2 分离三个对象

#### 对象 A：conditional gene ranking

问题定义：

> 给定 variant、candidate set 和 regulatory evidence，在可分配前提下，对 candidate genes 排序。

形式：

```text
r_tier(g | v, tier) = softmax(score_tier(v,g) / tau_tier)
```

特点：

- 可以用 element-gene perturbation labels 支持；
- 可以与 ABC、distance、PIP×ABC 做 ranking 对比；
- 不需要把 unavailable evidence 强行解释成 probability of no target。

#### 对象 B：evidence-tiered unresolved mass

问题定义：

> 当前证据属于 direct 3D/ABC support、promoter rescue、distance-only rescue，还是 unsupported/missing？

可能形式：

```text
pi_tier(v) = P(tier | evidence coverage, source support, query domain)
```

或更保守地作为非概率分级：

```text
direct_supported
promoter_rescue
distance_rescue
unsupported
out_of_domain
```

特点：

- 不把所有候选放进一个 softmax；
- 不把 distance rescue 与 direct perturbation-supported candidates 等价竞争；
- 更适合解释 path graph candidate explosion。

#### 对象 C：selective assignment / abstention

问题定义：

> 在给定 query 下，模型是否应该输出 assignment call，还是 abstain？

形式上可以是 selective prediction：

```text
call(v) = 1[confidence(v) >= threshold]
```

但在没有可靠校准数据前，不应称为 biological probability。

可以报告：

- abstention score；
- assignment confidence；
- domain support；
- coverage support；
- candidate ambiguity；
- entropy；
- missingness；
- source consistency。

### 8.3 v2 signal-level输出的保守替代

v2 可保留 SuSiE signal conditioning：

```text
alpha_qc[k,v]
```

但将 downstream 输出拆成：

```text
alpha_qc[k,v] * r_direct(g|v)
alpha_qc[k,v] * r_rescue(g|v)
alpha_qc[k,v] * unresolved_score(v)
```

其中 direct/rescue/unresolved 不一定一开始就要求共同组成一个校准概率 simplex。只有在新标签支持联合校准时，才恢复完整概率声明。

## 9. v2 所需新标签

### 9.1 理想标签类型

理想数据需要满足：

1. multi-context，不只 K562；
2. 每个 query 有完整或近完整 candidate gene assay；
3. assayed non-hit 可作为负例；
4. perturbation unit 能映射到 variant-proximal element 或 credible-set variant context；
5. 包含 positive、negative、missing 的清晰定义；
6. 有 untouched external validation；
7. 有足够 multi-candidate queries，能评价 ranking 和 abstention。

最关键的是“complete-query candidate assays”。没有它，就无法判断模型 abstain 是否正确，也无法校准 `UNASSIGNED` 或 selective assignment。

### 9.2 可用标签应回答的问题

| 需要识别的对象 | 需要什么标签 |
|---|---|
| element-gene ranking | assayed element-gene hit/non-hit pairs |
| variant-element projection | variant perturbation、MPRA、base editor、CRE saturation 或 variant-overlapping perturbation |
| candidate gene completeness | 同一 query 下多个候选 gene 是否都被 assayed |
| assignability / abstention | query-level 是否存在至少一个 true target，且候选全集足够完整 |
| domain transfer | 多 cell type / tissue / disease-relevant context perturbation |
| calibrated probability | independent calibration set，正负类数量足够且 domain matched |

### 9.3 现有 Fulco/Gasperini 的作用边界

Fulco/Gasperini 仍有价值，但边界必须明确：

- 可用于 element-gene model 的训练或再验证；
- 可用于 path feature sanity check；
- 可用于 ABC baseline 对比；
- 不能单独校准 variant-gene assignment probability；
- 不能单独支持 blood-trait cross-context inference；
- Gasperini 已暴露，不应再作为 untouched confirmatory evidence。

## 10. 给外部 AI/同事的头脑风暴问题

### 10.1 标签层面

1. 是否存在公开的 multi-context perturbation 数据，满足 complete-query candidate gene assay？
2. 是否有比 Fulco/Gasperini 更适合 variant-gene assignment 的 CRISPR、MPRA、Perturb-seq、TAP-seq、eQTL perturbation benchmark？
3. 是否可以构建半监督或弱监督标签，使其明确只支持 ranking，而不伪装成 calibrated assignment？
4. 是否能从 eQTL fine-mapping、colocalization、QTL perturbation 或 allele-specific expression 构建 task-matched validation set？
5. 是否有血液细胞特异的 perturbation 数据，能支持 Platelet/Lymphocyte/IBD Tier 1A/1B？

### 10.2 数学对象层面

1. v2 主 estimand 应该是 gene ranking、selective assignment、unresolved mass，还是 tier-specific path score？
2. `UNASSIGNED` 是否应从概率对象降级为 abstention decision 或 unresolved score？
3. evidence tiers 是否应形成 hierarchical model，而不是单一 global softmax？
4. coverage、domain support、candidate ambiguity 是否应该作为 separate diagnostics，而不是乘进 `a_v`？
5. 如何设计不依赖完整 calibrated posterior 但仍能做方法学论文比较的 objective？

### 10.3 候选集合层面

1. direct 3D/ABC support、promoter-proximal rescue、distance-only rescue 应如何分层？
2. distance-only candidate 是否只应在 direct tier 为空或低覆盖时启用？
3. PCHi-C、ABC、contact、cCRE、promoter 的冲突证据应如何组合？
4. 如何避免 promoter degree 和 assay depth 驱动虚假优势？
5. 如何设计 enhancer-swap、degree-preserving、distance-matched negative controls？

### 10.4 评价层面

1. 如果缺少完整 curated trait gene labels，GWAS trait-level benchmark 应报告什么 proxy，而不误称 false-positive rate？
2. 方法学论文最低成功门槛是否应设为 perturbation-domain improvement over ABC，而非 trait-level curated label improvement？
3. PIP×ABC、ABC、distance、nearest、L2G、cS2G、TGFM、cTWAS 应如何在 overlap-mandatory 框架下公平比较？
4. 如果第二 LD reference 失败，应如何定义 provisional stability，而不产生正式 high-confidence calls？

## 11. 建议的 v2 路线图

### Step 1：冻结 v1 为 diagnostic framework

保留 v1 当前产物：

- LD-to-SuSiE contract；
- path graph builder；
- toy/prod infer；
- Phase 4b diagnostic model；
- failure attribution report；
- blood-trait pilot；
- claim-safe reporting。

不要继续通过阈值调节强行制造 high-confidence calls。

### Step 2：设计 v2 estimand

建议先选择较保守、可识别的主对象：

```text
Tier-aware conditional gene ranking with selective abstention diagnostics
```

而不是：

```text
Calibrated variant-gene-cell posterior
```

### Step 3：重构 candidate universe

从单一 `G(v)` 改为 evidence-tiered universe：

1. direct_supported：contact/PCHi-C/ABC/cCRE 有直接支持；
2. promoter_rescue：promoter-proximal 或 TSS rescue；
3. distance_rescue：±1Mb 或 nearest/distance fallback；
4. unsupported/out_of_domain：证据缺失或域外。

不同 tier 不应默认共用一个 softmax denominator。

### Step 4：寻找或构建新标签

优先寻找：

- blood/immune context perturbation；
- multi-candidate complete-query CRISPRi/CRISPRa；
- variant-proximal regulatory perturbation；
- MPRA + target gene readout；
- Perturb-seq/TAP-seq with target gene panels；
- independent untouched validation set。

若无法获得，则 v2 论文应定位为 framework + identifiability analysis，而非性能优越方法。

### Step 5：重新定义 benchmark

最低要求：

- ABC 是 primary baseline；
- distance/nearest 是 mandatory baseline；
- PIP×ABC 只在有 GWAS PIP 的上下文中评估；
- improvement 必须同时在 AUPRC 和 log loss 上优于 ABC，且 grouped bootstrap CI 排除 0；
- trait-level false assignment 只能称 proxy，除非 curated labels 完整。

### Step 6：只在满足门槛后恢复概率声明

只有当 task-matched calibration set 足够大，并且外部验证通过时，才可重新称：

```text
calibrated assignment probability
```

否则使用：

```text
assignment confidence
abstention score
unresolved mass
tiered regulatory-path support
```

## 12. 对同事/AI 智能体的简短任务说明

如果把本报告交给其他 AI 或同事，可以让他们分别回答以下任务：

1. 数据检索任务：寻找满足 complete-query、多 context、assayed non-hit、可映射到 regulatory element/gene 的公开 perturbation 数据。
2. 数学建模任务：提出 v2 estimand，避免把不可识别的 `a_v` 伪装成 calibrated probability。
3. 候选集合任务：设计 tiered candidate universe，解决 distance-only candidate explosion。
4. 评价协议任务：设计在缺少完整 trait labels 时仍然公平比较 ABC/PIP×ABC 的 benchmark。
5. 论文定位任务：判断当前项目最稳妥的 manuscript claim boundary。

## 13. 当前最重要的决策

项目不应停止。当前软件框架和失败归因本身有价值，但如果目标是方法学论文，下一步必须补上统计识别缺口。

建议当前主线改为：

```text
寻找/构建新标签
→ 重构 v2 数学对象
→ 重构 tiered candidate universe
→ 重新训练 ranking 与 selective abstention
→ 用 untouched external data 验证是否优于 ABC
→ 再决定是否恢复 calibrated probability 或 high-confidence call claim
```

在此之前，v1 应被描述为：

> 一个可复现、可审计、带有严格 claim boundary 的 regulatory-path assignment diagnostic framework。

而不是：

> 一个已经校准且性能优越的 variant-gene fine-mapping 方法。
