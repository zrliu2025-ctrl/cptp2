# CPTP 现有 E1/E2/E3 实验结果冻结报告

生成日期：2026-08-24  
用途：在启动方案 B（V2）前固化现有实验事实。本文档及配套 SHA-256 清单只描述既有产物；后续实验不得修改、移动、删除或覆盖这些目录。

## 1. 冻结产物

- E1/E2 pipeline：`outputs/pipeline_runs/20260408T112612Z/`
- E3 Pilot：`outputs/e3/runs/20260819T032649Z/`
- E3 V1 重复实验：
  - `outputs/e3/runs/20260819T051511Z_r1/`
  - `outputs/e3/runs/20260819T064210Z_r2/`
  - `outputs/e3/runs/20260819T080950Z_r3/`
- E3 campaign：`outputs/e3/repeated/20260819T051511Z/`

关键文件哈希记录在同目录的 `existing_e1_e2_e3_results_20260824.sha256`。后续优化只能写入新的 V2 时间戳目录。

## 2. E1 结果

实验设置：GSM8K test 500 题，model-3，newline 分段。

| 指标 | First-N 主运行 | All-step 补充运行 |
|---|---:|---:|
| Solo 样本数 | 500 | 500 |
| Solo 正确数/准确率 | 463 / 92.6% | 463 / 92.6% |
| 可解析答案 | 500 | 500 |
| 总轨迹步骤（含答案行） | 3,469 | 3,469 |
| 平均步骤数 | 6.938 | 6.938 |
| 被分析非答案步骤 | 1,496 | 2,969 |
| 候选 rollout | 4,488 | 8,907 |
| bifurcation 正例步骤 | 96（6.42%） | 159（5.36%） |
| strong flip 步骤 | 84 | 128 |
| 含 bifurcation 的样本 | 66（13.2%） | 77（15.4%） |
| correct→wrong 步骤 | 53 | 73 |
| wrong→correct 步骤 | 49 | 86 |

结论：局部推理变化确实可能改变最终答案；早期步骤的分叉比例略高。每步只有 3 个候选，适合机制验证，不适合作为精确风险概率估计。

## 3. E2 结果

### 3.1 标签

| 标签组合 | 步骤数 |
|---|---:|
| boundary=0, fate=0 | 3,254 |
| boundary=1, fate=1 | 184 |
| boundary=1, fate=0 | 31 |
| boundary=0, fate=1 | 0 |

- 总步骤：3,469；样本：500。
- boundary 正例：215（6.20%），涉及 95 个样本。
- fate-critical 正例：184（5.30%），涉及 90 个样本。
- 原始候选 rollout：10,407；过滤后有效候选：8,000。
- 数据中包含 500 个最终答案步骤，其中 7 个 boundary 正例、5 个 fate 正例。

### 3.2 Probe 划分与指标

- group-by-sample 划分；train/test sample overlap=0。
- Train：400 样本、2,774 步、138 正例（4.97%）。
- Test：100 样本、695 步、46 正例（6.62%）。

| Accuracy | Precision | Recall | F1 | AUROC | AUPRC |
|---:|---:|---:|---:|---:|---:|
| 99.57% | 93.88% | 100% | 96.84% | 99.74% | 93.98% |

混淆矩阵：TP=46、TN=646、FP=3、FN=0。

### 3.3 重要限制

Probe 特征 `step_entropy`、`top1_top2_gap` 与标签来自同一批候选 rollout 正确性分布：3,253 个普通负例恰为 entropy=0、gap=1，184 个 fate 正例全部具有非零 entropy；全数据只有 4 种 entropy 和 3 种 gap，测试预测也只有 4 种概率。因此上述近完美指标属于“同源 rollout 统计重构标签”，只能作为 rollout-risk upper bound，不能证明无需 rollout 的低成本在线 Probe。

## 4. E3 结果

实验设置：E2 held-out 的 100 个 sample_id；model-3 主模型、model-6 协作模型；三轮共享 Solo 指纹 `1c8bab8fb42183551f589bb0d12f126469d0c1ce97911857b51733f77eb1efb5`；API 错误总数 0。

| 策略 | 平均严格准确率 | 相对 Solo | 平均净修正 | 协作覆盖 |
|---|---:|---:|---:|---:|
| Solo | 92.00% | — | 0 | 0% |
| Fixed First | 96.33% | +4.33pp | +4.33 | 100% |
| Offline Risk，阈值 0 | 95.00% | +3.00pp | +3.00 | 65% |
| Offline Risk，阈值 ≥0.1 | 95.00% | +3.00pp | +3.00 | 10% |
| Boundary/Fate Oracle | 95.00% | +3.00pp | +3.00 | 17% |
| Random（15 seeds） | 94.67% | +2.67pp | +2.67 | 100% |
| Heuristic | 94.00% | +2.00pp | +2.00 | 100% |
| Fixed Middle | 93.67% | +1.67pp | +1.67 | 100% |
| Full Collaboration | 93.67% | +1.67pp | +1.67 | 100% |

Random 15 seeds：均值 94.67%，标准差 2.12pp，范围 91%–99%。Full Collaboration 实际协作覆盖 100%，平均每题 1.327 次，正常结束率 100%，上限退出率 0。

### 4.1 协作阶段增量成本（每 100 题）

| 策略 | 协作调用 | 总增量 token | 每个净修正 token |
|---|---:|---:|---:|
| Risk 0.1 | 10 | 8,397 | 2,799 |
| Oracle | 17 | 16,692 | 5,564 |
| Risk 0 | 65 | 51,465 | 17,155 |
| Fixed First | 100 | 82,751 | 19,096 |
| Random | 100 | 97,672 | 36,627 |
| Full Collaboration | 132.7 | 97,051 | 58,231 |

该成本不包含 Solo 初始生成和 E2 的约 10,407 次候选 rollout，不能称为端到端总成本。

### 4.2 E2/E3 对齐

- sample_id 一致，但 E3 后续重新生成了 Solo 轨迹。
- 65/100 样本可严格全步骤对齐；35/100 存在某种轨迹不一致。
- E2 test 中有 23 个带正标签的样本：17 个在 E3 中严格对齐，6 个正例无法对齐。
- Oracle 互斥分组：positive_aligned=17、positive_unaligned=6、no_positive_aligned=55、no_positive_with_alignment_failure=22。

## 5. 既有数据可用性结论

- E1：可作为推理分叉机制和案例证据。
- E2 标签：可作为 rollout 风险定义和上界。
- E2 Probe：不能作为独立低成本预测的核心证据。
- E3 Fixed/Random/Full：可作为协作策略与成本 Pilot。
- E3 Risk：只能表述为 offline rollout-risk trigger；正式低成本 CPTP 结论需要 V2。
- 三轮使用相同 100 个样本，不能当作 300 个独立样本。

## 6. V2 方案 B 的不可变约束

1. 不修改上述任何冻结产物。
2. GSM8K train 用于 Probe 训练/验证，官方 test 仅用于最终测试。
3. MATH train 用于领域训练/验证，MATH-500 仅用于最终测试。
4. E1/E2/E3 使用同一冻结轨迹及指纹。
5. 标签 rollout 与 Probe 特征来源独立。
6. 排除最终答案步骤。
7. Validation 锁定阈值；Test 不扫描最优阈值。
8. 正式比较采用等预算 Random/Entropy 基线。
9. 成本同时报告 feature、Probe、collaboration 与端到端成本。
