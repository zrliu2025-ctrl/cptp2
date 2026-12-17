# CPTP实验数据总整理与论文分析

## 1. 数据口径与证据层级

本报告只汇总冻结实验与纯离线分析，不重新训练、不调用模型、不依据测试结果调参。论文应按以下层级使用证据：

1. **主结果**：GSM8K官方test，n=1319，冻结协议，10%预算。
2. **跨域结果**：MATH-500，n=500，零样本迁移；主要解释为跨域故障恢复与输出鲁棒性。
3. **补充验证**：额外GSM8K同域零重叠300题；用于检查方向一致性，不作为显著复现。
4. **开发实验**：400/100划分；只用于协议选择、Probe训练与机制分析，不作为最终性能主张。
5. **Utility干预试验**：训练3594 trials、验证900 trials；用于训练和诊断Utility Probe。

## 2. 数据与实验完整性

- 开发阶段总计500题，训练/验证为400/100，样本重叠为0。
- Boundary Probe与Utility Probe均排除了最终答案步骤，特征不使用标签rollout统计。
- GSM8K官方test包含1319条冻结Solo轨迹；MATH-500包含500条；补充集包含300条且与此前实验样本重叠为0。
- 冻结主测试与补充实验API错误均为0。
- 等成本10%策略：GSM8K调用132/1319，MATH-500调用50/500，补充集调用30/300。
- Risk-Guarded和Full不是等调用成本策略，只能作为探索性或上界/失败对照。

## 3. E2：Probe能力

### Boundary Probe

- 测试行数605，来自100个未见样本。
- AUROC=0.8421，AUPRC=0.6617，F1=0.5421。
- 正例率为91/605=15.04%，因此AUPRC明显高于基线。
- ECE=0.1745，说明排序能力较强，但概率校准仍不理想。

结论：Boundary Probe能够识别高风险推理边界，适合作为候选筛选器，但不能直接代表“协作一定有益”。

### Utility Probe

- 验证集Gain正例14/300=4.67%，Damage正例5/300=1.67%。
- Gain AUROC=0.6255，AUPRC=0.0690。
- Damage AUROC=0.5207，AUPRC=0.0503。
- Top-10%步骤的离线realized net均值为-0.0222，而全体步骤为0.0189。

结论：Utility标签极度稀疏，Probe只能提供弱排序信号，不能主张精确的步骤级因果效用预测。方法贡献应表述为风险约束的预算选择，而不是高精度Utility estimation。

## 4. E3主结果：GSM8K官方测试

- Solo：92.798%（约1224/1319）。
- Boundary Risk：93.632%，W2R=16、R2W=5、净修正+11。
- Utility-Aware：93.707%，W2R=12、R2W=0、净修正+12。
- Random 10 seeds：均值93.010%，95% t-CI [92.780%, 93.240%]。
- Full：92.418%，W2R=56、R2W=61、净修正-5。

Utility-Aware相对Solo提高0.910个百分点，exact McNemar p=0.000488；14项全局Holm校正后p=0.006348，95% paired bootstrap CI为[0.455, 1.440]个百分点。该结果是论文最可靠的主要证据。

机制上，Boundary Risk获得更多修复（16次），但造成5次R2W；Utility-Aware修复12次且R2W=0。二者说明Utility模块的主要价值是**损害控制**，而不是最大化修复数量。

## 5. 跨域结果：MATH-500

- Solo：82.2%。
- Boundary Risk：83.8%，净修正+8。
- Utility-Aware：83.4%，净修正+6。
- Random 10 seeds：均值82.60%，95% t-CI [82.40%, 82.80%]。
- Full：45.4%，净修正-184。

Boundary Risk相对Solo提高1.6个百分点，原始McNemar p=0.0386，但全局Holm p=0.3472，校正后不显著。

MATH-500的Solo严格`####`格式仅446/500。严格格式子集上的Solo准确率为92.15%，Boundary Risk为91.70%；非严格54题中Boundary Risk修复了10题。故总体提升主要反映输出格式/解析与故障恢复，不应解释为跨域数学推理能力显著提升。

Full准确率降至45.4%，其中112题因limit exit失败、138题为正常或其他R2W。这说明无条件持续协作可能引入上下文膨胀、终止失败和错误覆盖。

## 6. 300题同域补充验证

- Solo：93.00%。
- Utility-Aware：93.33%，W2R=2、R2W=1、净修正+1。
- Boundary Risk：93.00%，W2R=4、R2W=4、净修正0。
- Random均值：93.37%，95% CI [93.04%, 93.69%]。
- Full：93.00%，W2R=15、R2W=15、净修正0。

Utility-Aware相对Solo只有+0.33个百分点，McNemar p=1；相对Random均值为-0.03个百分点。该补充集只有21个Solo错误，可修复事件稀少，统计功效有限。它支持“净修正方向非负”，但不支持“稳定显著优于Random”。

## 7. 成本与效率

- GSM8K Utility-Aware使用150,399个增量token，12个净修正，约12,533 token/净修正。
- GSM8K Boundary Risk约14,924 token/净修正；Entropy约20,198。
- Utility-Aware在等调用策略中兼具最高准确率、零观察R2W和较好的token效率。
- Risk-Guarded在GSM8K调用263次、MATH-500调用67次，超过标准预算，不能作为公平主比较。
- Full在GSM8K使用1,330,266个增量token却净修正-5；MATH-500使用1,139,691个增量token且净修正-184。

注意：token均为E3增量token，不包含冻结Solo准备成本。

## 8. 论文能够支持的结论

### 强结论

1. 在GSM8K官方测试上，Utility-Aware在10%样本调用预算下显著优于冻结Solo。
2. Utility-Aware观察到R2W=0，说明显式考虑damage有助于控制负向干预。
3. Full collaboration并不可靠，选择性协作在准确率与成本上都更合理。

### 中等强度结论

1. Boundary风险可以识别可修复位置，但高失败风险不等于高干预效用。
2. Utility与Risk仅有有限选择重叠：GSM8K Jaccard=0.217，表明两者并非同一信号。
3. Boundary信号比Utility信号具有更好的跨域迁移性。

### 只能作为限制或探索性观察

1. Utility-Aware未在300题补充集上显著优于Random。
2. MATH-500总体提升受到格式和解析因素影响。
3. Utility Probe不能被描述为精确因果效用预测器。
4. 当前实验不能证明对任意模型对、任意领域的普适性。

## 9. 推荐论文主线

论文不宜围绕“高精度Utility Probe”展开，而应围绕以下命题：

> 失败检测与有益干预是两个不同问题。预算化模型协作不仅需要识别高风险推理边界，还必须约束协作造成的负向翻转。

建议贡献写成：

1. 将逐步模型协作形式化为具有非对称修复/损害的预算化干预决策。
2. 提出Boundary Risk与Damage-Aware Utility联合选择机制。
3. 建立统一的W2R、R2W、Net、调用与token成本评测协议。
4. 实证说明无条件协作可能无效甚至灾难性失败，而选择性协作能以10%预算获得更好的风险—收益权衡。

## 10. 结果章节建议结构

1. Experimental setup and frozen protocol
2. Main results on GSM8K
3. Repair–damage decomposition
4. Cross-dataset transfer on MATH-500
5. Same-domain held-out validation
6. Cost efficiency
7. Probe quality and label sparsity
8. Failure analysis and limitations

## 11. 总体判断

数据完整、统计口径基本严谨，足以开始论文写作。主结果应集中在GSM8K官方test；MATH-500作为跨域鲁棒性与失败模式证据；300题补充集作为边界验证。当前最需要做的是收敛主张、完善相关工作和图表，而不是重新调参或重跑冻结测试。
