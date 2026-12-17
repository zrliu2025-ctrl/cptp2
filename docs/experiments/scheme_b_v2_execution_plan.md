# CPTP 方案 B（V2）执行计划

状态：已启动；所有 V2 产物写入 `outputs/v2/`，不得修改冻结 V1 目录。

## 阶段 0：冻结与审计

- 统一报告：`docs/experiments/frozen_baselines/20260824/existing_e1_e2_e3_results_20260824.md`
- SHA-256：`docs/experiments/frozen_baselines/20260824/existing_e1_e2_e3_results_20260824.sha256`
- 验收：18 个关键文件全部 `OK`。

## 阶段 1：数据快照

- GSM8K train：1,500
- GSM8K validation：300（来自官方 train，和训练样本零重叠）
- GSM8K official test：1,319
- MATH-500 test：500，仅作测试
- 快照：`outputs/v2/data/20260824T061259Z/`
- 验收：train/validation/test sample overlap 全为 0。

## 阶段 2：离线独立特征验证

- 特征只使用 question、prefix、step text、position；明确忽略 rollout、label、entropy/gap。
- V1 冻结标签上的开发结果：AUROC 0.7472，AUPRC 0.2563（正例率约 0.0756），概率种类 593；证明无同源特征时仍有弱至中等预测信号，但校准 ECE 0.3338，需改进。
- 产物：`outputs/v2/pilot_independent_probe/20260824T061259Z/`。

## 阶段 3：200 题 Scheme-B Pilot

- Train 160、Validation 40，均来自 GSM8K official train。
- 生成一次冻结 Solo，排除答案步骤；同一轨迹用于标签、Probe和E3。
- Pilot 标签 top-k=3；正式规模再提高到8。
- 当前运行：`outputs/v2/scheme_b_pilot/20260824T061806Z/`。
- 模型不可用时每300秒重试，不写伪结果。

### Pilot门槛

1. trajectory fingerprint 对齐率100%；
2. 最终答案步骤进入候选集的数量为0；
3. train/validation sample overlap=0；
4. 独立Probe AUPRC至少达到正例率的2倍；
5. Validation Risk Budget-10%的净修正不低于Random Budget-10%均值；
6. API错误无未解决样本。

## 阶段 4：规模复验

Pilot通过后运行400 train + 100 validation、top-k=8，检查：

- K=3与K=8标签一致性；
- Probe AUPRC、Brier、ECE；
- Risk/Random/Entropy等10%预算；
- Fixed First、Fixed Middle、Label Oracle、Full Collaboration；
- token、调用数、P50/P90/P95延迟。

## 阶段 5：正式实验

锁定特征、模型、预算和prompt后：

1. GSM8K train 1,500 + validation 300训练/选预算；
2. GSM8K official test 1,319只运行一次固定主方案；
3. GSM8K训练的Probe零样本迁移到MATH-500；
4. 若取得MATH train，再增加领域内训练；MATH-500始终禁止训练和调参；
5. Random Budget-10%运行20个种子；协作模型运行3个种子；
6. paired bootstrap按sample_id聚类，McNemar并进行多重比较修正。

## 正式策略

- Solo model-3
- Solo model-6
- Risk Budget-10%（主方法）
- Random Budget-10%
- Entropy Budget-10%
- Fixed First All
- Fixed Middle All
- Label Oracle
- Full Collaboration

## 成本口径

端到端成本必须拆分：Solo + feature + Probe + collaboration。V1的协作阶段token不得作为总成本。当前rollout entropy/gap仅保留为高成本oracle上界。
