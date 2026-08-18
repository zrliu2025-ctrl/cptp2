# E1 / E2 标签协议说明

本文档固定 **E1 分叉标签** 与 **E2 边界 / 命运标签** 的定义边界，供复现实验、对照代码与撰写论文时使用。实现细节以源码为准；口径冲突时以本文与对应模块 docstring 为准。

---

## 1. E1：`bifurcation_label` 与 `cptp_weak`

### 1.1 输入来源

- 来自 **`collect_rollouts_for_step`** 写出的 rollout 聚合结构（JSON / JSONL 中的一行对象）：字段 `candidate_rollouts` 为列表，每条含 `final_answer_normalized`（及对错等元数据）。
- 构造行时通常由 **`e1.evaluation.bifurcation_labeler.build_label_row_from_rollout_dict`** 完成，并可传入对应题的 **主轨迹行**（`main_trajectory_row`）以填充金标、原路径答案及派生指标。

### 1.2 判定规则（`bifurcation_label`）

1. 从各候选 rollout 取出 `final_answer_normalized`，先 `strip`，再对**非空串**做 **`normalize_numeric_answer`**（例如统一 `18` 与 `18.0`），得到候选答案列表。
2. 在**规范化后的字符串**上做集合去重，得到 distinct 个数 `num_distinct`。
3. **`bifurcation_label = 1`** 当且仅当 **`num_distinct >= 2`**；否则为 `0`。

**空答案的处理**：空串经过规范化后仍为空串；**空串作为 distinct 集合中的一个元素参与计数**。因此可能出现：部分候选答案为空、部分非空，若去重后存在「空」与「非空」两种字符串，则 **`num_distinct >= 2`，`bifurcation_label = 1`**。

### 1.3 `cptp_weak`

- 在闭环脚本中，在写出 bifurcation 行时常设 **`cptp_weak = (bifurcation_label == 1)`**，与 E1 统计里常用的「弱 CPTP / 答案分叉」表述一致。
- 具体字段名以各 JSONL 行为准；语义上 **`cptp_weak` 依附于上述 `bifurcation_label` 规则**。

### 1.4 语义小结

- **E1 标签回答的问题是**：在同一推理步、同一扰动设定下，**多条续写路径的「规范化最终答案」是否出现不少于两种**（**含空串作为一种答案字符串**）。
- **它不等价于**「模型内部状态分叉」或「数值上完全不同的数学对象」的完整刻画；仅为 **答案层面的可操作定义**。

---

## 2. E2：`boundary_label`

### 2.1 输入来源

- 来自 **E2 边界标注流水线**：对 `segmented_trajectories.jsonl` 中每一步，经 **lookahead 采样**（候选步 + rollout）得到该步上的 **`CandidateRollout` 列表**。
- 标签由 **`e2.boundary_labeler`** 中 **`compute_distinct_answer_count` / `compute_boundary_label`** 等与之一致的一套函数计算，并写入 **`boundary_labels.jsonl`**（`StepBoundaryRecord`）。

### 2.2 判定规则（`boundary_label`）

1. 取各 rollout 的 `final_answer_normalized`，`strip` 后得到字符串列表。
2. **仅保留 strip 后非空串** 参与去重计数，得到 **`distinct_answer_count`**：
   - 若无非空答案： **`distinct_answer_count = -1`**。
   - 若有非空答案：为**非空串集合的大小**。
3. **`boundary_label = 1`** 当且仅当 **`distinct_answer_count >= 2`**；否则为 `0`（含 `-1` 或 `1` 个非空答案的情形）。

**空答案的处理**：**空串 / `None` 不参与去重计数**；与 E1 不同，**空与非空不会单独构成「两种答案」**。

> **`distinct_answer_count = -1` 的读数说明（非 bug）**  
> **`distinct_answer_count = -1`** 表示该步的 `candidate_rollouts` 中**没有任何** `strip` 后非空的 `final_answer_normalized`，因此**无法形成有效答案簇**（无从比较「多种非空最终答案」）。  
> 按本协议此时记为**非边界步**：**`boundary_label = 0`**、**`fate_critical_label = 0`**。  
> 若 `candidate_rollouts` 仍非空但计数为 `-1`，通常表示各分支 rollout 存在而**最终答案抽取结果全空**（例如未产出可解析的 `####` 行等），与「计数实现错误」无关。

### 2.3 语义小结

- **E2 `boundary_label` 回答的问题是**：在同一步的多条 rollout 中，**是否存在至少两种互不相同的非空规范化最终答案**（答案多样性 / 答案边界）。

### 2.4 与 E1 的核心区别（必读）

| 维度 | E1 `bifurcation_label` | E2 `boundary_label` |
|------|------------------------|---------------------|
| 空答案是否参与「多种答案」 | **参与**（空串可算一种 distinct） | **不参与**（仅非空去重） |
| 数值规范化 | 对候选答案做 `normalize_numeric_answer` 后再 distinct | 实现与协议以 `boundary_labeler` 为准；口径为**非空串**上的分叉判定 |
| 数据来源 | E1 闭环或 rollout 脚本产出的 bundle | E2 在 segmented 上**独立** lookahead（不一定复用 E1 同一次 API 结果） |
| 步覆盖 | 由 E1 的 step 选择策略决定（如 `first_n` / `scan` 等） | 由 E2 标注配置决定（如每题前缀连续步等） |

因此：**即使两步都「看起来在标分叉」，数值也不可混用。**

---

## 3. E2：`fate_critical_label`

### 3.1 定义思路

- 仍在 **仅非空** 的 `final_answer_normalized` 上工作：空串 / `None` **不进入任何答案簇**。
- 将**每个不同的非空规范化答案**视为一簇；每簇内收集各 rollout 的 **`is_correct`**（相对金标）。
- **`fate_critical_label = 1`** 当且仅当至少满足其一：
  - **某一簇内** `is_correct` 取值**不一致**（同一最终答案既有对也有错）；或
  - **不同簇之间**「簇代表对错」**不完全相同**（例如一簇全对、另一簇全错）。
- 若无非空答案：**标签为 `0`**（与 `boundary_label` 在「无有效答案」时的处理方向一致，但 `boundary` 用 `distinct_answer_count=-1` 记录计数）。

### 3.2 为什么通常比 `boundary_label`「更严格」

- **`boundary_label` 只关心**最终答案字符串是否**至少两种非空**。
- **`fate_critical_label` 还关心**这些答案与**正确性**的关系：是否存在「同一答案却对错混杂」或「不同答案带来对错分叉」。
- 可能出现：**`boundary_label = 0` 但 `fate_critical_label = 1`**（例如仅一种非空答案，但该答案在不同 rollout 上对错不一致）；反之 **`boundary_label = 1` 时 `fate_critical_label` 也常为 1，但并非逻辑必然**，需以具体 rollout 为准。

---

## 4. E1 标签与 E2 标签能否当作同一指标？

### 4.1 结论（明确）

- **不能**将 E1 的 **`bifurcation_label` / `cptp_weak`** 与 E2 的 **`boundary_label` 或 `fate_critical_label`** 视为**同一指标**或**可直接横向数值对比的同一对象**。
- 原因包括：**空答案口径不同**、**数值规范化与字段路径可能不同**、**标注所用 rollout 与步集合可能不同**。

### 4.2 哪些场景可以做「趋势对照」

- **定性对照**：例如「E1 高 CPTP 密度区间」与「E2 高 boundary 步在轨迹上的位置」是否在叙述上**一致指向「易发生答案不确定的区段」**——可作为**讨论层**对照，需写明两侧定义。
- **方法对照**：同一 **shared** 扰动/续写代码路径下，**控制步集合与温度/greedy 等设置**后，分别计算两侧标签，观察**方向是否一致**；仍应避免**直接报告「同一数字」**。

### 4.3 哪些场景不能数值对比

- **论文表格中同一列混用** E1 与 E2 计数或比例。
- **用 E1 统计的 CPTP 率**直接声称等于 **E2 `boundary_label` 阳性率**。
- **在未对齐步集合与随机种子/API 结果**的情况下，对「同一样本同一步」比较两行标签而不加说明。

### 4.4 本项目默认 probe 监督目标

- 仓库默认将 **probe 训练主任务** 与一键流水线对齐为 **`fate_critical_label`**（详见 `configs/e2/e2_probe.json` 与 `scripts/run_e1_e2_pipeline.py`）。  
- **`boundary_label`** 仍保留在数据集中，并用于离线 trigger 中的 **boundary 命中率**；与 **fate** 命中率并列报告。

---

## 5. 相关代码索引（便于跳转）

| 概念 | 主要实现位置 |
|------|----------------|
| E1 `bifurcation_label` | `src/e1/evaluation/bifurcation_labeler.py` |
| E2 `boundary_label` / `fate_critical_label` | `src/e2/boundary_labeler.py` |
| E2 lookahead + rollout | `src/e2/lookahead_sampler.py`（复用 `shared/perturbation`） |
| Probe 行与两列标签 | `src/e2/probe_dataset.py`、`src/e2/schema.py` |

更完整的命令行入口与脚本角色见 **`docs/script_entry_guide.md`**。
