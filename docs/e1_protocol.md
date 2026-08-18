# E1 实验协议（冻结版 v1）

本文档为 **E1：单模型推理中认知相变点（CPTP）存在性** 的**实验定义与数据结构**规范。后续实现须严格遵循；**不包含** E2/E3、多模型协作、router/probe 等扩展。

**版本**：`e1_protocol_version: "1.0"`（与 `configs/e1_pilot.yaml` 中 `protocol.version` 对齐）

---

## 1. 主轨迹（main trajectory）定义

**主轨迹**指：在固定 **user prompt 模板** 与 **解码策略（greedy）** 下，模型对单条题目生成的**完整 assistant 回复**，以及从中抽取的**最终答案**与**判分结果**。

| 概念 | 冻结定义 |
|------|----------|
| 输入 | 一条数据集样本：至少含 `sample_id`、`question`、金标答案字段（见 `src/data/schema.py` 中 `GSM8KSample`）。 |
| 生成 | **单模型**、单次请求；**greedy**（温度 0 或等价）；最大生成长度由配置 `main_trajectory.max_tokens` 给定。 |
| 输出文本 | 记为 `raw_response`：模型返回的**完整** assistant 字符串（含推理过程与末行答案格式）。 |
| 答案抽取 | 从 `raw_response` 按 E1 约定抽取 `final_answer_raw`，再经数值规范化得到 `final_answer_normalized`（与实现中 `answer_extractor` / `answer_normalizer` 一致）。 |
| 正确性 | `is_correct`：`final_answer_normalized` 与 `gold_answer_normalized` 在规范化意义下相等。 |

**主轨迹 JSONL** 一行 = 一个样本的上述记录；**不包含** `parsed_steps`（切分在下游产物中完成）。

---

## 2. Step 切分（segmentation）定义

**Step** 是对 `raw_response` 的**有序切分**得到的片段序列，用于标定「第几步」进行扰动。

| 项 | 冻结定义 |
|----|----------|
| 输入 | 主轨迹记录中的 `raw_response`（及可选 `max_tokens_per_step` 等上限）。 |
| 模式 `segment_mode` | 枚举，至少包含：`newline`、`newline_plus_sentence_split`（语义见实现，但**产物字段**须与本协议第 7 节一致）。 |
| 单步结构 | 每个 step 为带 `step_id`（0-based 连续）、`step_text`、`line_idx` 等字段的对象（见 schema）。 |
| 前缀函数 | `steps_to_prefix(steps[:k])`：前 `k` 个 step 按约定拼接成 assistant **前缀**，与实现中 `segmentation` 模块一致；**扰动点**处的「步前前缀」记为 `assistant_prefix_before_step`（用于跨粒度对齐指纹）。 |

**切分不改变** `raw_response` 原文；不同 `segment_mode` 下**同一 `step_index` 对应的文本片段可能不同**，分析时须用 `prefix_fingerprint` 或协议规定的键谨慎对齐。

---

## 3. Candidate step（候选步）定义

在给定样本、给定 **当前步下标** `step_index` 时，从模型**额外采样**得到的、用于**替换**该步 `step_text` 的候选内容。

| 项 | 冻结定义 |
|----|----------|
| 输入 | `question`、`original_prompt`（与主轨迹一致）、`parsed_steps`、`current_step_index`。 |
| 输出 | 至多 `top_k` 条候选，每条含 `candidate_id`（0-based）、`candidate_text`（替换该步后的步文本）。 |
| 生成策略 | 由配置给定（如 `stop_on_newline`、`strip_thinking` 等）；**须在运行日志中记录**（见第 9 节）。 |

候选步**不单独占一条「最终 E1 结果 JSONL」**，而是嵌入 rollout 记录或中间调试文件；若写出独立文件，字段名须与 schema 一致。

---

## 4. Rollout 定义

**Rollout** 指：在 assistant 状态为「主轨迹前 `step_index-1` 步 + **某条 candidate 作为第 `step_index` 步**」的前提下，用**同一模型、同一 greedy 续写策略**生成后续内容，直到满足停止条件，并抽取**该条 rollout 的规范化最终答案**。

| 项 | 冻结定义 |
|----|----------|
| 单条 candidate rollout | 含 `candidate_id`、`candidate_text`、`full_rollout_text`（或等价）、`final_answer_raw`、`final_answer_normalized`、`is_correct_against_gold`（对 gold 是否一致）。 |
| 聚合 | 同一 `(sample_id, step_index)` 下对 `top_k` 个 candidate 各做一次 rollout，写入**一条 rollout 聚合记录**（见第 7 节 `rollout_bundle`）。 |

---

## 5. Bifurcation label（分叉标签）定义

在给定 `(sample_id, step_index)` 与一组 candidate rollout 的**规范化最终答案**列表 `candidate_answers`：

| `bifurcation_label` | 条件 |
|---------------------|------|
| `0` | 去重后**至多 1 种**规范化答案（含全空视为同类时的处理与实现一致）。 |
| `1` | 去重后 **≥2 种**不同规范化答案。 |

空串参与比较规则与 `answer_normalizer` 一致；若需与数值等价类对齐，**一律**先对每项执行 `normalize_numeric_answer`。

**说明**：此为**操作化分叉**，不直接等价于「语义上真正的相变」；强/弱 CPTP 见第 6 节。

---

## 6. CPTP-weak 与 CPTP-strong

二者均在 **单模型、单主轨迹、单 `(sample_id, step_index)`、单 `segment_mode`、单 `top_k` 配置** 下判定。

| 术语 | 定义 |
|------|------|
| **CPTP-weak** | 该位置 `bifurcation_label == 1`（即候选 rollout 的规范化最终答案存在**至少两种**不同取值）。 |
| **CPTP-strong** | 同时满足：**(1)** CPTP-weak；**(2)** 去重后的规范化答案集合中，**至少有一个**与主轨迹该题上的 `final_answer_normalized` **不同**（表明存在「与主路径终点不一致」的分叉支路）。若主轨迹最终答案为空，则 strong 退化为：CPTP-weak 且去重集合中存在**两个非空且互异**的规范化答案。 |

**统计口径**：论文级「CPTP 计数」须在协议或附录中声明使用的是 **weak** 还是 **strong**；默认报告二者可同时给出（`cptp_weak`、`cptp_strong` 布尔字段见 schema）。

---

## 7. 输出 JSONL schema（冻结字段名）

以下键名**全项目统一**；未列出的扩展字段可追加，但**不得**与同义重复键并存。

### 7.1 `main_trajectory`（主轨迹，一行一样本）

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `sample_id` | string | 是 | |
| `question` | string | 是 | |
| `prompt` | string | 是 | 实际发给模型的 user 侧全文 |
| `raw_response` | string | 是 | 模型完整回复 |
| `final_answer_raw` | string | 是 | 抽取未规范化 |
| `final_answer_normalized` | string | 是 | 规范化后 |
| `gold_answer` / `gold_answer_normalized` | string | 是 | 与 loader 一致 |
| `is_correct` | bool | 是 | |

### 7.2 `segmented_trajectory`（切分后主轨迹，一行一样本）

包含 7.1 中进入下游所需字段，且至少包含：

| 字段 | 说明 |
|------|------|
| `parsed_steps` | `list[ReasoningStep]`，见 `src/data/schema.py` |
| `segment_mode` | 字符串枚举 |

可选：`protocol_version`。

### 7.3 `bifurcation`（分叉标注，一行一 `(sample_id, step_index)` 或等价）

| 字段 | 说明 |
|------|------|
| `sample_id` | |
| `step_id` | 与 `parsed_steps[step_index].step_id` 对齐 |
| `step_index` | 0-based |
| `assistant_prefix_before_step` | 字符串 |
| `prefix_fingerprint_sha256_16` | 前缀 UTF-8 的 SHA256 十六进制前 16 位 |
| `bifurcation_label` | 0 或 1 |
| `num_distinct_answers` | int |
| `distinct_answer_set` | 规范化答案字符串列表（稳定排序） |
| `candidate_answers` | 与 rollout 顺序对齐 |
| `cptp_weak` | bool，等于 `bifurcation_label==1` |
| `cptp_strong` | bool，按第 6 节 |
| `original_path_answer` / `gold_answer` / `original_path_correct` | 用于分析 |

### 7.4 `rollout_bundle`（单步多候选聚合，可选独立文件或嵌入 bifurcation 上游）

| 字段 | 说明 |
|------|------|
| `sample_id` | |
| `step_index` | |
| `parsed_steps` | 切分结果快照 |
| `candidate_rollouts` | 列表，元素为单 candidate rollout 记录 |

### 7.5 `pilot_sensitivity_report`（敏感性汇总，单 JSON 文件）

| 字段 | 说明 |
|------|------|
| `config_path` | |
| `protocol_version` | 与本文档版本一致 |
| `segment_modes` | |
| `top_k_values` | |
| `step_indices` | |
| `jaccard_*` / `cross_mode_*` | 见实现；含义须在附录中解释 |

---

## 8. Pilot 默认超参数（冻结默认值）

以 `configs/e1_pilot.yaml` 为准；此处为**规范副本**。

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `segment_modes` | `newline`, `newline_plus_sentence_split` | 至少跑两种粒度 |
| `top_k_values` | `[2, 3, 5]` | 敏感性扫描；主表可固定 `reference_top_k` |
| `step_indices` | `[2]` | 0-based；Pilot 只观察一步 |
| `max_tokens_per_step` | `50` | 单步过长时的切分窗口相关 |
| `rollout_max_tokens` | `2048` | 单次续写上限 |
| `reference_top_k_for_mode_comparison` | `3` | 跨 `segment_mode` 对比密度时固定 k |

模型端：`model_id` 与 `models_json` 路径由配置给出；**须在日志中记录**解析后的 endpoint 与 `model_id`。

---

## 9. 必做日志字段（每次运行）

每次可复现实验运行须至少记录（JSON 或结构化日志一行一条）：

| 字段 | 说明 |
|------|------|
| `run_id` | UUID 或时间戳+短哈希 |
| `protocol_version` | 如 `1.0` |
| `script_name` | 入口脚本名 |
| `config_path` | 使用的 YAML 绝对路径或相对仓库根路径 |
| `git_commit` | 若可用；否则 `"unknown"` |
| `model_id` | 配置中的模型 id |
| `model_endpoint_host` | 脱敏后的 host 或占位（勿提交完整密钥） |
| `greedy` | `true` |
| `segment_mode` | 当前运行（若多模式则多条或列表） |
| `top_k` | 整数 |
| `step_indices` | 列表 |
| `started_at` / `finished_at` | ISO8601 |
| `exit_code` | 整数 |

---

## 10. 人工抽查样例格式

每条抽查记录**建议**存为 JSON（或 JSONL 一行一条），便于与主表 join：

```json
{
  "audit_id": "uuid-or-run_id-sample_id-step_index",
  "sample_id": "string",
  "step_index": 0,
  "segment_mode": "newline",
  "protocol_version": "1.0",
  "main_final_answer_normalized": "string",
  "gold_answer_normalized": "string",
  "bifurcation_label": 0,
  "cptp_weak": false,
  "cptp_strong": false,
  "distinct_answer_set": [],
  "raw_response_excerpt": "前 500 字…",
  "assistant_prefix_excerpt": "前 300 字…",
  "reviewer_id": "匿名或编号",
  "verdict": "agree_protocol | disagree_protocol | needs_clarification",
  "comment": "自由文本"
}
```

`verdict` 用于核对操作化定义是否与人工判断一致；**不**作为训练标签自动回灌，除非另开协议。

---

## 与代码的对应关系

| 文档概念 | 代码位置（实现须对齐） |
|----------|------------------------|
| 字段名与 TypedDict | `src/data/schema.py` |
| Pilot 默认配置 | `configs/e1_pilot.yaml` |
| 历史简述 | `docs/experiment_e1.md`（非规范正文） |

**变更流程**：修改本协议须递增 `protocol_version`，并在 `schema.py` 顶部常量同步更新。
