# E1 项目全局代码审计报告

**审计日期**：2026-03-31（以仓库当前状态为准）  
**审计范围**：`src/`（含 `data`、`model`、`generation`、`segmentation`、`perturbation`、`evaluation`、遗留 `cptp_e1/`）、`scripts/`、`configs/`、`docs/` 中与 E1 相关的协议与实验说明。  
**目标**：评估逻辑闭环、字段一致性、冗余与风险；**不**包含 E2/E3、多模型、router/probe 扩展设计。  
**说明**：本报告为静态审计结论；未做全量运行时压测。

---

## 执行摘要（必读）

### 整体评价

项目**可运行、主链路（GSM8K → 主轨迹 → 切分 → 候选 → rollout → 分叉标注 → 统计/报告）在代码层面基本闭环**，核心模块（`generation`、`segmentation`、`perturbation`、`evaluation`）职责相对清晰。  
但存在三类**结构性张力**：

1. **双轨实现**：顶层 `src/` 下的真实 E1 管线与 `src/cptp_e1/` 的「占位脚手架」并存，且 `scripts/e1/run_e1.py` 仍指向占位流程，**极易误导维护者与自动化脚本**。
2. **协议与实现漂移**：`docs/e1_protocol.md` 定义的 **CPTP-strong** 与代码中的 **`cptp_strong_v1`（命运翻转版）** 不是同一概念；`schema.py` 与 `bifurcation_labeler` 输出字段名也不完全对齐。
3. **统计层口径不统一**：同一「位置」概念在 `compute_e1_summary` 与 `compute_cptp_position_summary` 中使用**不同归一化公式**；`cptp_density` 的分母在「全量步」与「仅抽样步」场景下含义不同，**跨 run 对比需格外谨慎**。

**结论**：适合**继续专注 E1 实验与迭代**，但应在**不重写架构**的前提下，优先统一 **协议字段命名、strong 定义、位置归一化公式、run 元数据**，否则论文级结论与跨脚本对比存在**可解释性风险**。

---

## A. 项目结构与模块职责

### A.1 目录与职责

| 区域 | 主要职责 | 清晰度 |
|------|----------|--------|
| `src/data/` | GSM8K 加载、`schema.py` 字段约定 | 清晰；**schema 与部分实现未完全同步** |
| `src/model/` | `ModelService` HTTP 客户端、greedy/续写候选 | 清晰；与业务强耦合 |
| `src/generation/` | 主轨迹 prompt 与单样本生成 | 清晰 |
| `src/segmentation/` | `raw_response` → `parsed_steps`、前缀拼接 | 清晰；文档与实现对齐较好 |
| `src/perturbation/` | candidate 生成、rollout 聚合 | 清晰 |
| `src/evaluation/` | 答案抽取/规范化、分叉标注、E1 统计与绘图 | 功能集中；**统计与协议定义存在多处需对齐的口径** |
| `src/cptp_e1/` | 占位 pipeline（loader/generation/segmentation/eval 占位） | **与真实 E1 重复命名空间，易造成混淆** |
| `scripts/` | CLI 入口、测试、统计报告 | 脚本多，**隐式依赖 `PYTHONPATH=src`** |
| `configs/` | `e1_pilot.yaml` 与 pilot 敏感性、`e1_default.yaml` 占位 | pilot 配置与协议对齐；**default 与真实脚本未完全打通** |

### A.2 职责重叠与「名字不同」的重复

- **`src/cptp_e1/` vs `src/` 顶层模块**：前者是**占位串联**（`cptp_e1/pipeline/e1.py` 的 `run_e1_placeholder`），后者是**实际可用的 E1 实现**。二者在语义上都叫「E1」，但**不是同一套代码路径**。
- **答案末尾提取**：`data/gsm8k_loader.py` 中 `_extract_final_after_hashes` 与 `evaluation/answer_extractor.py` 中 `_extract_after_hashes` **逻辑同类**（最后一次 `####` 行），属于**重复实现**（风险：未来一处修改另一处忘记）。
- **JSONL 读写**：`evaluation/e1_statistics.py` 的 `load_bifurcation_jsonl` 等与 `bifurcation_labeler.load_main_trajectory_index` 等**模式重复**（逐行 `json.loads`）。

### A.3 脚本与模块的重复

- **闭环冒烟**：`scripts/e1/test_e1_closed_loop.py` 内联了「主轨迹 → 切分 → 候选 → rollout → 标注」全流程，与 `scripts/e1/run_main_trajectory.py` 等分步脚本 **能力重叠**，但**不是同一套参数/落盘路径**（便于调试 vs 分步生产）。
- **统计**：`scripts/e1/run_e1_statistics.py` 薄封装 `e1.evaluation.e1_statistics` + `e1_plotting.py`，职责清晰。

### A.4 结构维护风险

- **无顶层 `src/pipeline/` 与 `src/utils/`**（用户问题中列出，但仓库中不存在）；**真实编排分散在多个 `scripts/`**。
- **`cptp_e1` 若继续保留**而不加文档说明，会长期造成「哪条是官方路径」的争议。

### A.5 建议清单（结构）

| 类型 | 建议 |
|------|------|
| **保留** | `src/data/schema.py`、`docs/e1_protocol.md`、`src/generation/main_trajectory.py`、`src/segmentation/step_segmenter.py`、`src/perturbation/*`、`src/evaluation/bifurcation_labeler.py` + `e1_statistics.py`、**主脚本链**（`run_main_trajectory.py` 等） |
| **合并** | 将「答案 `####` 行提取」**统一**到 `evaluation/answer_extractor.py`（或 `data` 仅调用 evaluation），`gsm8k_loader` 只做 gold 侧解析 |
| **删除**（或强烈降级） | **二选一**：要么删除/归档 `src/cptp_e1/` 占位，要么在 `README` 顶部明确标注「仅历史占位，勿用于实验」；**至少**应修改 `scripts/e1/run_e1.py` 的说明，避免与真实入口混淆 |
| **暂不处理** | 大规模「单一 Pipeline 类」重构；**未**要求前不建议把 `test_e1_closed_loop` 与分步脚本强行合并 |

---

## B. 端到端数据流检查

### B.1 链路概览（真实可用路径）

```
GSM8K 文件
  -> gsm8k_loader.load_gsm8k -> GSM8KSample（sample_id, question, gold_*）
  -> main_trajectory.run_main_trajectory_for_sample
  -> main_trajectory JSONL 行（无 parsed_steps）
  -> step_segmenter.add_parsed_steps_to_record
  -> segmented JSONL（含 parsed_steps, segment_mode）
  -> candidate_step_generator.generate_candidate_steps_at_index
  -> rollout_generator.collect_rollouts_for_step
  -> bifurcation_labeler.build_label_row_from_rollout_dict
  -> bifurcation JSONL（可选再由 run_bifurcation_labeling 从磁盘 JSON 聚合）
  -> e1_statistics + e1_plotting + run_e1_statistics._write_report
```

### B.2 数据流审计表

| stage_name | input_files | output_files | key_fields_in | key_fields_out | possible_risks |
|------------|-------------|--------------|---------------|----------------|----------------|
| GSM8K 加载 | `*.json` / `*.jsonl` | 内存 | `question`/`question_zh`、`answer`/`answer_zh` | `sample_id`, `question`, `gold_answer_raw`, `gold_answer_normalized` | `sample_id` 生成规则若与外部数据不一致，join 失败 |
| 主轨迹 | 内存样本 | `main_trajectories.jsonl` | `question`, gold | `prompt`, `raw_response`, `final_answer_*`, `gold_answer`, `is_correct` | 无 `protocol_version`；**模型非确定性** |
| Step 切分 | 主轨迹行 | `segmented_trajectories.jsonl` | `raw_response` | `parsed_steps[]`（`step_id/step_text/...`）, `segment_mode` | 不同 `segment_mode` 下**同 step_index 文本不同** |
| Candidate | segmented 行 | `candidate_steps.jsonl`（冒烟） | `parsed_steps`, `original_prompt`, `top_k` | `candidates[]`, `assistant_prefix` | `top_k` 为**候选条数**；与 logprob token 无关 |
| Rollout | candidate 行 | `rollouts.jsonl` + `rollouts/<sid>/step_*.json` | `parsed_steps`, `candidates`, `gold` | `candidate_rollouts[]`, `full_rollout_text`, `final_answer_normalized` | `user_prompt_for_prefix` 必须与原主轨迹一致 |
| 分叉标注 | rollout bundle + 主轨迹行 | `bifurcation.jsonl` | `candidate_rollouts`, 主轨迹 `final_answer` | `bifurcation_label`, `candidate_answers`, `cptp_strong_v1`, flip 字段 | **与协议 `cptp_strong` 定义不一致** |
| 统计 | `bifurcation.jsonl` + `segmented` + 可选 `main` | `results/.../summary*.json` 等 | 同上 | 多份 summary | **同目录覆盖**、**分母口径**、**位置公式不一致** |
| 报告 | 上述 summary | `report/report.json`, `report.md` | 汇总 JSON | `aliases` + `raw` | 仅 `report.json` 含 `generated_at_utc`；**summary 文件本身无 run_id** |

### B.3 JSONL schema 与字段命名

- **一致**：`sample_id` 贯穿；`step_index` 在 rollout 与标注中一致；`parsed_steps` 结构在切分与 rollout 间一致。
- **易混**：
  - **`step_id` vs `step_index`**：`schema` 中 rollout 同时出现 `step_id` 与 `step_index`；`collect_rollouts_for_step` 把 `parsed_steps[step_index].step_id` 写入 `step_id`（通常与 index 一致），**统计层在位置汇总时优先 `step_index` 否则回退 `step_id`**（见 `e1_statistics.compute_cptp_position_summary`）。
  - **`gold_answer` vs `gold_answer_normalized`**：主轨迹用 `gold_answer` 存规范化值（来自 loader 的 normalized 字段）；`rollout` 用 `gold_answer_normalized`。**含义可理解但命名易混淆**。
- **协议要求但未稳定写出**：`protocol_version` 在多数 JSONL **未出现**；`cptp_weak`/`cptp_strong` 在 `bifurcation_labeler` 输出中**未按协议写 `cptp_weak`/`cptp_strong`**（测试脚本手写 `cptp_weak`）。

### B.4 前缀 / candidate / rollout 拼接

- **唯一来源**：`segmentation.step_segmenter.steps_to_prefix` + `candidate_step_generator.build_assistant_prefix_before_step` + `rollout_generator.build_assistant_prefix_through_candidate`。
- **续写**：`ModelService.continue_from_prefix`（需 `user_prompt_for_prefix` 与主轨迹一致）。
- **风险**：若某脚本用 `question` 而非 `prompt` 作为 user 侧上下文，会**隐性漂移**（`rollout_generator` 已正确使用 `original_prompt`）。

### B.5 默认路径依赖

- 多个脚本默认 `outputs/main_trajectories/main_{split}.jsonl`、`outputs/rollouts` 等；**适合交互使用，不适合无参批处理**（需明确 `--out`）。

---

## C. 逻辑正确性与潜在 bug

### C.1 答案抽取与规范化

- **文件**：`evaluation/answer_extractor.py`、`evaluation/answer_normalizer.py`。
- **行为**：无 `####` 时从**最后一句**取**最后一个数值**；可能误抓**非最终结论的数**（中等风险）。
- **规范化**：`normalize_numeric_answer` 与 `answers_equal` 处理 float 近似；**格式差异**（如 `18` vs `18.0`）在规范化后应一致。

### C.2 Step 切分

- **文件**：`segmentation/step_segmenter.py`。
- **可逆性**：文档说明 `steps_to_prefix` 与「非空行拼接」在**取满若干 step** 时一致；超长行拆片用 `""` 拼接还原，**设计上有明确约束**。
- **过碎/过粗**：依赖 `max_tokens_per_step` 与 `segment_mode`；**换行少**时单步可能过长并被字窗切分。

### C.3 Candidate 生成

- **文件**：`perturbation/candidate_step_generator.py`、`model/model_service.py`。
- **`top_k`**：候选**条数**；`generate_step_candidates_with_scores` 的 `top_k` 与 `max_tokens` 分离，**未与 token top-k 混淆**（实现上）。
- **`stop_on_newline`**：默认 `False`，与注释一致；若改为 `True` 易截断（已在注释中说明）。

### C.4 Rollout

- **文件**：`perturbation/rollout_generator.py`。
- **是否续写**：`continue_from_prefix(prefix_through)`，`full` = prefix + continuation，**不是重新从题干 full generate**（前提是 `ModelService` 后端行为符合 chat 续写语义）。

### C.5 分叉与 strong/weak

- **文件**：`evaluation/bifurcation_labeler.py`。
- **weak**：`bifurcation_label == 1`（与协议一致）。
- **strong**：
  - **协议**（`docs/e1_protocol.md` 第 6 节）：与主轨迹 `final_answer_normalized` **不同**的候选答案存在等（含主答案为空时的退化条件）。
  - **代码**：`cptp_strong_v1` = weak + `deviation_from_original_path` + **存在 flip 方向**（`correct_to_wrong` / `wrong_to_correct`）。
  - **结论**：**这是协议与实现的关键不一致点（严重）**；报告与论文中必须**明确命名**（例如「协议 strong」vs「flip-strong v1」）。

### C.6 统计

- **文件**：`evaluation/e1_statistics.py`。
- **同一轮 run**：若输入文件来自同一 `outputs/...` 目录，则一致；**若手动混用**不同目录的 bifurcation 与 segmented，**会静默错误**。
- **density 分母**：`cptp_density = (# bifurcation_label==1) / len(bifurcation_rows)`。**bifurcation rows 仅覆盖「被测步」**（如冒烟只测前 N 个可用步），**不是**「每题全步数」——与「全量步 CPTP 密度」**不同**。
- **sample-level**：`compute_sample_level_risk_summary` 使用主轨迹 `is_correct`；若主轨迹缺失则跳过并计数（**已 WARN**）。

### C.7 绘图

- **文件**：`evaluation/e1_plotting.py`。
- **一致性**：图直接来自**当次** `compute_e1_summary` 的 dict；**不**单独读旧目录；**风险**：若 `run_e1_statistics` 对同一 `out_dir` 重复运行，**覆盖** PNG/CSV。
- **与 position 不一致**：位置直方图在 `render_e1_figures` 使用 `cptp_normalized_positions`（来自 `compute_e1_summary`，**step_id/total_steps**），而 `render_cptp_position_figures` 使用 `compute_cptp_position_summary` 的另一套公式（见 **D 节**）。

---

## D. 冗余与重复实现

| duplicated_logic | where_it_appears | why_it_is_risky | suggested_single_source_of_truth |
|------------------|------------------|-----------------|----------------------------------|
| `####` 行抽取 | `data/gsm8k_loader.py`、 `evaluation/answer_extractor.py` | 规则分叉时 gold/pred 不一致 | 统一至 `answer_extractor`（gold 侧可薄封装） |
| JSONL 行读取 | `e1_statistics.py`、`bifurcation_labeler.py` 等 | 重复样板代码 | 小型 `utils/jsonl.py`（read_lines / write_lines）**可选** |
| 输出目录推导 | `run_e1_statistics._derive_out_dir_from_outputs_path`、`run_closed_loop_and_report` | 路径规则散落 | 单一 `paths.py` 函数（**小改动**） |
| 「位置」归一化 | `compute_e1_summary` vs `normalized_step_position` | **指标不可比** | 单一函数 + 文档固定一种定义 |
| strong CPTP 定义 | 协议、`cptp_strong_v1` 实现 | **结论语义冲突** | 协议字段 `cptp_strong` 与代码 `cptp_strong_v1` **命名分离并文档化** |

---

## E. 一致性与可复现性

| 项 | 现状 | 缺口 |
|----|------|------|
| 唯一 `run_id` | 闭环默认 `outputs/closed_loop_smoke/<timestamp>` 目录可视为**隐式 run_id** | **无**显式 UUID；**未**写入各 summary JSON |
| 各 summary 元数据 | `report.json` 含 `generated_at_utc`、`out_dir` | `summary.json` 等**无**统一 `run_id` / `inputs` 哈希 |
| 配置快照 | **无**自动写入 `results/.../run_config.json` | 协议 §9 建议的字段**未系统化落盘** |
| seed | `test_e1_closed_loop` 可设 `random.seed` | **不保证**服务端可复现；**未**写入产物 |
| 输入文件版本 | 无数据集哈希 | 数据变更难追溯 |
| final_report | `report/report.md` + `report.json` | **好**；但依赖上游 summary **是否同源** |

**旧结果污染风险**：同一 `results/.../out_dir` 重复运行 `run_e1_statistics.py` 会**覆盖**同路径文件；**不会**自动混入旧 bifurcation，除非**用户传错路径**。

**最小必要改动（不改架构）**：在 `run_e1_statistics` 写出 `report.json` 时，**额外**写入 `inputs: {bifurcation_jsonl, segmented_jsonl, main_trajectory_jsonl}` 的**绝对路径**与可选 **sha256**；在 `summary.json` 顶层增加 `run_id`（等于 `out_dir` 名或用户传入）。

---

## F. 代码风格与工程质量

| 级别 | 示例 |
|------|------|
| **严重** | 协议 `cptp_strong` 与 `cptp_strong_v1` 语义不一致；位置归一化两套公式 |
| **中等** | 无统一 run 元数据；`cptp_e1` 占位与真实入口混淆；大段逻辑在脚本与模块间重复 |
| **轻微** | 类型注解覆盖不全；部分脚本依赖人工看日志；magic number（如 `max_step_tokens` 上下界） |

---

## G. 输出汇总（按用户要求）

### G.1 最严重点（建议标红）

1. **`cptp_strong`（协议）与 `cptp_strong_v1`（代码）定义不同** — 直接影响「strong CPTP」结论含义。  
2. **位置归一化**：`cptp_normalized_positions`（`step_id/total_steps`）与 `compute_cptp_position_summary`（`step_index/(total_steps-1)`）**不一致**。  
3. **CPTP density 分母**：`n_step_records` 为「标注行数」= 实际被测步数；**全量步扫描**与**抽样步**不可混比。  
4. **双轨入口**：`cptp_e1` 占位 vs 真实脚本 — **维护与文档风险**。  
5. **可复现元数据**：协议 §9 建议的 `run_id`、配置快照、git commit 等**未在产物中系统化**。

### G.2 最值得立即修复的 5 点（最小、非重构）

1. 在文档与 `report.md` 中**明确区分**「协议 strong」与「`cptp_strong_v1`」，并在 `summary_flip_metrics.json` 的 `strong_definition` 字符串中**引用协议章节**（避免读者误读）。  
2. **统一**位置指标：要么只保留一种，要么在图表标题与 summary 中**同时标注公式**并分字段命名（如 `norm_pos_vA` / `norm_pos_vB`）。  
3. `run_e1_statistics` 写出 `inputs` 路径（及可选 hash）到 `report.json` / `summary.json`。  
4. `README` 顶部增加「**官方入口脚本列表**」并**废弃或重命名** `run_e1.py` 的误导性描述。  
5. `bifurcation_labeler` 输出补齐协议字段 **`cptp_weak`**（或文档声明「由下游派生」），避免与 `schema` 不一致。

### G.3 可删除 / 合并的模块/文件（建议）

| 动作 | 对象 |
|------|------|
| **合并或抽取** | `gsm8k_loader` 与 `answer_extractor` 的重复 `####` 提取逻辑 |
| **归档或删除** | `src/cptp_e1/`（若确认无外部依赖）；至少 **禁用** `scripts/e1/run_e1.py` 作为「主入口」 |
| **保留** | `evaluation/e1_statistics.py`、`bifurcation_labeler.py`、`step_segmenter.py`、`candidate_step_generator.py`、`rollout_generator.py` |

### G.4 建议保留不动的部分

- **核心算法模块**（切分、候选、rollout、分叉标注）**整体保留**，除非协议变更。  
- **`docs/e1_protocol.md` 作为规范来源** — 修改应走版本号而非静默改代码。  
- **分步脚本**（`run_main_trajectory.py` 等）适合生产与调试，**不必**为「优雅」强行合成一个巨型 pipeline。

### G.5 分优先级修复计划

| 优先级 | 内容 |
|--------|------|
| **P0** | 澄清 **strong** 两套定义；澄清 **位置** 两套公式；统计输出中注明 **density 分母**含义 |
| **P1** | 增加 **run 元数据**（输入路径、时间、可选 git/hash）；**README** 入口说明；`cptp_e1` 去混淆 |
| **P2** | 抽取 JSONL 读写小工具；合并 `####` 提取；为关键函数补测试与类型 |

---

## 最小修复清单（避免过度工程）

1. **文档**：在 `docs/e1_protocol.md` 或 `README` 增加「实现字段：`cptp_strong_v1` ≠ 协议 `cptp_strong`」的一节（3–5 行即可）。  
2. **统计**：在 `compute_e1_summary` 与 `compute_cptp_position_summary` 的 JSON 输出中增加 **`normalization_formula` 字符串字段**（避免读图误解）。  
3. **`run_e1_statistics`**：写 `inputs` 到 `report.json`（已有 `raw`，可扩展为显式 `input_files`）。  
4. **`scripts/e1/run_e1.py`**：改名为 `run_e1_placeholder.py` 或在文件头注释 **大写 WARNING**。  
5. **可选**：`bifurcation_labeler` 增加 `cptp_weak: bool(bif==1)` 字段以匹配 `schema`。

---

## 附录：关键文件索引

| 主题 | 路径 |
|------|------|
| 字段约定 | `src/data/schema.py` |
| 协议 | `docs/e1_protocol.md` |
| 主轨迹 | `src/generation/main_trajectory.py` |
| 切分 | `src/segmentation/step_segmenter.py` |
| 候选 / rollout | `src/perturbation/candidate_step_generator.py`, `rollout_generator.py` |
| 标注 | `src/evaluation/bifurcation_labeler.py` |
| 统计 | `src/evaluation/e1_statistics.py`, `e1_plotting.py` |
| 统计 CLI | `scripts/e1/run_e1_statistics.py` |
| 占位 pipeline | `src/cptp_e1/pipeline/e1.py`, `scripts/e1/run_e1.py` |

---

*本报告由代码审计生成；若后续代码变更，请同步更新本文件或作废版本号。*
