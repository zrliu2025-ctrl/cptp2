# 脚本入口说明（main / auxiliary / test / deprecated）

本文档说明 `scripts/` 下各脚本的**推荐用途**与在 **E1 / E2** 流程中的位置。分类标签：

- **main**：日常实验与端到端流水线推荐入口  
- **auxiliary**：合法工具链的一部分，用于分步跑、扩样、合并数据、分析报告等  
- **test / smoke**：组件测试或极简冒烟，**不**等同于生产实验主链  
- **deprecated**：历史占位，**不应用于真实验指标**

---

## 跨实验（E1 + E2）

| 脚本 | 分类 | 主要用途 | 推荐日常使用 | 流程位置 |
|------|------|----------|--------------|----------|
| `scripts/run_e1_e2_pipeline.py` | **main** | 单次 run 目录下：E1 闭环 →（可选）统计 → E2 标注 → probe 数据集 → 训练 → 离线 trigger | **推荐**作端到端复现 | 顶层编排；输出 `outputs/pipeline_runs/<UTC>/` 与 `pipeline_manifest.json` |

---

## E1

### main

| 脚本 | 主要用途 | 说明 |
|------|----------|------|
| `scripts/e1/test_e1_closed_loop.py` | **生产级 E1 闭环**（主轨迹 → 分步 → 候选 → rollout → bifurcation JSONL） | **文件名含 `test`，但实际是官方闭环实现**；`run_e1_e2_pipeline.py` 调用的即本脚本。参数规模可覆盖从小规模冒烟到正式采样。 |
| `scripts/e1/run_closed_loop_and_report.py` | 调用 `test_e1_closed_loop.py` 后接 `run_e1_statistics.py` | **推荐**需要统计与报告时的一键 E1。 |
| `scripts/e1/run_main_trajectory.py` | 仅生成主轨迹 JSONL | 分步流水线第一步。 |
| `scripts/e1/run_step_segmentation.py` | 仅做 step 切分 | 分步流水线第二步。 |
| `scripts/e1/run_rollout_from_candidates.py` | 候选 + rollout | 分步流水线第三段（与闭环内逻辑同源，共享 `shared/perturbation`）。 |
| `scripts/e1/run_bifurcation_labeling.py` | 从已有 rollout 目录生成 bifurcation JSONL | 分步流水线中替代「闭环内联写 bifurcation」的步骤。 |
| `scripts/e1/run_e1_statistics.py` | bifurcation + segmented（+ 可选 main）→ 统计与图表 | **E1 指标与图表的主入口**。 |

### auxiliary

| 脚本 | 主要用途 |
|------|----------|
| `scripts/e1/run_e1_minimal_closed_loop.py` | 极小预算快速通链（默认 2 题 × 少量步）；验证环境与 API |
| `scripts/e1/run_e1_pilot_sensitivity.py` | Pilot 敏感性（配置 `e1_pilot.yaml`） |
| `scripts/e1/inspect_gsm8k.py` | 检查 GSM8K 加载与字段 |
| `scripts/e1/inspect_step_segmentation.py` | 检查分步结果 |

### test / smoke

| 脚本 | 主要用途 |
|------|----------|
| `scripts/e1/test_answer_parsing.py` | 答案解析相关单测式脚本 |
| `scripts/e1/test_candidate_steps.py` | 候选步生成烟测 |
| `scripts/e1/test_model_interface.py` | 模型接口烟测 |

### deprecated

| 脚本 / 入口 | 主要用途 | 说明 |
|-------------|----------|------|
| `scripts/e1/run_e1.py` | 加载 YAML 调用 `cptp_e1` 占位 pipeline | **不用于真实 E1 指标**；运行结束会打印 WARNING。 |
| `python -m cptp_e1`（`src/cptp_e1/__main__.py`） | 同上占位 | **deprecated**；与真实验数据链无关。 |

---

## E2

### main

| 脚本 | 主要用途 | 流程位置 |
|------|----------|----------|
| `scripts/e2/run_e2_boundary_labeling.py` | segmented → lookahead → `boundary_labels.jsonl` | E2 第一步（标注） |
| `scripts/e2/run_e2_probe_dataset.py` | boundary JSONL → `probe_dataset.jsonl` / CSV | E2 第二步 |
| `scripts/e2/run_e2_probe_train.py` | 训练 LogReg，写出 `metrics.json`、`test_predictions.jsonl` | E2 第三步；默认任务见配置（与仓库统一为 `fate_critical_label`） |
| `scripts/e2/run_e2_trigger_eval.py` | 离线 trigger 命中率 | E2 第四步 |

### auxiliary

| 脚本 | 主要用途 |
|------|----------|
| `scripts/e2/merge_segmented_trajectories_jsonl.py` | 合并多条 segmented JSONL（扩样等） |
| `scripts/e2/run_e2_probe_feat_ablation.py` | 特征预设消融（固定真值上的 probe） |
| `scripts/e2/run_e2_seed_stability.py` | 多种子复验 |
| `scripts/e2/run_e2_scale_revalidate.py` | 扩样复验 |
| `scripts/e2/run_e2_mechanism_entropy_gap.py` | 机制/熵相关汇总实验 |

### test / smoke

| 脚本 | 主要用途 |
|------|----------|
| `scripts/e2/smoke_e2_lookahead_one_step.py` | 单步 lookahead 冒烟 |

---

## 关键澄清（必读）

1. **`test_e1_closed_loop.py`**  
   - **角色**：当前仓库中 **E1 闭环事实上的主实现**；端到端流水线通过子进程调用它。  
   - **命名**：历史原因带 `test_`；**不代表**「仅单元测试」。需要统计时请用 **`run_closed_loop_and_report.py`** 或手动接 **`run_e1_statistics.py`**。

2. **`run_e1.py` / `python -m cptp_e1`**  
   - **不推荐**用于真实验；不产出与 `bifurcation_labeler` / `run_e1_statistics` 一致的主线数据。

3. **E1 主流程推荐入口**  
   - **端到端 + 统计**：`scripts/e1/run_closed_loop_and_report.py`  
   - **仅闭环（与一键 E1+E2 对齐）**：`scripts/e1/test_e1_closed_loop.py`  
   - **严格分步**：`run_main_trajectory.py` → `run_step_segmentation.py` → `run_rollout_from_candidates.py` → `run_bifurcation_labeling.py` → `run_e1_statistics.py`

4. **E2 主流程推荐入口**  
   - **端到端（含 E1）**：`scripts/run_e1_e2_pipeline.py`  
   - **仅 E2 链**：`run_e2_boundary_labeling.py` → `run_e2_probe_dataset.py` → `run_e2_probe_train.py` → `run_e2_trigger_eval.py`

5. **标签与指标口径**  
   - 见 **`docs/e1_e2_label_protocol.md`**。

---

## 与 `src/` 的关系

- 业务逻辑在 **`src/shared`**、**`src/e1`**、**`src/e2`**；`scripts/` 仅 CLI 与参数装配。  
- **`src/cptp_e1/`** 为早期骨架，与当前主数据链并行存在，**勿当作主入口**。
