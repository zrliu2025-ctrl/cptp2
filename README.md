# E1 / E2：单模型 CPTP（E1）与边界 probe / 离线 trigger（E2）

本仓库以**研究实验 E1**（单模型推理中的认知相变点）为主线，并包含 **E2**（边界标注、probe、离线 trigger）。**不含**多模型协作、router/integrator 等更广议题。

## 范围（当前）

- **E1**：单模型数据、生成、分段、扰动、分叉标注与统计
- **E2**：在 segmented 轨迹上的 lookahead 标注、`probe_dataset`、LogReg 基线、离线 trigger 命中率
- 可编辑配置与脚本入口；约定 `data/`、`outputs/`、`results/`、`logs/` 的用途（详见各目录说明）

### 协议与入口文档

| 文档 | 内容 |
|------|------|
| [`docs/e1_e2_label_protocol.md`](docs/e1_e2_label_protocol.md) | E1 `bifurcation_label` / E2 `boundary_label` / `fate_critical_label` 定义边界与可否对比 |
| [`docs/script_entry_guide.md`](docs/script_entry_guide.md) | 各脚本 main / auxiliary / test / deprecated 分类与推荐入口 |

**读 `boundary_labels.jsonl` 时**：若见 **`distinct_answer_count = -1`**，表示该步所有 rollout 的 `final_answer_normalized` 在 `strip` 后均为空，**无法形成非空答案簇**；协议上 **`boundary_label = 0`**、**`fate_critical_label = 0`**（哨兵含义，非实现 bug）。详见 [`docs/e1_e2_label_protocol.md`](docs/e1_e2_label_protocol.md) §2.2 下方说明框。

## 目录一览

| 路径 | 说明 |
|------|------|
| `src/shared/` | 通用层：`data`、`model`、`segmentation`、`perturbation`、答案抽取/规范化 |
| `src/e1/` | E1 专属：`generation`、统计与分叉标注（`evaluation/`） |
| `src/e2/` | E2：边界标注、probe、离线 trigger |
| `src/data/`、`model/`、`generation/` 等 | **兼容别名**（转发至 `shared.*` / `e1.*`） |
| `src/cptp_e1/` | **deprecated** 早期骨架（`python -m cptp_e1`） |
| `configs/e1/`、`configs/e2/` | 实验配置（JSON/YAML） |
| `scripts/e1/`、`scripts/e2/` | 命令行入口（仅此两处子目录下的脚本） |
| `data/` | 原始或中间数据（大文件勿提交，可用 `.gitignore`） |
| `outputs/` | 运行产生的中间产物 |
| `results/` | 表格、指标汇总等最终结果 |
| `logs/` | 运行日志 |
| `docs/` | 实验说明与笔记 |

## 代码与配置结构（树状表）

以下为**仓库内主要源码与配置**（不含 `.venv`、生成物及 `outputs/` 下海量 JSON）。运行时目录 `data/`、`outputs/`、`results/`、`logs/` 仅列用途。

```
e1_cptp/
├── configs/e1/                  # e1_default.yaml, e1_pilot.yaml
├── configs/e2/                  # e2_*.json / yaml
├── scripts/e1/                  # E1 命令行入口（闭环、统计、分步工具等）
├── scripts/e2/                  # E2 命令行入口
├── src/shared/                  # 通用：data, model, segmentation, perturbation, answer_*
├── src/e1/                      # E1：generation, evaluation（分叉与统计）
├── src/e2/                      # E2：boundary、probe、trigger
├── src/data|model|…/            # 兼容别名 → shared / e1
└── src/cptp_e1/                 # deprecated 占位包
```

### 路径与职责对照表

| 路径 | 职责摘要 |
|------|----------|
| `src/data/schema.py` | `GSM8KSample` 字段与常量 |
| `src/data/gsm8k_loader.py` | JSON/JSONL 读入、split、pilot、`gold_answer_normalized` |
| `src/model/model_service.py` | 模型 URL、greedy、step 候选、续写、可选 logprobs |
| `src/generation/main_trajectory.py` | 主轨迹 prompt、`generate_full_response` 记录字段 |
| `src/segmentation/step_segmenter.py` | `steps_to_prefix`、`segment_raw_response`（含 `newline_plus_sentence_split`） |
| `src/perturbation/candidate_step_generator.py` | 给定 `prefix` 与 `step_index` 的候选步 |
| `src/perturbation/rollout_generator.py` | 候选步 + greedy 续写、答案抽取与判分 |
| `src/evaluation/bifurcation_labeler.py` | `bifurcation_label`、与主轨迹对齐 |
| `src/evaluation/e1_statistics.py` | CPTP density、按题分布、与错误率交叉 |
| `src/evaluation/e1_plotting.py` | `results/e1/figures` 基础图 |
| `src/evaluation/pilot_sensitivity.py` | CPTP 集合 Jaccard |
| `scripts/e1/run_main_trajectory.py` | 写 `outputs/main_trajectories/*.jsonl` |
| `scripts/e1/run_step_segmentation.py` | 写 `outputs/segmented_trajectories/*.jsonl` |
| `scripts/e1/run_rollout_from_candidates.py` | 写 `outputs/rollouts/<sample_id>/step_*.json` |
| `scripts/e1/run_bifurcation_labeling.py` | 写 `outputs/bifurcation_labels/*.jsonl` |
| `scripts/e1/run_e1_statistics.py` | 写 `results/e1/summary.{json,csv}` 与图 |
| `scripts/e1/run_e1_pilot_sensitivity.py` | 读 `configs/e1/e1_pilot.yaml`，写 `outputs/e1_pilot_sensitivity/` |
| `scripts/run_e1_e2_pipeline.py` | E1 闭环 +（可选）统计 → E2 标注 → probe → trigger；产物 `outputs/pipeline_runs/<UTC>/` |
| `src/cptp_e1/*` | 历史占位模块；新管线以 `src/` 下平铺包为主 |

### 运行产物目录（约定）

| 路径 | 内容 |
|------|------|
| `outputs/main_trajectories/` | 主轨迹 JSONL |
| `outputs/segmented_trajectories/` | 带 `parsed_steps` 的 JSONL |
| `outputs/rollouts/` | 按 `sample_id` / `step_*.json` 的续写结果 |
| `outputs/bifurcation_labels/` | 分叉标注 JSONL |
| `outputs/e1_pilot_sensitivity/` | Pilot 敏感性 segmented / rollouts / bifurcation / `sensitivity_report.json` |
| `results/e1/` | 统计 `summary.json`、`summary.csv` 与 `figures/*.png` |

## 快速开始

建议使用虚拟环境（避免系统 Python 的 PEP 668 限制）：

```bash
cd e1_cptp
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

安装后推荐**二选一**作为第一条可运行命令：

- **仅 E1 最小通链**：`PYTHONPATH=src python scripts/e1/run_e1_minimal_closed_loop.py`
- **E1 + E2 端到端**（probe 默认监督任务 **`fate_critical_label`**，与 `configs/e2/e2_probe.json` 一致）：

```bash
PYTHONPATH=src python scripts/run_e1_e2_pipeline.py --samples 10 --seed 0
```

## 官方 E1 入口脚本（用于真实实验）

`scripts/e1/run_e1.py` 与 `python -m cptp_e1` 属于历史占位/脚手架路径，**不要**用于真实 E1 指标产出（运行时会给出 `DeprecationWarning`）。
真实实验请按下列脚本分步运行（或 `scripts/e1/run_closed_loop_and_report.py` 一键）：

- `scripts/e1/run_main_trajectory.py`：生成主轨迹 `outputs/main_trajectories/*.jsonl`
- `scripts/e1/run_step_segmentation.py`：切分为 `outputs/segmented_trajectories/*.jsonl`
- `scripts/e1/run_rollout_from_candidates.py`：候选 + rollout（写 `outputs/rollouts/**/step_*.json` 或聚合 JSONL）
- `scripts/e1/run_bifurcation_labeling.py`：rollout → `bifurcation.jsonl`
- `scripts/e1/run_e1_statistics.py`：统计/绘图/报告（写 `results/.../summary*.json` 与 `report/report.*`）

### E1 最小闭环（快速通链）

主轨迹 → 分步 → 候选 → rollout → `bifurcation.jsonl`，默认仅 **2 题 × 每题前 2 个可用步 × top_k=2**，产物在 `outputs/closed_loop_smoke/<时间戳>/`：

```bash
cd e1_cptp
PYTHONPATH=src python scripts/e1/run_e1_minimal_closed_loop.py
# 指定模型：追加 --model-id 1 等（与 test_e1_closed_loop 相同参数均可跟在命令后）
```

与「最小闭环」同链、但带统计与报告：`scripts/e1/run_closed_loop_and_report.py`（题数更大时需传 `--samples` 等）。

**生产级 E1 闭环本体**为 `scripts/e1/test_e1_closed_loop.py`（历史文件名带 `test_`，实为流水线与 `run_e1_e2_pipeline.py` 所调用的主实现；详见 `docs/script_entry_guide.md`）。

不安装包时，仍需将 `src` 加入 `PYTHONPATH` 后运行上述 `scripts/` 入口；**勿**依赖 `run_e1.py` / `python -m cptp_e1` 做真实验。

安装后以包方式导入：`from cptp_e1.pipeline import e1`（不推荐用于正式实验）。

### GSM8K 数据

中文版合并集位于 `src/shared/data/GSM8K_zh.json`。检查加载格式：

```bash
python scripts/e1/inspect_gsm8k.py --split train --pilot-n 3
```

配置中的路径键：`configs/e1/e1_default.yaml` → `paths.gsm8k_zh`。

## 模块职责（占位）

- **data**：数据加载与 schema 约定
- **model**：单模型后端封装（API / 本地等，E1 仅占位）
- **generation**：单次或序列生成调用
- **segmentation**：将生成轨迹切分为可分析片段（CPTP 相关，仅占位）
- **perturbation**：对输入或隐状态的扰动实验（仅占位）
- **evaluation**：指标与统计（仅占位）
- **pipeline**：E1 主流程编排
- **utils**：日志、路径、随机种子等

## 许可

研究用途；按课题组要求补充。
