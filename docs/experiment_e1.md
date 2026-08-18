# 实验 E1 说明（骨架）

**正式实验定义、数据结构、Pilot 默认值以 [`e1_protocol.md`](e1_protocol.md) 为准。**

## 目标（研究层面）

在**单模型**推理过程中，验证是否存在可操作的**认知相变点（CPTP）**相关现象。具体假设、指标与统计检验在正式方案中定义。

## 本仓库当前状态

- 仅工程骨架与占位模块，**无** probe、多模型、router/integrator。
- 配置见 `configs/e1_default.yaml`。
- 占位入口（deprecated）：`scripts/e1/run_e1.py`；正式闭环见 `scripts/e1/test_e1_closed_loop.py` / `run_closed_loop_and_report.py`。

## 数据

- GSM8K 中文版：`src/data/GSM8K_zh.json`（配置项 `paths.gsm8k_zh`）
- 加载与 schema：`src/data/gsm8k_loader.py`、`src/data/schema.py`

## 后续可补充

- 管线中接入 `data.gsm8k_loader`（`src/cptp_e1/data/loader.py` 仍为占位说明）
- 真实模型后端与 `generation/runner.py` 的轨迹记录
- `segmentation/` 与 CPTP 操作化定义对齐
- `evaluation/metrics.py` 与预注册指标对齐
