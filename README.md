# 面向模型互联网的步骤级分叉分析与跨节点预算协作评估（CPTP2）

本仓库提供《通信学报》投稿论文 **《面向模型互联网的步骤级分叉分析与跨节点预算协作评估》**（*Step-Level Bifurcation Analysis and Cross-Node Budget-Constrained Collaborative Evaluation in the AI-Model Network*）的完整可审计代码、离线单元测试、冻结逻辑回归探针模型与汇总核验数据。

---

## 一、论文术语与代码标识对照表

为方便审阅者直接对照论文表格与源码实现，下表列出论文策略名与代码标识的精确对应关系：

| 论文策略 / 概念 | 代码标识 / 路径 | 说明 |
|---|---|---|
| `Solo` | `solo` | 边缘主模型 `M`（Qwen3.5-9B）本地贪婪起草基准 |
| `Bifur-Risk`（单分叉头） | `risk_budget` | 仅按答案分叉头 $p^{\mathrm{B}}$ 排序选步（等调用配额） |
| `Risk-Util`（本文工作规则） | `utility_aware_budget` | 预设融合规则 $S_{i,t} = p^{\mathrm{B}}_{i,t}(p^{\mathrm{G}}_{i,t} - p^{\mathrm{D}}_{i,t})$（`lambda_damage = 1.0`） |
| `Char-Entropy` | `entropy_budget` | 步骤文本字符香农熵基线（等调用配额） |
| `GlimpRouter-Entropy†` | `literature_baselines` | 步首词元概率熵后置改编基线（需白盒概率接口） |
| `Risk-Guarded†` | `risk_guarded_budget` | 分叉触发后叠加远端复核确认（非等调用） |
| `Full†` | `full_collab` | 全题多轮参照（32 轮 / 4 096 词元上限） |
| 15 维零额外前向步骤特征 | `src/v2/features.py` | 仅读取题面、前缀与当前步文本及位置，零 rollout 泄漏 |
| MATH-500 数学等价判分器 | `src/v2/math500_equivalence.py` | 规范化分数、LaTeX 与符号表达式等价判定 |

---

## 二、仓库核心目录结构

```text
.
├── audit/                           # 免 GPU 离线审计包（供老师/审稿人 1 分钟复核）
│   ├── verify_paper_results.py      # 一键运行全套单元测试 + 模型权重/截距 + 论文主表核验
│   ├── models/                      # 论文冻结的 3 份 .joblib 探针模型（B / F / G+D）及 metrics.json
│   └── evidence/                    # E2 300 步汇总、paper_synthesis、GlimpRouter、留出集与 SHA-256 清单
├── src/
│   ├── v2/                          # 论文核心特征提取（15 维）与 MATH-500 判分模块
│   ├── e3/                          # 预算协作执行引擎、协作调用、提示词与策略实现
│   └── shared/                      # 数据读取、模型接口（models.example.json）、切步与规范化
├── scripts/v2/                      # 论文 E1 → E2 → 探针训练 → E3 正式集全流程 CLI 脚本
├── configs/e3/                      # GSM8K / MATH-500 评测配置文件
├── tests/
│   ├── v2/                          # 特征防泄漏、E2 抽样、复核守卫与 MATH-500 等价性单元测试
│   └── e3/                          # E3 离线流程、配对统计与缓存隔离单元测试
└── docs/                            # 协议说明、实验设计文档与历史基线校验
```

---

## 三、环境准备

需要 **Python >= 3.10**（离线审计与单元测试仅需 CPU，无需 GPU）：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

依赖包：`pyyaml`、`numpy`、`requests`、`matplotlib`、`scikit-learn`、`joblib`。

---

## 四、免 GPU 离线一键审计（推荐审阅第一步，约 2 秒）

无需任何 GPU 或外部模型服务，直接验证代码防泄漏测试、冻结 `.joblib` 探针权重/截距与论文表 3、表 6、表 7、表 8、表 9、表 10、表 12 的数据一致性：

```bash
PYTHONPATH=src python audit/verify_paper_results.py
```

该脚本自动依次执行 4 项硬核验：
1. **全套离线单元测试**：运行 `tests/v2/`（特征有限性与零 rollout 泄漏、E2 确定性分层抽样、复核守卫逻辑、MATH-500 数学等价判分）与 `tests/e3/test_e3_offline.py`（10 项 E3 离线协议测试）。
2. **冻结模型与特征核验**：加载 `audit/models/*.joblib`，核对 15 维特征顺序与 `src/v2/features.py` 一致、核对四类逻辑回归头截距（`B = -0.7620`、`F = -0.6311`、`G = -0.4975`、`D = -0.8218`）与验证集零重叠切分（400/100 题）及 AUROC（`0.8421 / 0.7182 / 0.6255 / 0.5207`），并执行 `Risk-Util` 前向评分自检。
3. **E2 双向翻转算术一致性核验**：核对验证集 300 步（900 试次）真实计数（`修复 28 次 / 损伤 11 次 / 净修正 +17 次 / 均值 +0.0189`，满足 `11 <= 5 × 3`）及全开发集 1 498 步（4 494 试次）总计（`131 修 / 68 损`）。
4. **E3 正式测试集与留出集主表核验**：核对 GSM8K（1 319 题）、MATH-500（500 题）、GlimpRouter-Entropy 基线与 300 题同域留出集的准确率、修损翻转与增量词元。

也可单独运行单元测试：

```bash
PYTHONPATH=src python -m unittest discover -s tests/v2 -v
PYTHONPATH=src python -m unittest discover -s tests/e3 -v
```

---

## 五、完整端到端在线复现流程（需 OpenAI 兼容推理服务）

若需从零重跑全部推理实验（E1 → E2 → 探针训练 → E3），请按以下步骤执行：

### 第 0 步：配置边缘主模型与远端协作模型接口

参考 `src/shared/model/models.example.json` 配置 `src/shared/model/models.json`，分别填入 OpenAI 兼容 `/v1/chat/completions` 接口：
- 模型编号 `3`：边缘主模型 `M`（论文使用 `Qwen3.5-9B`，`max_tokens=2048`）
- 模型编号 `6`：远端协作模型 `C`（论文使用 `Qwen3.5-27B`，E2 建议上限 `384`，E3 建议上限 `512`）

### 第 1 步：构造按题切分的冻结数据快照

```bash
PYTHONPATH=src python scripts/v2/build_data_snapshots.py   --gsm8k src/shared/data/train/gsm8k.jsonl   --math500 src/shared/data/MATH-500.jsonl   --out-dir outputs/v2/data/run_repro   --train-n 400 --validation-n 100 --seed 42
```

### 第 2 步：开发集离线 E1 步骤替换分叉测量

```bash
PYTHONPATH=src python scripts/v2/run_scheme_b_pilot.py   --data-root outputs/v2/data/run_repro   --run-dir outputs/v2/dev_repro   --train-n 400 --validation-n 100 --model-id 3
```

### 第 3 步：开发集离线 E2 留步重复咨询双向效用测量（$R=3$）

```bash
PYTHONPATH=src python scripts/v2/generate_intervention_utility.py   --dataset outputs/v2/data/run_repro/gsm8k_dev.jsonl   --trajectories outputs/v2/dev_repro/e1/eligible_trajectories.jsonl   --boundary-labels outputs/v2/dev_repro/e2/boundary_labels.jsonl   --out-dir outputs/v2/dev_repro/e2/intervention_utility   --main-model 3 --collaborator-model 6 --repetitions 3
```

### 第 4 步：训练冻结四类轻量逻辑回归探针（B / F / G / D）

```bash
# 训练答案分叉头 B（以及可选离线分析用正确性分叉头 F）
PYTHONPATH=src python scripts/v2/train_independent_probe.py   --labels outputs/v2/dev_repro/e2/boundary_labels.jsonl   --resplit outputs/v2/dev_repro/e2/resplit.json   --out-dir outputs/v2/dev_repro/e2/independent_boundary_probe   --task boundary_label --exclude-final-answer

# 训练修复头 G 与损伤头 D，并打包生成冻结 utility_probe.joblib
PYTHONPATH=src python scripts/v2/train_utility_probe.py   --utility-labels outputs/v2/dev_repro/e2/intervention_utility/utility_labels.jsonl   --boundary-probe outputs/v2/dev_repro/e2/independent_boundary_probe/probe.joblib   --out-dir outputs/v2/dev_repro/e2/utility_probe   --lambda-damage 1.0
```

### 第 5 步：准备正式测试集冻结草稿并运行 E3 固定配额评测

```bash
# 5.1 GSM8K（1 319 题）冻结 Solo 草稿生成与切步
PYTHONPATH=src python scripts/v2/prepare_final_test_trajectories.py   --dataset src/shared/data/train/gsm8k.jsonl   --run-dir outputs/v2/final_repro/gsm8k   --dataset-split test --model-id 3 --max-tokens 2048

# 5.2 GSM8K 固定 10% 配额 E3 全策略评测
PYTHONPATH=src python scripts/v2/run_budgeted_e3.py   --dataset src/shared/data/train/gsm8k.jsonl   --trajectories outputs/v2/final_repro/gsm8k/eligible_trajectories.jsonl   --probe audit/models/boundary_probe.joblib   --utility-probe audit/models/utility_probe.joblib   --out-dir outputs/v2/final_repro/gsm8k/e3   --dataset-split test --budget-rate 0.10 --main-model 3 --collaborator-model 6

# 5.3 MATH-500（500 题）冻结参数跨基准迁移评测
PYTHONPATH=src python scripts/v2/prepare_math500_final_test.py   --dataset src/shared/data/MATH-500.jsonl   --run-dir outputs/v2/final_repro/math500   --dataset-split test --model-id 3 --max-tokens 2048

PYTHONPATH=src python scripts/v2/run_math500_budgeted_e3.py   --dataset src/shared/data/MATH-500.jsonl   --trajectories outputs/v2/final_repro/math500/eligible_trajectories.jsonl   --probe audit/models/boundary_probe.joblib   --utility-probe audit/models/utility_probe.joblib   --out-dir outputs/v2/final_repro/math500/e3   --dataset-split test --budget-rate 0.10 --main-model 3 --collaborator-model 6
```

---

## 六、数据溯源与完整性说明

- `audit/evidence/source_sha256.json` 记录了实验室服务器上原始冻结模型、E2 逐题效用标注（`utility_labels.jsonl`）及 E3 各策略原始摘要文件的 SHA-256 校验值。
- 为控制 Git 仓库体积并避免超大 JSONL 占用 LFS 配额，原始 287 MB 逐题文本日志（`outputs/v2/`）留存于实验室服务器，可随时按需提供抽查任意单题（如论文表 13 案例 `00380` 与 `00075`）的完整模型原始输出。
