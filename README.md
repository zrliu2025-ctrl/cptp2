# 面向模型互联网的步骤级分叉协作触发方法（CPTP2）

本仓库为《通信学报》论文 **《面向模型互联网的步骤级分叉协作触发方法》**（*Step-Level Bifurcation-Aware Collaboration Triggering in the AI-Model Network*）的配套代码、离线单元测试、冻结逻辑回归预测器与汇总核验数据。

## 一、论文术语与代码标识对照

| 论文策略 / 模块 | 代码标识 / 路径 | 说明 |
|---|---|---|
| `Solo` | `solo` | 本地节点 `Q9`（Qwen3.5-9B）贪婪独立推理基准 |
| `Random` | `random_budget` | 等调用配额下随机选样本及介入步（10 组随机种子 `0..9`） |
| `Fixed First / Fixed Middle` | `fixed_first_budget` / `fixed_middle_budget` | 与 `Random` 种子 `0` 同任务集，固定步序 `0` 或 `T // 2` |
| `Char-Entropy` | `entropy_budget` | 按当前步字符香农熵（自然对数）两级排序 |
| `Bifur-Risk` | `risk_budget` | 仅按分叉预测器 $p^B$ 两级排序（等调用配额） |
| `Risk-Util`（本文方法） | `utility_aware_budget` | 按融合评分 $S_{i,t} = p^B_{i,t}(p^G_{i,t} - \lambda p^D_{i,t})$（$\lambda = 1.0$）两级排序 |
| `GlimpRouter-Entropy†` | `audit/evidence/glimprouter_*.json` | 步首词表分布熵参照基线（仓库仅只读收录两测试集汇总结果，不含独立适配脚本） |
| `Risk-Guarded†` | `risk_guarded_budget` | 复用 `Bifur-Risk` 触发位置，有效修订后追加远端保守复核（精确匹配 `ACCEPT_REVISED`） |
| `Full†` | `full_collab` | 全任务多轮逐步协作（上限 32 轮 / 4096 词元检查阈值） |
| 15 维轻量步骤特征 | `src/v2/features.py` | 仅依赖题面、前序推导、当前步文本与步序位置（按 `FEATURE_NAMES` 顺序） |
| MATH-500 等价判分 | `src/v2/math500_equivalence.py` | LaTeX / 分数 / 根式与精确有理数等价判定 |

## 二、目录结构

```text
.
├── audit/
│   ├── verify_paper_results.py      # 离线核验脚本（单测、冻结模型、汇总表与 16 项 Holm 检验）
│   ├── models/                      # 冻结探针模型（boundary / fate / utility .joblib）及 metrics.json
│   └── evidence/                    # E2 汇总、E3 主表与 16 项 Holm 表、GlimpRouter 摘要、补充留出集与 SHA-256 清单
├── src/
│   ├── v2/                          # 15 维轻量特征提取与 MATH-500 判分
│   ├── e1/                          # 主轨迹生成、分叉标注与 E1 统计
│   ├── e2/                          # 候选替换、边界标注与探针工具
│   ├── e3/                          # 触发协作执行引擎、提示词、策略与指标统计
│   └── shared/                      # 数据加载、OpenAI 兼容模型客户端、分步与答案规范化
├── scripts/
│   ├── v2/                          # 数据快照、开发集标注、探针训练与 E3 预算评测脚本
│   ├── e1/                          # E1 分步与统计脚本
│   ├── e2/                          # E2 标注与离线分析脚本
│   └── e3/                          # E3 运行入口脚本
├── configs/                         # 实验配置文件
├── tests/
│   ├── v2/                          # 特征防泄漏、E2 抽样、复核守卫与 MATH-500 判分测试
│   └── e3/                          # E3 离线流程与协议测试
└── docs/                            # 实验协议与脚本说明文档
```

## 三、环境配置

需要 Python >= 3.10。离线测试与核验仅需 CPU；`audit/models/*.joblib` 由 `scikit-learn 1.8.0` 序列化，加载冻结模型时请使用 `scikit-learn>=1.8.0`：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## 四、离线测试与核验范围（无需 GPU）

运行全部 19 项离线单元测试（建议使用 `pytest`，因 `tests/v2` 中包含 6 个无参函数式用例，`unittest discover` 不会自动发现它们）：

```bash
PYTHONPATH=src pytest tests/v2 tests/e3
```

运行离线核验脚本（支持 `python -O`，不使用可被优化模式跳过的 `assert`）：

```bash
PYTHONPATH=src python audit/verify_paper_results.py
```

脚本按论文物理表序（T1–T11：依次为数据集划分、模型配置、15 维特征、对比策略、E1 分叉分布、四类预测器验证、特征消融、E2 抽样效用、E3 准确率与修损、E3 词元开销、典型案例）的覆盖边界说明如下：
- **已自动核验**：`tests/v2` 与 `tests/e3` 全部 19 项单元测试；15 维特征名及顺序、4 个逻辑回归探针截距与验证集 AUROC/AP、训练/验证零重叠及 `utility_probe.joblib` 内嵌 `boundary_pipeline` 一致性（对应 T3、T6）；E2 开发集 1498 步（4494 试次）及验证集 300 步（900 试次）总计数（对应 T8 全体行）；E3 在 GSM8K（1319 题）与 MATH-500（500 题）全部 10 类策略的准确率、修/损/净与总增量词元（对应 T9、T10 总增量及 `GlimpRouter-Entropy†` 跨节点词元）；16 项全局 Holm 检验族（`audit/evidence/paper_readiness/tables/paired_tests_holm16.csv`，原 14 项历史表 `paired_tests_holm.csv` 保留不动）；以及 `audit/evidence/gsm8k_heldout_summaries/` 中的 300 题同域补充留出集（未编入论文正文主表）。
- **未纳入脚本自动核验**：不直接读取 Word 稿件；不联网校验 `source_sha256.json` 对应的服务器原始文件；不含 E1 500 题分叉明细（T5）、5 维/13 维特征消融逐步分数（T7）、T8 按分叉分组子行、2%/5%/8% 配额回放点与 T11 案例全题排名。

## 五、端到端在线复现流程（需 OpenAI 兼容推理服务）

### 第 0 步：配置模型节点

参照 `src/shared/model/models.example.json` 配置 `src/shared/model/models.json`：
- 模型编号 `3`：本地主模型节点 `Q9`（`Qwen3.5-9B`，`max_tokens=2048`，请求固定关闭思考模式）
- 模型编号 `6`：远端强模型节点 `Q27`（`Qwen3.5-27B`，E2 协作上限 `384`，E3 协作上限 `512`，复核上限 `256`）

### 第 1 步：生成按题切分的冻结数据快照

输入须为包含官方 `train`（7473 题）与 `test`（1319 题）的完整 JSON 数组 `src/shared/data/GSM8K_zh.json` 与 `src/shared/data/MATH-500.jsonl`。按冻结协议先以 `--seed 0` 切分 `1500` 训练池与 `300` 验证池（后续第 2 步再从两池分别取前 `400` / `100` 题，以保持验证集起始下标与冻结实验一致）：

```bash
PYTHONPATH=src python scripts/v2/build_data_snapshots.py \
  --gsm8k src/shared/data/GSM8K_zh.json \
  --math500 src/shared/data/MATH-500.jsonl \
  --out-dir outputs/v2/data/run_repro \
  --train-n 1500 --validation-n 300 --seed 0
```

### 第 2 步：开发集离线步骤分叉标注（$K=5$）与正确性分叉头 $p^F$ 训练

`run_scheme_b_pilot.py` 会依次生成冻结 Solo 轨迹、过滤答案步、调用 `run_e2_boundary_labeling.py` 完成候选替换标注（`--top-k 5`），并直接将正确性分叉头 $p^F$（`fate_critical_label`）训练输出至 `outputs/v2/dev_repro/e2/independent_probe/`。注意该脚本内部子进程调用仓库根目录 `.venv/bin/python`（POSIX 虚拟环境路径）：

```bash
PYTHONPATH=src python scripts/v2/run_scheme_b_pilot.py \
  --data-root outputs/v2/data/run_repro \
  --run-dir outputs/v2/dev_repro \
  --train-n 400 --validation-n 100 --model-id 3 --top-k 5
```

### 第 3 步：开发集单步协作双向效用标注（每题至多 3 步，$R=3$）

以 `outputs/v2/dev_repro` 为根目录，读取前步生成的 `pilot_dataset.jsonl`、`solo/eligible_trajectories.jsonl` 与 `e2/boundary_labels.jsonl`：

```bash
PYTHONPATH=src python scripts/v2/generate_intervention_utility.py \
  --dataset outputs/v2/dev_repro/pilot_dataset.jsonl \
  --trajectories outputs/v2/dev_repro/solo/eligible_trajectories.jsonl \
  --boundary-labels outputs/v2/dev_repro/e2/boundary_labels.jsonl \
  --out-dir outputs/v2/dev_repro/e2/intervention_utility \
  --main-model 3 --collaborator-model 6 \
  --max-steps-per-sample 3 --repetitions 3
```

### 第 4 步：训练答案分叉头 $p^B$ 与修复/损伤头 $p^G, p^D$

正确性分叉头 $p^F$ 已在第 2 步完成训练；本步基于 `e2/probe_resplit.jsonl` 训练 $p^B$，并联合第 3 步效用标注打包生成 `utility_probe.joblib`：

```bash
PYTHONPATH=src python scripts/v2/train_independent_probe.py \
  --labels outputs/v2/dev_repro/e2/boundary_labels.jsonl \
  --resplit outputs/v2/dev_repro/e2/probe_resplit.jsonl \
  --out-dir outputs/v2/dev_repro/e2/independent_boundary_probe \
  --task boundary_label --exclude-final-answer

PYTHONPATH=src python scripts/v2/train_utility_probe.py \
  --utility-labels outputs/v2/dev_repro/e2/intervention_utility/utility_labels.jsonl \
  --boundary-probe outputs/v2/dev_repro/e2/independent_boundary_probe/probe.joblib \
  --out-dir outputs/v2/dev_repro/e2/utility_probe \
  --lambda-damage 1.0
```

### 第 5 步：正式测试集准备与 E3 固定配额评测

评测阶段可按需选择探针来源：
- **从零重训路径**：将下方 `--probe` / `--utility-probe` 指向第 4 步产出的 `outputs/v2/dev_repro/e2/independent_boundary_probe/probe.joblib` 与 `outputs/v2/dev_repro/e2/utility_probe/utility_probe.joblib`；
- **复用论文冻结探针路径**：直接使用仓库内置的 `audit/models/boundary_probe.joblib` 与 `audit/models/utility_probe.joblib`（下方示例采用此路径）。

GSM8K 测试集（1319 题，10% 配额即 132 题）：

```bash
PYTHONPATH=src python scripts/v2/prepare_final_test_trajectories.py \
  --dataset outputs/v2/data/run_repro/gsm8k_test.jsonl \
  --run-dir outputs/v2/final_repro/gsm8k \
  --dataset-split test --model-id 3 --max-tokens 2048

PYTHONPATH=src python scripts/v2/run_budgeted_e3.py \
  --dataset outputs/v2/final_repro/gsm8k/evaluation_dataset.jsonl \
  --trajectories outputs/v2/final_repro/gsm8k/solo/eligible_trajectories.jsonl \
  --probe audit/models/boundary_probe.joblib \
  --utility-probe audit/models/utility_probe.joblib \
  --out-dir outputs/v2/final_repro/gsm8k/e3 \
  --role final_test --dataset-split test --budget-rate 0.10 \
  --random-seeds 0,1,2,3,4,5,6,7,8,9 \
  --main-model 3 --collaborator-model 6
```

MATH-500 测试集（500 题，冻结参数零样本迁移，10% 配额即 50 题）：

```bash
PYTHONPATH=src python scripts/v2/prepare_math500_final_test.py \
  --dataset src/shared/data/MATH-500.jsonl \
  --run-dir outputs/v2/final_repro/math500 \
  --dataset-split test --model-id 3 --max-tokens 2048

PYTHONPATH=src python scripts/v2/run_math500_budgeted_e3.py \
  --dataset outputs/v2/final_repro/math500/evaluation_dataset.jsonl \
  --trajectories outputs/v2/final_repro/math500/solo/eligible_trajectories.jsonl \
  --probe audit/models/boundary_probe.joblib \
  --utility-probe audit/models/utility_probe.joblib \
  --out-dir outputs/v2/final_repro/math500/e3 \
  --role final_test --dataset-split test --budget-rate 0.10 \
  --random-seeds 0,1,2,3,4,5,6,7,8,9 \
  --main-model 3 --collaborator-model 6
```

说明：
- 上述两个 E3 runner 涵盖除 `GlimpRouter-Entropy†` 外的其余 9 类策略。`Random` 在构造随机步时遍历 `set`，不同 Python 进程哈希随机化下仅固定 `--random-seeds` 可能改变同题步序分配。
- `GlimpRouter-Entropy†` 的独立适配脚本未包含在本仓库 `scripts/` 中，仅只读收录了两测试集汇总文件 `audit/evidence/glimprouter_gsm8k_summary.json` 与 `audit/evidence/glimprouter_math500_summary.json`。论文词元开销表（T10）中 `GlimpRouter-Entropy†` 的总增量 `618.46` / `594.94` 千词元按“**未缓存评分输入词元（`433,330` / `456,612`）+ 干预阶段本地与远端词元（`185,129` / `138,332`），不含评分阶段每步 1 个丢弃输出词元（`8,068` / `14,601`）**”核算；摘要 JSON 中的 `scoring_tokens`（`2,331,858` / `11,247,202`）为未扣除前缀缓存前的原始评分总词元。

## 六、数据溯源说明

`audit/evidence/source_sha256.json` 记录了实验服务器上原始冻结模型、E2 效用标注文件及 E3 各策略原始摘要文件的 SHA-256 校验值。完整逐题推理日志因体积较大未纳入本仓库，留存于实验服务器备查。
