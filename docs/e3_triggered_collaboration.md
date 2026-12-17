# E3 触发式协作实验

E3 使用一次生成、只读复用的 Solo cache。所有策略的 `solo_pred`、`solo_correct`、样本顺序和轨迹指纹必须完全一致；任何缺失、重复、乱序或指纹变化都会使运行失败。

正式模型组合冻结为：主模型 `model-3`（Qwen 3.5 9B），协作模型 `model-6`（Qwen 3.5 27B）。运行前应分别确认两个服务端点可用。

`offline_e2_risk_once` 使用显式 E2 pipeline manifest 所指向的 `probe_dataset_resplit.jsonl` 中 `split=test` 的真实 lookahead 特征。它是 **offline E2 risk score trigger**，不是无前瞻成本的在线 probe。数据集、split、分段方式、sample ID、step index、步文本、总步数和 reasoning prefix 必须一致；任一步不一致时该样本不触发，并记录 mismatch，绝不会以零特征代替。

`oracle_once` 默认先取首个 fate-critical 正例，再取首个 boundary 正例；没有正例时不触发。`oracle_middle_fallback_once` 是独立的非纯 Oracle 对照。

`full_collab` 只把主模型生成内容累积为主模型前缀。协作建议始终作为下一次调用的外部 user-side context，不写入 assistant prefix。退出状态包括 `answer_detected`、`max_steps`、`max_tokens`、`empty_generation`、`repeated_generation` 和 `api_error`。

## 命令

GSM8K：

```bash
PYTHONPATH=src .venv/bin/python scripts/e3/run_e3_triggered_collaboration.py \
  --config configs/e3/e3_gsm8k_qwen9b_qwen27b.yaml \
  --strategies solo,random_once,fixed_middle_once,offline_e2_risk_once,oracle_once,full_collab
```

MATH-500：

```bash
PYTHONPATH=src .venv/bin/python scripts/e3/run_e3_triggered_collaboration.py \
  --config configs/e3/e3_math500_qwen9b_qwen27b.yaml
```

多随机种子：

```bash
PYTHONPATH=src .venv/bin/python scripts/e3/run_e3_triggered_collaboration.py \
  --config configs/e3/e3_gsm8k_qwen9b_qwen27b.yaml \
  --strategy random_once --random-seeds 0,1,2,3,4 \
  --solo-cache outputs/e3/runs/<已有运行>/solo_cache
```

每次运行自动创建 `outputs/e3/runs/<UTC>/`。指定的 `--run-dir` 已存在时也会拒绝执行，因此不会覆盖历史结果。

## 离线测试

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests/e3 -p 'test_*.py' -v
```
