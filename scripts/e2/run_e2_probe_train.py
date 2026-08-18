#!/usr/bin/env python3
"""
E2 Probe 训练：sklearn LogisticRegression baseline（Step 5）。

示例：
  PYTHONPATH=src python scripts/e2/run_e2_probe_train.py --config configs/e2/e2_probe.json
  # 显式训练 boundary 任务：
  PYTHONPATH=src python scripts/e2/run_e2_probe_train.py --config configs/e2/e2_probe.json --task boundary_label
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e2.config_loader import load_e2_config  # noqa: E402
from e2.probe_model import run_probe_train  # noqa: E402


def _resolve(root: Path, p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (root / path)


def main() -> int:
    p = argparse.ArgumentParser(description="E2 Probe：LogisticRegression 最小训练")
    p.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "configs" / "e2" / "e2_probe.json",
        help="配置（.json 或 .yaml）",
    )
    p.add_argument(
        "--task",
        choices=("boundary_label", "fate_critical_label"),
        default=None,
        help="覆盖 probe_train.task（未指定时取配置；配置缺省为 fate_critical_label，与一键流水线一致）",
    )
    p.add_argument("--probe-dataset", type=Path, default=None, help="覆盖 probe_dataset.jsonl 路径")
    p.add_argument("--out-dir", type=Path, default=None, help="覆盖 probe_train.out_dir")
    p.add_argument(
        "--feature-preset",
        default=None,
        help="特征预设：length_only | position_plus_length | entropy_plus_gap | all_features",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="覆盖 train/test 划分与 LogReg 的随机种子（默认取配置 experiment.seed）",
    )
    args = p.parse_args()

    cfg = load_e2_config(args.config)
    try:
        result = run_probe_train(
            cfg,
            project_root=_ROOT,
            task=args.task,
            probe_dataset_path=_resolve(_ROOT, args.probe_dataset) if args.probe_dataset else None,
            out_dir=_resolve(_ROOT, args.out_dir) if args.out_dir else None,
            feature_preset=args.feature_preset,
            random_state=args.seed,
        )
    except (FileNotFoundError, ValueError, ModuleNotFoundError) as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1

    m = result["metrics"]
    paths = result["paths"]
    sp = result.get("split") or {}
    train_ids = sp.get("train_sample_ids") or set()
    test_ids = sp.get("test_sample_ids") or set()
    overlap = train_ids & test_ids

    print("\n--- E2 probe train ---")
    print(f"  task: {result['task']}")
    print(f"  split_mode: {m.get('split_mode')}")
    print(f"  feature_preset: {m.get('feature_preset')}")
    print(f"  feature_names: {m.get('feature_names')}")
    print(f"  训练集: {m['n_train']} 行 / {m.get('n_train_samples', '?')} 题（正 {m['train_pos']} / 负 {m['train_neg']}）")
    print(f"  测试集: {m['n_test']} 行 / {m.get('n_test_samples', '?')} 题（正 {m['test_pos']} / 负 {m['test_neg']}）")
    print(f"  step 正例率 train={m.get('train_positive_rate', 0):.4f} test={m.get('test_positive_rate', 0):.4f}")
    print(f"  accuracy:    {m['accuracy']:.4f}")
    print(f"  precision:   {m['precision']:.4f}")
    print(f"  recall:      {m['recall']:.4f}")
    print(f"  f1:          {m['f1']:.4f}")
    roc = m.get("roc_auc")
    ap = m.get("average_precision")
    print(f"  roc_auc:     {roc if roc is not None else 'null（测试集仅一类或不可算）'}")
    print(f"  auprc (AP):  {ap if ap is not None else 'null（测试集仅一类或不可算）'}")
    print(f"  模型:        {paths['model']}")
    print(f"  metrics:     {paths['metrics']}")
    print(f"  predictions: {paths['test_predictions']}")
    print(f"  resplit:     {paths.get('probe_dataset_resplit', '')}")

    print("\n--- Group split 自检（按 sample_id，应与 metrics 一致）---")
    n_all = m.get("n_total_samples", len(train_ids | test_ids))
    print(f"  total unique sample_ids（参与本 task 的有效行）: {n_all}")
    print(f"  train unique sample_ids: {len(train_ids)}")
    print(f"  test unique sample_ids:  {len(test_ids)}")
    print(f"  overlap unique sample_ids: {len(overlap)}（须为 0）")
    if overlap:
        print(f"  [错误] 交集非空: {sorted(overlap)[:20]}...", file=sys.stderr)
    else:
        print("  overlap=0：通过")
    print(
        f"  metrics.sample_overlap_count={m.get('sample_overlap_count')} "
        f"stratified_train_test_split={m.get('stratified_train_test_split')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
