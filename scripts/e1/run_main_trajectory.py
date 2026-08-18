#!/usr/bin/env python3
"""
批量生成 GSM8K 主推理轨迹（单模型、greedy），写入 JSONL。

示例：
  python scripts/e1/run_main_trajectory.py --split test --pilot-n 5
  python scripts/e1/run_main_trajectory.py --split train --model-id 3 --out outputs/main_trajectories/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from shared.data.gsm8k_loader import default_gsm8k_zh_path, load_gsm8k  # noqa: E402
from e1.generation.main_trajectory import run_main_trajectory_for_sample  # noqa: E402
from shared.model.model_service import ModelService  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="GSM8K 主推理轨迹批量生成（greedy JSONL）")
    p.add_argument(
        "--data",
        type=Path,
        default=None,
        help="GSM8K .json / .jsonl；默认仓库内 src/data/GSM8K_zh.json",
    )
    p.add_argument("--split", choices=("train", "test"), default="test")
    p.add_argument("--pilot-n", type=int, default=None, help="只跑前 N 条；默认全量")
    p.add_argument(
        "--question-key",
        choices=("question", "question_zh"),
        default="question_zh",
        help="题面字段（中文集建议 question_zh）",
    )
    p.add_argument("--model-id", type=int, default=2)
    p.add_argument("--models-json", type=Path, default=None, help="覆盖默认 src/shared/model/models.json")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="输出 JSONL；默认 outputs/main_trajectories/main_{split}.jsonl",
    )
    args = p.parse_args()

    data_path = args.data if args.data is not None else default_gsm8k_zh_path()
    out_path = args.out
    if out_path is None:
        out_path = _ROOT / "outputs" / "main_trajectories" / f"main_{args.split}.jsonl"

    samples = load_gsm8k(
        data_path,
        split=args.split,
        pilot_n=args.pilot_n,
        question_key=args.question_key,
    )
    if not samples:
        print("无样本，退出。", file=sys.stderr)
        return 1

    cfg = args.models_json
    svc = ModelService(config_path=cfg, model_id=args.model_id)
    print(f"[model_id={svc.model_id}] {svc.url} :: {svc.model!r}", file=sys.stderr)
    print(f"样本数: {len(samples)} -> {out_path}", file=sys.stderr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i, s in enumerate(samples):
            row = run_main_trajectory_for_sample(s, svc, max_tokens=args.max_tokens)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if row.get("is_correct"):
                n_ok += 1
            if (i + 1) % 10 == 0 or (i + 1) == len(samples):
                print(f"  进度 {i + 1}/{len(samples)}", file=sys.stderr)

    acc = n_ok / len(samples) if samples else 0.0
    print(f"完成。is_correct 计数: {n_ok}/{len(samples)} ({acc:.2%})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
