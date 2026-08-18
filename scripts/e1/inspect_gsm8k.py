#!/usr/bin/env python3
"""
快速检查 GSM8K 加载结果：默认打印前 3 条（统一 schema），可选写出 JSONL。

示例：
  python scripts/e1/inspect_gsm8k.py --split train --pilot-n 3
  python scripts/e1/inspect_gsm8k.py --data /其它路径/GSM8K_zh.json --split test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from shared.data.gsm8k_loader import default_gsm8k_zh_path, load_gsm8k, write_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect GSM8K loading (first K samples)")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help=f"GSM8K .json 或 .jsonl；默认使用仓库内 src/data/{default_gsm8k_zh_path().name}",
    )
    parser.add_argument(
        "--split",
        choices=("train", "test"),
        default="train",
        help="train / test；若文件无 split 字段则整文件视为该 split",
    )
    parser.add_argument(
        "--pilot-n",
        type=int,
        default=3,
        help="加载该 split 的前 N 条（inspect 时通常取 3）",
    )
    parser.add_argument(
        "--question-key",
        choices=("question", "question_zh"),
        default="question",
        help="题干字段：英文 question 或中文 question_zh",
    )
    parser.add_argument(
        "--write-jsonl",
        type=Path,
        default=None,
        help="若指定，将本批 pilot 样本写入该 JSONL 路径",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=3,
        help="打印前几条（默认 3；应 <= pilot-n 才有意义）",
    )
    args = parser.parse_args()

    data_path = args.data if args.data is not None else default_gsm8k_zh_path()
    samples = load_gsm8k(
        data_path,
        split=args.split,
        pilot_n=args.pilot_n,
        question_key=args.question_key,
    )
    print(f"加载 split={args.split!r}，pilot_n={args.pilot_n}，共 {len(samples)} 条\n")

    k = min(args.preview, len(samples))
    for i in range(k):
        print("=" * 60)
        print(f"#{i + 1}")
        print(json.dumps(samples[i], ensure_ascii=False, indent=2))

    if args.write_jsonl is not None:
        write_jsonl(samples, args.write_jsonl)
        print(f"\n已写入 JSONL: {args.write_jsonl.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
