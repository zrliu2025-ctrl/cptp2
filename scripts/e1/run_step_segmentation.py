#!/usr/bin/env python3
"""
读取主轨迹 JSONL，按行切分 reasoning steps，写出带 ``parsed_steps`` 的 JSONL。

示例：
  python scripts/e1/run_step_segmentation.py --in outputs/main_trajectories/main_test.jsonl
  python scripts/e1/run_step_segmentation.py --in outputs/main_trajectories/train.jsonl --out outputs/segmented_trajectories/train_seg.jsonl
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

from shared.segmentation.step_segmenter import add_parsed_steps_to_record, steps_to_prefix  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="主轨迹 JSONL -> 带 parsed_steps 的 JSONL")
    p.add_argument(
        "--in",
        dest="input_path",
        type=Path,
        required=True,
        help="主轨迹 JSONL（如 outputs/main_trajectories/main_test.jsonl）",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="输出路径；默认 outputs/segmented_trajectories/<输入文件名>",
    )
    p.add_argument(
        "--max-tokens-per-step",
        type=int,
        default=50,
        help="单步超过该粗估 token 数则再切（newline_plus 时先按句号再字窗）",
    )
    p.add_argument(
        "--segment-mode",
        choices=("newline", "newline_plus_sentence_split"),
        default="newline",
        help="newline：仅换行+字窗；newline_plus_sentence_split：超长行先按句号切再字窗",
    )
    p.add_argument(
        "--check-prefix",
        action="store_true",
        help="stderr 打印首尾各一条：全量 steps 连接是否与 raw（去空行）粗一致",
    )
    args = p.parse_args()

    inp = args.input_path
    if not inp.is_file():
        print(f"输入不存在: {inp}", file=sys.stderr)
        return 1

    out = args.out
    if out is None:
        out = _ROOT / "outputs" / "segmented_trajectories" / inp.name
    out.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with inp.open(encoding="utf-8") as fin, out.open("w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"第 {line_no} 行 JSON 解析失败: {e}", file=sys.stderr)
                return 1
            new_row = add_parsed_steps_to_record(
                row,
                max_tokens_per_step=args.max_tokens_per_step,
                mode=args.segment_mode,
            )
            fout.write(json.dumps(new_row, ensure_ascii=False) + "\n")
            n += 1

            if args.check_prefix and n <= 1:
                steps = new_row.get("parsed_steps") or []
                joined = steps_to_prefix(steps)
                raw = (row.get("raw_response") or "").strip()
                raw_lines = [x.strip() for x in raw.splitlines() if x.strip()]
                raw_collapsed = "\n".join(raw_lines)
                print("[check first row] len(joined)=", len(joined), "len(raw_nonempty_lines)=", len(raw_collapsed), file=sys.stderr)
                print("prefix match (noise lines may differ):", joined == raw_collapsed, file=sys.stderr)

    print(f"写出 {n} 条 -> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
