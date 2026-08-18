#!/usr/bin/env python3
"""
人工抽查 step 切分质量（仅打印，不写文件）。

目标（E1）：
- 每题是否切成合理的 5–20 步
- 有没有切得过碎 / 过粗（整段当一步）
- prefix 重建后是否与原文（去空行后）一致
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


def _collapse_nonempty_lines(raw: str) -> str:
    lines = [ln.strip() for ln in (raw or "").splitlines() if ln.strip()]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="打印 step 切分与 prefix 重建用于人工抽查")
    ap.add_argument(
        "--in",
        dest="input_path",
        type=Path,
        default=_ROOT / "outputs" / "main_trajectories" / "main_test.jsonl",
        help="主轨迹 JSONL",
    )
    ap.add_argument("--n", type=int, default=5, help="抽查前 n 条（建议 3–5）")
    ap.add_argument(
        "--segment-mode",
        choices=("newline", "newline_plus_sentence_split"),
        default="newline",
        help="切分模式",
    )
    ap.add_argument("--max-tokens-per-step", type=int, default=50, help="单步 token 上限（粗估）")
    args = ap.parse_args()

    inp = args.input_path
    if not inp.is_file():
        print(f"输入不存在: {inp}", file=sys.stderr)
        return 1

    rows: list[dict] = []
    for line_no, line in enumerate(inp.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            print(f"第 {line_no} 行 JSON 解析失败: {e}", file=sys.stderr)
            return 1

    n = max(0, min(args.n, len(rows)))
    if n == 0:
        print("无可抽查样本。", file=sys.stderr)
        return 0

    for i, row in enumerate(rows[:n]):
        new_row = add_parsed_steps_to_record(
            dict(row),
            max_tokens_per_step=args.max_tokens_per_step,
            mode=args.segment_mode,
        )
        sid = str(new_row.get("sample_id", f"row_{i:04d}"))
        q = str(new_row.get("question", "")).strip()
        raw = str(row.get("raw_response", "") or "")
        steps = new_row.get("parsed_steps") or []
        joined = steps_to_prefix(steps)
        raw_collapsed = _collapse_nonempty_lines(raw)
        ok = joined == raw_collapsed

        print("=" * 100)
        print(f"[{i+1}/{n}] sample_id={sid}  segment_mode={args.segment_mode}  steps={len(steps)}")
        print("- question")
        print(q)
        print("- raw_response (original)")
        print(raw)
        print("- parsed_steps")
        for s in steps:
            step_id = int(s.get("step_id", -1))
            line_idx = int(s.get("line_idx", -1))
            tc = int(s.get("token_count", -1))
            text = str(s.get("step_text", ""))
            print(f"  - step_id={step_id:03d} line_idx={line_idx:03d} token≈{tc:03d} | {text}")
        print("- reconstructed_prefix = steps_to_prefix(parsed_steps)")
        print(joined)
        print(f"- prefix_matches_raw_nonempty_lines: {ok}")
        if not ok:
            print("- raw_nonempty_lines_collapsed")
            print(raw_collapsed)

    print("=" * 100)
    print("提示：理想情况下每题 5–20 步；过碎（>30）或过粗（<=2）建议重点看。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

