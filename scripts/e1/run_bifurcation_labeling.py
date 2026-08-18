#!/usr/bin/env python3
"""
读取 ``outputs/rollouts/**/step_*.json`` 与主轨迹 JSONL，生成分叉 / CPTP 标注 JSONL。

示例：
  PYTHONPATH=src python scripts/e1/run_bifurcation_labeling.py \\
    --rollouts-dir outputs/rollouts \\
    --main-trajectory-jsonl outputs/main_trajectories/main_test.jsonl \\
    --out outputs/bifurcation_labels/main_test_bifurcation.jsonl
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

from e1.evaluation.bifurcation_labeler import build_all_labels  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="分叉判定与 CPTP 标注（JSONL）")
    p.add_argument(
        "--rollouts-dir",
        type=Path,
        default=_ROOT / "outputs" / "rollouts",
        help="``run_rollout_from_candidates`` 写出目录",
    )
    p.add_argument(
        "--main-trajectory-jsonl",
        type=Path,
        required=True,
        help="主轨迹 JSONL（含 sample_id、final_answer_normalized、gold_answer）",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=_ROOT / "outputs" / "bifurcation_labels" / "bifurcation.jsonl",
        help="输出 JSONL",
    )
    args = p.parse_args()

    try:
        rows = build_all_labels(args.rollouts_dir, args.main_trajectory_jsonl)
    except (OSError, FileNotFoundError, json.JSONDecodeError) as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n1 = sum(1 for r in rows if r.get("bifurcation_label") == 1)
    print(f"写出 {len(rows)} 行 -> {args.out}", file=sys.stderr)
    print(f"bifurcation_label=1 的步数: {n1}/{len(rows)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
