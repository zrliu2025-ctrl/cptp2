#!/usr/bin/env python3
"""
E1 **最小闭环**入口：在 ``test_e1_closed_loop.py`` 上固定「极少题数 + 极少步」默认参数，
用于快速验证：数据加载 → 主轨迹 → 分步 → 候选 → rollout → bifurcation 落盘。

默认（可被后续 CLI 参数覆盖）：
  --samples 2 --steps-per-sample 2 --top-k 2 --step-selection first_n --seed 0

需要可用的模型 HTTP 服务（``shared/model/models.json`` 与 ``--model-id``）。

示例：
  cd e1_cptp
  PYTHONPATH=src python scripts/e1/run_e1_minimal_closed_loop.py
  PYTHONPATH=src python scripts/e1/run_e1_minimal_closed_loop.py --model-id 1

完整闭环 + 统计报告请用：``scripts/e1/run_closed_loop_and_report.py``。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    target = (_ROOT / "scripts" / "e1" / "test_e1_closed_loop.py").resolve()
    if not target.is_file():
        print(f"错误: 缺少 {target}", file=sys.stderr)
        return 1

    env = dict(os.environ)
    src = str((_ROOT / "src").resolve())
    env["PYTHONPATH"] = src + ((os.pathsep + env["PYTHONPATH"]) if env.get("PYTHONPATH") else "")

    base = [
        sys.executable,
        str(target),
        "--samples",
        "2",
        "--steps-per-sample",
        "2",
        "--top-k",
        "2",
        "--step-selection",
        "first_n",
        "--seed",
        "0",
    ]
    cmd = base + sys.argv[1:]
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
