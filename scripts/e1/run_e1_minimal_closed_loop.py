#!/usr/bin/env python3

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
