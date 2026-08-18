#!/usr/bin/env python3
"""
一键运行：
1) scripts/e1/test_e1_closed_loop.py 生成 outputs/closed_loop_smoke/<ts>/...
2) scripts/e1/run_e1_statistics.py 读取产物并写入 results/... + results/.../report/*

示例：
  cd e1_cptp
  python scripts/e1/run_closed_loop_and_report.py \
  --samples 10 \
  --step-selection all \
  --top-k 3 \
  --model-id 1 \
  --seed 0

说明：
- 本脚本默认用“当前 python 解释器”去调用两段脚本，避免 python 环境不一致导致依赖缺失。
- `--` 之后的参数会原样透传给 closed loop 脚本（test_e1_closed_loop.py）。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)

def _latest_outputs_run_dir() -> Path | None:
    base = (_ROOT / "outputs" / "closed_loop_smoke").resolve()
    if not base.is_dir():
        return None
    # 按目录 mtime 取最新的一个（只认包含 bifurcation.jsonl 的目录）
    candidates: list[Path] = []
    for p in base.iterdir():
        if not p.is_dir():
            continue
        if (p / "bifurcation.jsonl").is_file() and (p / "segmented_trajectories.jsonl").is_file():
            candidates.append(p)
    if not candidates:
        return None
    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return candidates[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run closed loop then generate report")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="闭环产物输出目录；默认 outputs/closed_loop_smoke/<utc_timestamp>",
    )
    ap.add_argument("--no-plots", action="store_true", help="统计阶段不生成 matplotlib 图")

    # 常用参数：直接在 wrapper 暴露（便于无需写 -- 分隔符）
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--split", choices=("train", "test"), default=None)
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--question-key", choices=("question", "question_zh"), default=None)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--model-id", type=int, default=None)
    ap.add_argument("--models-json", type=Path, default=None)
    ap.add_argument("--main-max-tokens", type=int, default=None)
    ap.add_argument("--segment-mode", choices=("newline", "newline_plus_sentence_split"), default=None)
    ap.add_argument("--max-tokens-per-step", type=int, default=None)
    ap.add_argument("--steps-per-sample", type=int, default=None)
    ap.add_argument("--step-selection", choices=("first_n", "all", "uniform", "scan"), default=None)
    ap.add_argument("--scan-segments", type=int, default=None)
    ap.add_argument("--scan-per-segment", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--rollout-max-tokens", type=int, default=None)

    ap.add_argument(
        "passthrough",
        nargs=argparse.REMAINDER,
        help="`--` 后的参数会透传给 test_e1_closed_loop.py（例如：-- --model-id 3）",
    )
    args = ap.parse_args()

    py = sys.executable
    env = dict(os.environ)
    # 兼容仓库脚本：它们会自行把 src 加到 sys.path，但这里也给一个 PYTHONPATH，方便其它工具复用
    env["PYTHONPATH"] = str((_ROOT / "src").resolve()) + (
        (os.pathsep + env["PYTHONPATH"]) if env.get("PYTHONPATH") else ""
    )

    closed_loop_script = (_ROOT / "scripts" / "e1" / "test_e1_closed_loop.py").resolve()
    stats_script = (_ROOT / "scripts" / "e1" / "run_e1_statistics.py").resolve()

    if not closed_loop_script.is_file():
        raise FileNotFoundError(f"missing {closed_loop_script}")
    if not stats_script.is_file():
        raise FileNotFoundError(f"missing {stats_script}")

    closed_args: list[str] = []
    if args.out_dir is not None:
        closed_args += ["--out-dir", str(args.out_dir)]

    # wrapper 暴露的常用参数：只在显式提供时加入
    def add_opt(flag: str, v: object | None) -> None:
        if v is None:
            return
        closed_args.extend([flag, str(v)])

    add_opt("--seed", args.seed)
    add_opt("--split", args.split)
    add_opt("--samples", args.samples)
    add_opt("--question-key", args.question_key)
    add_opt("--data", args.data)
    add_opt("--model-id", args.model_id)
    add_opt("--models-json", args.models_json)
    add_opt("--main-max-tokens", args.main_max_tokens)
    add_opt("--segment-mode", args.segment_mode)
    add_opt("--max-tokens-per-step", args.max_tokens_per_step)
    add_opt("--steps-per-sample", args.steps_per_sample)
    add_opt("--step-selection", args.step_selection)
    add_opt("--scan-segments", args.scan_segments)
    add_opt("--scan-per-segment", args.scan_per_segment)
    add_opt("--top-k", args.top_k)
    add_opt("--rollout-max-tokens", args.rollout_max_tokens)

    passthrough = list(args.passthrough)
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]

    _run([py, str(closed_loop_script), *closed_args, *passthrough], env=env)

    out_dir = args.out_dir
    if out_dir is None:
        guessed = _latest_outputs_run_dir()
        if guessed is None:
            print(
                "\n[WARN] 你没有传 --out-dir，且我在 outputs/closed_loop_smoke/ 下找不到可用的最新 run 目录。\n"
                "建议重跑时加上 --out-dir；或者手动指定统计输入路径：\n"
                "  python scripts/e1/run_e1_statistics.py --bifurcation-jsonl <OUT>/bifurcation.jsonl --segmented-jsonl <OUT>/segmented_trajectories.jsonl\n",
                file=sys.stderr,
                flush=True,
            )
            return 0
        out_dir = guessed
        print(f"\n[INFO] 未提供 --out-dir，已自动选取最新 run: {out_dir}", file=sys.stderr, flush=True)

    bifur = (out_dir / "bifurcation.jsonl").resolve()
    seg = (out_dir / "segmented_trajectories.jsonl").resolve()
    main = (out_dir / "main_trajectories.jsonl").resolve()

    if not bifur.is_file():
        raise FileNotFoundError(f"missing {bifur}")
    if not seg.is_file():
        raise FileNotFoundError(f"missing {seg}")

    stats_cmd = [
        py,
        str(stats_script),
        "--bifurcation-jsonl",
        str(bifur),
        "--segmented-jsonl",
        str(seg),
    ]
    if main.is_file():
        stats_cmd += ["--main-trajectory-jsonl", str(main)]
    if args.no_plots:
        stats_cmd.append("--no-plots")

    _run(stats_cmd, env=env)

    # run_e1_statistics.py 会自动写入 results/.../report/report.*
    print("\n[DONE] 已生成统计与报告。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

