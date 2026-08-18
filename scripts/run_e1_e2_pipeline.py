#!/usr/bin/env python3
"""
一键跑通 E1（闭环 + 统计）与 E2（边界标注 → probe 数据集 → 训练 → 离线 trigger）。

产物默认写入 ``outputs/pipeline_runs/<UTC时间戳>/``，便于多轮实验隔离；也可用 ``--out-dir`` 固定目录。

示例：
  cd e1_cptp
  PYTHONPATH=src python scripts/run_e1_e2_pipeline.py --samples 20 --model-id 3 --seed 0

  # MATH-500：模型 3、test split 前 10 题（数据默认 src/shared/data/MATH-500.jsonl）
  PYTHONPATH=src python scripts/run_e1_e2_pipeline.py \
    --dataset-name math500 --samples 10 --model-id 3 --question-key question --split test --seed 0

  # MATH-500：显式数据路径 + 固定输出目录
  PYTHONPATH=src python scripts/run_e1_e2_pipeline.py \
    --dataset-name math500 --data src/shared/data/MATH-500.jsonl \
    --samples 10 --model-id 3 --question-key question \
    --out-dir outputs/pipeline_runs/math500_m3_n10

  # GSM8K 中文集（默认随附 GSM8K_zh.json）
  PYTHONPATH=src python scripts/run_e1_e2_pipeline.py \
    --dataset-name gsm8k --samples 20 --model-id 3 --question-key question_zh --seed 0

  # 已有 segmented，跳过 E1
  PYTHONPATH=src python scripts/run_e1_e2_pipeline.py --skip-e1 \
    --e1-segmented-jsonl outputs/closed_loop_smoke/xxx/segmented_trajectories.jsonl \
    --out-dir outputs/pipeline_runs/from_seg_only

  # 只打印将执行的命令（dry-run）
  PYTHONPATH=src python scripts/run_e1_e2_pipeline.py --samples 2 --dry-run

  # E2 边界标注默认带 --resume --skip-errors（可断点续跑、单步失败不拖死全批）；
  # 若需清空该次 run 的 boundary_labels 重来，请加 --e2-overwrite
  PYTHONPATH=src python scripts/run_e1_e2_pipeline.py \
    --dataset-name ceval_dev --samples 1000 --model-id 4 --split test \
    --out-dir outputs/pipeline_runs/ceval_n1000

  PYTHONPATH=src python scripts/run_e1_e2_pipeline.py \
    --dataset-name math500 --samples 50 --e2-overwrite \
    --out-dir outputs/pipeline_runs/math50_fresh_e2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from shared.data.ceval_dev_loader import default_ceval_dev_path  # noqa: E402
from shared.data.gsm8k_loader import default_gsm8k_zh_path  # noqa: E402
from shared.data.math500_loader import default_math500_path  # noqa: E402
from shared.data.split_paths import infer_split_for_e1_data_path, resolve_e1_data_path  # noqa: E402


def _now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _abs(root: Path, p: Path | str | None) -> str | None:
    if p is None:
        return None
    path = Path(p)
    return str(path.resolve() if path.is_absolute() else (root / path).resolve())


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _run(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    dry_run: bool,
) -> None:
    line = " ".join(cmd)
    print(f"\n$ {line}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True, env=env, cwd=str(cwd))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="E1 闭环+统计 → E2 标注+probe+trigger 一键流水线",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="本 run 根目录；默认 outputs/pipeline_runs/<UTC>",
    )
    ap.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    ap.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="用于子进程的 Python 解释器",
    )

    # ----- E1 闭环（test_e1_closed_loop.py）-----
    g1 = ap.add_argument_group("E1 闭环")
    g1.add_argument("--skip-e1", action="store_true", help="跳过 E1；须配合 --e1-segmented-jsonl")
    g1.add_argument(
        "--e1-segmented-jsonl",
        type=Path,
        default=None,
        help="--skip-e1 时使用的 segmented_trajectories.jsonl（仓库内相对路径或绝对路径）",
    )
    g1.add_argument("--seed", type=int, default=0)
    g1.add_argument(
        "--split",
        choices=("train", "test"),
        default="train",
        help="E1 默认与 ``train/*.jsonl`` 对齐；评测全文件时请显式 --split test 并指定 --data",
    )
    g1.add_argument("--samples", type=int, default=10, help="E1 主轨迹条数（题数）")
    g1.add_argument(
        "--samples-from-end",
        action="store_true",
        help="在该 split 内取末尾 --samples 条（与默认「从前往后」互斥语义）；见 test_e1_closed_loop",
    )
    g1.add_argument("--question-key", choices=("question", "question_zh"), default="question_zh")
    g1.add_argument(
        "--dataset-name",
        choices=("gsm8k", "math500", "ceval_dev"),
        default="gsm8k",
        help="E1 数据源：gsm8k / math500 / ceval_dev（影响默认数据路径与答案规范化口径）",
    )
    g1.add_argument(
        "--data",
        type=Path,
        default=None,
        help="数据文件；未指定时 gsm8k/math500/ceval_dev 优先用 src/shared/data/train/<name>.jsonl（见 scripts/data/build_pre_split_jsonl.py），否则回退旧默认",
    )
    g1.add_argument("--model-id", type=int, default=3)
    g1.add_argument("--models-json", type=Path, default=None, help="默认 shared/model/models.json")
    g1.add_argument("--main-max-tokens", type=int, default=2048)
    g1.add_argument(
        "--segment-mode",
        choices=("newline", "newline_plus_sentence_split"),
        default="newline",
    )
    g1.add_argument("--max-tokens-per-step", type=int, default=50)
    g1.add_argument(
        "--step-selection",
        choices=("first_n", "all", "uniform", "scan"),
        default="first_n",
    )
    g1.add_argument("--steps-per-sample", type=int, default=3)
    g1.add_argument("--scan-segments", type=int, default=3)
    g1.add_argument("--scan-per-segment", type=int, default=1)
    g1.add_argument("--top-k", type=int, default=3, help="E1 candidate / rollout 的 top_k")
    g1.add_argument("--rollout-max-tokens", type=int, default=2048)
    g1.add_argument(
        "--max-chat-retries",
        type=int,
        default=None,
        help="E1/E2 共用：Chat HTTP 失败后的最大重试次数（见 test_e1_closed_loop）；"
        "不传则使用环境变量 CPTP_HTTP_MAX_RETRIES（默认 8）",
    )

    g1b = ap.add_argument_group("E1 统计")
    g1b.add_argument("--skip-e1-stats", action="store_true", help="不跑 run_e1_statistics.py")

    # ----- E2 -----
    g2 = ap.add_argument_group("E2 边界标注")
    g2.add_argument(
        "--e2-model-id",
        type=int,
        default=None,
        help="默认与 --model-id 相同",
    )
    g2.add_argument(
        "--e2-top-k",
        type=int,
        default=None,
        help="默认与 --top-k 相同",
    )
    g2.add_argument(
        "--e2-max-samples",
        type=int,
        default=None,
        help="标注最多多少条轨迹；默认与 --samples 一致（跳过 E1 时默认不限制，即标注文件内全部）",
    )
    g2.add_argument("--e2-max-steps-per-sample", type=int, default=None)
    g2.add_argument("--e2-rollout-max-tokens", type=int, default=2048)
    g2.add_argument("--e2-rollout-greedy", action="store_true", help="标注阶段 greedy rollout")
    g2.add_argument(
        "--e2-rollout-temperature",
        type=float,
        default=1.0,
    )
    g2.add_argument(
        "--e2-overwrite",
        action="store_true",
        help="E2 边界标注清空重来：向 run_e2_boundary_labeling 传 --overwrite（与默认的 --resume 互斥）",
    )
    g2.add_argument(
        "--e2-no-overwrite",
        action="store_true",
        help="兼容旧参数：当前默认已对 E2 使用 --resume，不再默认 --overwrite；传此标志与不传等效",
    )

    g2b = ap.add_argument_group("E2 probe / trigger")
    g2b.add_argument(
        "--probe-task",
        choices=("boundary_label", "fate_critical_label"),
        default="fate_critical_label",
        help="与 configs/e2/e2_probe.json 的 probe_train.task 默认一致；可改为 boundary_label",
    )
    g2b.add_argument(
        "--probe-feature-preset",
        default="entropy_plus_gap",
        help="length_only | position_plus_length | entropy_plus_gap | all_features",
    )
    g2b.add_argument(
        "--probe-seed",
        type=int,
        default=None,
        help="probe 训练随机种子；默认与 --seed 相同",
    )
    g2b.add_argument("--probe-test-size", type=float, default=0.2)
    g2b.add_argument("--experiment-seed", type=int, default=None, help="写入配置的 experiment.seed；默认 --seed")

    args = ap.parse_args()

    if args.e2_no_overwrite and args.e2_overwrite:
        print("错误: --e2-no-overwrite 与 --e2-overwrite 不能同时使用", file=sys.stderr)
        return 1

    py = str(args.python.resolve())
    run_root = args.out_dir
    if run_root is None:
        run_root = _ROOT / "outputs" / "pipeline_runs" / _now_ts()
    run_root = run_root.resolve()
    e1_dir = run_root / "e1_closed_loop"
    e2_dir = run_root / "e2"
    gen_cfg_dir = run_root / "_generated_configs"

    env = dict(os.environ)
    src = str((_ROOT / "src").resolve())
    env["PYTHONPATH"] = src + ((os.pathsep + env["PYTHONPATH"]) if env.get("PYTHONPATH") else "")

    e2_model_id = args.e2_model_id if args.e2_model_id is not None else args.model_id
    e2_top_k = args.e2_top_k if args.e2_top_k is not None else args.top_k
    if args.skip_e1:
        if args.e1_segmented_jsonl is None:
            print("错误: --skip-e1 时必须提供 --e1-segmented-jsonl", file=sys.stderr)
            return 1
        seg_path = Path(_abs(_ROOT, args.e1_segmented_jsonl) or "")
        if not seg_path.is_file():
            print(f"错误: segmented 文件不存在: {seg_path}", file=sys.stderr)
            return 1
    else:
        seg_path = (e1_dir / "segmented_trajectories.jsonl").resolve()

    e2_max_samples = args.e2_max_samples
    if e2_max_samples is None:
        e2_max_samples = None if args.skip_e1 else args.samples

    exp_seed = args.experiment_seed if args.experiment_seed is not None else args.seed
    probe_seed = args.probe_seed if args.probe_seed is not None else args.seed

    # 相对仓库根的路径字符串（供 JSON 配置使用）
    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(_ROOT.resolve()))
        except ValueError:
            return str(p.resolve())

    boundary_jsonl = e2_dir / "boundary_labels.jsonl"
    probe_jsonl = e2_dir / "probe_dataset.jsonl"
    probe_train_dir = e2_dir / "probe_train"
    trigger_dir = e2_dir / "trigger_eval_offline"

    cfg_labeling: dict[str, Any] = {
        "experiment": {
            "id": "E2",
            "name": "pipeline_boundary_labeling",
            "seed": exp_seed,
        },
        "paths": {
            "data_dir": "data",
            "outputs_dir": "outputs",
            "results_dir": "results",
            "logs_dir": "logs",
        },
        "labeling": {
            "segmented_jsonl": _rel(seg_path),
            "out_jsonl": _rel(boundary_jsonl),
            "max_samples": e2_max_samples,
            "max_steps_per_sample": args.e2_max_steps_per_sample,
            "top_k": e2_top_k,
            "model_id": e2_model_id,
            "rollout_max_tokens": args.e2_rollout_max_tokens,
            "rollout_greedy": args.e2_rollout_greedy,
            "rollout_temperature": args.e2_rollout_temperature,
            "filter_fallback_when_empty": True,
            "filter_fallback_cap": None,
        },
    }
    cfg_probe: dict[str, Any] = {
        "experiment": {"id": "E2", "name": "pipeline_probe", "seed": exp_seed},
        "paths": {
            "data_dir": "data",
            "outputs_dir": "outputs",
            "results_dir": "results",
            "logs_dir": "logs",
        },
        "probe_dataset": {
            "boundary_jsonl": _rel(boundary_jsonl),
            "format": "jsonl",
            "out_path": _rel(probe_jsonl),
            "split": "train",
        },
        "probe_train": {
            "task": args.probe_task,
            "test_size": args.probe_test_size,
            "random_state": probe_seed,
            "max_iter": 200,
            "out_dir": _rel(probe_train_dir),
            "model_filename": "probe_logreg.joblib",
            "feature_preset": args.probe_feature_preset,
        },
    }
    cfg_trigger: dict[str, Any] = {
        "experiment": {"id": "E2", "name": "pipeline_trigger", "seed": exp_seed},
        "paths": {
            "data_dir": "data",
            "outputs_dir": "outputs",
            "results_dir": "results",
            "logs_dir": "logs",
        },
        "trigger_eval": {
            "test_predictions_jsonl": _rel(probe_train_dir / "test_predictions.jsonl"),
            "probe_dataset_jsonl": _rel(probe_jsonl),
            "out_dir": _rel(trigger_dir),
            "random_seed": exp_seed,
        },
    }

    f_label = gen_cfg_dir / "e2_labeling.pipeline.json"
    f_probe = gen_cfg_dir / "e2_probe.pipeline.json"
    f_trigger = gen_cfg_dir / "e2_trigger.pipeline.json"
    e2_dir.mkdir(parents=True, exist_ok=True)
    _write_json(f_label, cfg_labeling)
    _write_json(f_probe, cfg_probe)
    _write_json(f_trigger, cfg_trigger)

    script_closed = _ROOT / "scripts" / "e1" / "test_e1_closed_loop.py"
    script_stats = _ROOT / "scripts" / "e1" / "run_e1_statistics.py"
    script_bl = _ROOT / "scripts" / "e2" / "run_e2_boundary_labeling.py"
    script_pd = _ROOT / "scripts" / "e2" / "run_e2_probe_dataset.py"
    script_pt = _ROOT / "scripts" / "e2" / "run_e2_probe_train.py"
    script_te = _ROOT / "scripts" / "e2" / "run_e2_trigger_eval.py"

    # ---------- E1 closed loop ----------
    if not args.skip_e1:
        _e1_data = resolve_e1_data_path(
            dataset_name=args.dataset_name,
            data_arg=args.data,
            math500_default=default_math500_path(),
            ceval_default=default_ceval_dev_path(),
            gsm8k_legacy=default_gsm8k_zh_path(),
        )
        _e1_split = infer_split_for_e1_data_path(Path(_e1_data), args.split)  # type: ignore[arg-type]
        if _e1_split != args.split:
            print(
                f"[pipeline] E1 数据 {_e1_data} → split={_e1_split!r}（CLI --split 为 {args.split!r}）",
                file=sys.stderr,
                flush=True,
            )
        closed: list[str] = [
            py,
            str(script_closed),
            "--out-dir",
            str(e1_dir),
            "--seed",
            str(args.seed),
            "--split",
            _e1_split,
            "--dataset-name",
            args.dataset_name,
            "--samples",
            str(args.samples),
            "--question-key",
            args.question_key,
            "--model-id",
            str(args.model_id),
            "--main-max-tokens",
            str(args.main_max_tokens),
            "--segment-mode",
            args.segment_mode,
            "--max-tokens-per-step",
            str(args.max_tokens_per_step),
            "--step-selection",
            args.step_selection,
            "--steps-per-sample",
            str(args.steps_per_sample),
            "--scan-segments",
            str(args.scan_segments),
            "--scan-per-segment",
            str(args.scan_per_segment),
            "--top-k",
            str(args.top_k),
            "--rollout-max-tokens",
            str(args.rollout_max_tokens),
        ]
        if args.samples_from_end:
            closed.append("--samples-from-end")
        data_p = _abs(_ROOT, _e1_data)
        if data_p:
            closed += ["--data", data_p]
        mj_e1 = _abs(_ROOT, args.models_json)
        if mj_e1:
            closed += ["--models-json", mj_e1]
        if args.max_chat_retries is not None:
            closed += ["--max-chat-retries", str(args.max_chat_retries)]
        _run(closed, env=env, cwd=_ROOT, dry_run=args.dry_run)
    else:
        print(f"\n[跳过 E1] 使用 segmented: {seg_path}", flush=True)

    # ---------- E1 statistics ----------
    if not args.skip_e1_stats:
        bif = e1_dir / "bifurcation.jsonl"
        main_traj = e1_dir / "main_trajectories.jsonl"
        if args.skip_e1:
            print(
                "\n[WARN] --skip-e1 时未自动跑 E1 统计（缺少 bifurcation.jsonl）。"
                "如需统计请自行对应该次 E1 产物运行 run_e1_statistics.py。",
                file=sys.stderr,
            )
        elif bif.is_file() and seg_path.is_file():
            stats_cmd = [
                py,
                str(script_stats),
                "--bifurcation-jsonl",
                str(bif),
                "--segmented-jsonl",
                str(seg_path),
            ]
            if main_traj.is_file():
                stats_cmd += ["--main-trajectory-jsonl", str(main_traj)]
            _run(stats_cmd, env=env, cwd=_ROOT, dry_run=args.dry_run)
        elif not args.dry_run:
            print(f"[WARN] 跳过 E1 统计：缺少 {bif} 或 segmented", file=sys.stderr)

    # ---------- E2 ----------
    # 默认 --resume --skip-errors：与 run_e2_boundary_labeling 的落盘/容错一致；全量重写用 --e2-overwrite
    bl_cmd = [py, str(script_bl), "--config", str(f_label), "--skip-errors"]
    mj = _abs(_ROOT, args.models_json)
    if mj:
        bl_cmd += ["--models-json", mj]
    if args.e2_overwrite:
        bl_cmd.append("--overwrite")
    else:
        bl_cmd.append("--resume")
    if args.max_chat_retries is not None:
        bl_cmd += ["--max-chat-retries", str(args.max_chat_retries)]
    _run(bl_cmd, env=env, cwd=_ROOT, dry_run=args.dry_run)

    _run(
        [py, str(script_pd), "--config", str(f_probe), "--overwrite"],
        env=env,
        cwd=_ROOT,
        dry_run=args.dry_run,
    )

    pt_cmd = [
        py,
        str(script_pt),
        "--config",
        str(f_probe),
        "--task",
        args.probe_task,
        "--feature-preset",
        args.probe_feature_preset,
        "--seed",
        str(probe_seed),
    ]
    _run(pt_cmd, env=env, cwd=_ROOT, dry_run=args.dry_run)

    _run(
        [py, str(script_te), "--config", str(f_trigger)],
        env=env,
        cwd=_ROOT,
        dry_run=args.dry_run,
    )

    report = {
        "run_root": str(run_root),
        "e1_closed_loop_dir": str(e1_dir) if not args.skip_e1 else None,
        "segmented_trajectories_jsonl": str(seg_path),
        "e2_boundary_labels": str(boundary_jsonl),
        "e2_probe_dataset": str(probe_jsonl),
        "e2_probe_train_dir": str(probe_train_dir),
        "e2_trigger_eval_dir": str(trigger_dir),
        "generated_configs": {
            "labeling": str(f_label),
            "probe": str(f_probe),
            "trigger": str(f_trigger),
        },
        "argv": sys.argv,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    if not args.dry_run:
        _write_json(run_root / "pipeline_manifest.json", report)
    else:
        report["dry_run"] = True
        _write_json(run_root / "pipeline_manifest.json", report)

    print("\n[DONE] 流水线结束。", flush=True)
    print(f"  run_root: {run_root}", flush=True)
    print(f"  manifest: {run_root / 'pipeline_manifest.json'}", flush=True)
    print(f"  E2 offline trigger 汇总: {trigger_dir / 'offline_trigger_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
