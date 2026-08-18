#!/usr/bin/env python3
"""
读取 bifurcation JSONL 与 segmented JSONL，计算 E1 统计、写出 ``summary.json`` / ``summary.csv`` 与图表。

额外输出（与主实验解耦，仅统计层）：
  - ``summary_coverage.json`` / ``per_sample_coverage.csv``：usable 步覆盖度
  - ``summary_position_bins.json``：归一化位置三分桶 CPTP 率
  - ``summary_step_index_exposure.json``：按绝对 step_index 的暴露与率
  - ``per_sample_full_summary.csv``、``cases_*.csv``：人工审查与附录
  - ``plots/cptp_rate_by_position_bin.png``、``plots/cptp_rate_by_step_index.png``（需 matplotlib）

示例：
  PYTHONPATH=src python scripts/e1/run_e1_statistics.py \\
    --bifurcation-jsonl outputs/bifurcation_labels/main_test_bifurcation.jsonl \\
    --segmented-jsonl outputs/segmented_trajectories/main_test.jsonl \\
    --out-dir results/e1
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e1.evaluation.e1_interpretive_report import render_interpretive_report_md  # noqa: E402
from e1.evaluation.e1_plotting import (  # noqa: E402
    render_cptp_position_figures,
    render_e1_figures,
    render_position_bin_rate_figure,
    render_step_index_exposure_figure,
)
from e1.evaluation.e1_statistics import (  # noqa: E402
    compute_coverage_summary,
    compute_e1_summary,
    compute_flip_metrics_summary,
    compute_per_sample_full_summary_rows,
    compute_position_bins_summary,
    compute_sample_level_risk_summary,
    compute_cptp_position_summary,
    compute_step_index_exposure_summary,
    load_bifurcation_jsonl,
    load_main_trajectory_correctness,
    load_segmented_sample_order,
    load_total_steps_from_segmented,
    load_usable_step_counts_from_segmented,
    write_case_shortlists,
    write_first_cptp_per_sample_csv,
    write_per_sample_coverage_csv,
    write_per_sample_full_summary_csv,
    write_sample_level_summary_csv,
    write_step_level_flip_metrics_csv,
    write_summary_csv,
    write_summary_json,
)

def _now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _maybe_load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _write_report(
    out_dir: Path,
    *,
    meta: dict,
    summary_coverage: dict | None = None,
    summary_position_bins: dict | None = None,
    summary_step_index_exposure: dict | None = None,
) -> None:
    """
    将分散的 summary 合并到 ``out_dir/report/`` 下：
    - report.json：机器读
    - report.md：人类读（含常用别名）
    """
    report_dir = out_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    s_core = _maybe_load_json(out_dir / "summary.json") or {}
    s_sample = _maybe_load_json(out_dir / "summary_sample_level.json") or {}
    s_pos = _maybe_load_json(out_dir / "summary_position.json") or {}
    s_flip = _maybe_load_json(out_dir / "summary_flip_metrics.json") or {}

    aliases = {
        "cptp_weak_density_over_tested_steps": s_core.get("cptp_density"),
        "tested_step_records": s_core.get("tested_step_records"),
        "cptp_density_denominator": s_core.get("cptp_density_denominator"),
        "samples_with_any_cptp": s_sample.get("samples_with_any_cptp"),
        "wrong_rate_given_has_cptp": s_sample.get("wrong_rate_given_has_cptp"),
        "wrong_rate_given_no_cptp": s_sample.get("wrong_rate_given_no_cptp"),
        "mean_first_cptp_pos_correct": s_pos.get("mean_first_cptp_pos_correct"),
        "mean_first_cptp_pos_wrong": s_pos.get("mean_first_cptp_pos_wrong"),
        "wrong_inducing_step_count": s_flip.get("wrong_inducing_step_count"),
        "cptp_flip_strong_steps_v1": s_flip.get("cptp_flip_strong_steps_v1") or s_flip.get("cptp_strong_steps"),
        "cptp_flip_strong_density_v1": s_flip.get("cptp_flip_strong_density_v1") or s_flip.get("cptp_strong_density"),
    }

    raw_extra: dict = {}
    if summary_coverage is not None:
        raw_extra["summary_coverage"] = summary_coverage
    if summary_position_bins is not None:
        raw_extra["summary_position_bins"] = summary_position_bins
    if summary_step_index_exposure is not None:
        raw_extra["summary_step_index_exposure"] = summary_step_index_exposure

    report = {
        **meta,
        "aliases": aliases,
        "raw": {
            "summary": s_core,
            "summary_sample_level": s_sample,
            "summary_position": s_pos,
            "summary_flip_metrics": s_flip,
            **raw_extra,
        },
        "notes": [
            "IMPORTANT: protocol cptp_strong (docs/e1_protocol.md) is a different concept from flip-based strong.",
            "This run reports flip-based strong as cptp_flip_strong_*_v1. Legacy fields cptp_strong_* are deprecated.",
            "cptp_density is computed over tested_step_records (i.e., the step records present in bifurcation JSONL), not all reasoning steps.",
            "Extended outputs: summary_coverage.json, per_sample_coverage.csv, summary_position_bins.json, summary_step_index_exposure.json, per_sample_full_summary.csv, cases_*.csv; plots under plots/ when matplotlib is available.",
        ],
    }

    (report_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 解读增强版 Markdown（与 report.json 同源数据；面向研究者，英文）
    (report_dir / "report.md").write_text(
        render_interpretive_report_md(report), encoding="utf-8"
    )


def _derive_out_dir_from_outputs_path(p: Path) -> Path | None:
    """
    若输入路径形如 ``<repo>/outputs/...``，则输出默认对齐到 ``<repo>/results/...``，
    并保持相同的相对目录结构，便于对照同一轮 run。
    """
    try:
        rel = p.resolve().relative_to((_ROOT / "outputs").resolve())
    except Exception:
        return None
    return (_ROOT / "results" / rel.parent).resolve()


def main() -> int:
    p = argparse.ArgumentParser(description="E1 统计与图表")
    p.add_argument(
        "--bifurcation-jsonl",
        type=Path,
        required=True,
        help="run_bifurcation_labeling 产出的 JSONL",
    )
    p.add_argument(
        "--segmented-jsonl",
        type=Path,
        required=True,
        help="用于每题 total_steps（len(parsed_steps)）",
    )
    p.add_argument(
        "--main-trajectory-jsonl",
        type=Path,
        default=None,
        help="主轨迹 JSONL（用于 sample-level 风险指标的 is_correct）；若不提供将尝试用 segmented 路径推断",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="写入目录；若不提供，默认与 inputs 的 outputs 目录同名对齐到 results/ 下",
    )
    p.add_argument("--no-plots", action="store_true", help="不生成 matplotlib 图")
    args = p.parse_args()

    rows = load_bifurcation_jsonl(args.bifurcation_jsonl)
    ts_map = load_total_steps_from_segmented(args.segmented_jsonl)
    summary = compute_e1_summary(rows, ts_map)

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = _derive_out_dir_from_outputs_path(args.bifurcation_jsonl)
        if out_dir is None:
            out_dir = _ROOT / "results" / "e1"
    out_dir.mkdir(parents=True, exist_ok=True)
    # run metadata（最小落盘，避免混 run）
    run_id = out_dir.name
    # step 选择策略元信息：尽量从 bifurcation 行里提取（若所有行一致）
    strategies = sorted({str(r.get("step_selection_strategy", "")).strip() for r in rows if str(r.get("step_selection_strategy", "")).strip()})
    step_selection = None
    if strategies:
        # 若不一致，也把全部记录下来，避免误导
        params_set = []
        for r in rows:
            st = str(r.get("step_selection_strategy", "")).strip()
            if not st:
                continue
            params_set.append(r.get("step_selection_params"))
        step_selection = {
            "strategies_observed": strategies,
            "strategy": strategies[0] if len(strategies) == 1 else None,
            "params_example": params_set[0] if params_set else None,
        }

    meta = {
        "run_id": run_id,
        "generated_at_utc": _now_ts(),
        "input_files": {
            "bifurcation_jsonl": str(args.bifurcation_jsonl.resolve()),
            "segmented_jsonl": str(args.segmented_jsonl.resolve()),
            "main_trajectory_jsonl": str(Path(args.main_trajectory_jsonl).resolve())
            if args.main_trajectory_jsonl is not None
            else None,
        },
        "config_path": None,
        "out_dir": str(out_dir.resolve()),
        "step_selection": step_selection,
    }

    summary = {**meta, **summary}
    write_summary_json(summary, out_dir / "summary.json")
    write_summary_csv(summary, out_dir / "summary.csv")

    print(f"summary -> {out_dir / 'summary.json'}", file=sys.stderr)
    print(f"        -> {out_dir / 'summary.csv'}", file=sys.stderr)

    # sample-level 风险指标（新增输出）
    main_path = args.main_trajectory_jsonl
    if main_path is None:
        # 轻量启发式：outputs/segmented_trajectories/X.jsonl -> outputs/main_trajectories/X.jsonl
        segp = args.segmented_jsonl
        try_guess = None
        parts = list(segp.parts)
        if "segmented_trajectories" in parts:
            parts2 = [("main_trajectories" if x == "segmented_trajectories" else x) for x in parts]
            try_guess = Path(*parts2)
        if try_guess and try_guess.is_file():
            main_path = try_guess
        else:
            # 兼容 closed_loop_smoke 的落盘方式：同目录下固定文件名
            sibling = Path(segp).resolve().parent / "main_trajectories.jsonl"
            if sibling.is_file():
                main_path = sibling
    main_correct: dict[str, bool] | None = None
    if main_path is None or not Path(main_path).is_file():
        print("WARN: 未提供/未能推断 main_trajectory_jsonl，跳过 sample-level 风险指标输出。", file=sys.stderr)
        sample_summary = None
    else:
        main_correct = load_main_trajectory_correctness(main_path)
        sample_summary = compute_sample_level_risk_summary(rows, main_correct)
        sample_summary = {**meta, **sample_summary}
        (out_dir / "summary_sample_level.json").write_text(json.dumps(sample_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        write_sample_level_summary_csv(sample_summary, out_dir / "summary_sample_level.csv")
        print(f"sample  -> {out_dir / 'summary_sample_level.json'}", file=sys.stderr)
        print(f"        -> {out_dir / 'summary_sample_level.csv'}", file=sys.stderr)
        print(
            "sample_summary:",
            "total_samples=",
            sample_summary.get("total_samples"),
            "samples_with_any_cptp=",
            sample_summary.get("samples_with_any_cptp"),
            "wrong_rate_given_has_cptp=",
            sample_summary.get("wrong_rate_given_has_cptp"),
            "wrong_rate_given_no_cptp=",
            sample_summary.get("wrong_rate_given_no_cptp"),
            file=sys.stderr,
        )

    # 位置分布聚合（新增输出）
    pos_summary = compute_cptp_position_summary(rows, ts_map)
    pos_summary = {**meta, **pos_summary}
    (out_dir / "summary_position.json").write_text(
        json.dumps(pos_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_first_cptp_per_sample_csv(pos_summary, ts_map, out_dir / "first_cptp_per_sample.csv")
    print(f"position -> {out_dir / 'summary_position.json'}", file=sys.stderr)
    print(f"        -> {out_dir / 'first_cptp_per_sample.csv'}", file=sys.stderr)

    # 终端摘要（简洁）
    print(
        "pos_summary:",
        "mean_first_cptp_pos_all=",
        pos_summary.get("mean_first_cptp_pos_all"),
        "mean_first_cptp_pos_correct=",
        pos_summary.get("mean_first_cptp_pos_correct"),
        "mean_first_cptp_pos_wrong=",
        pos_summary.get("mean_first_cptp_pos_wrong"),
        "num_samples_with_defined_first_cptp=",
        pos_summary.get("num_samples_with_defined_first_cptp"),
        file=sys.stderr,
    )

    # 命运翻转与 strong CPTP（v1）聚合（新增输出）
    flip_summary = compute_flip_metrics_summary(rows)
    flip_summary = {**meta, **flip_summary}
    (out_dir / "summary_flip_metrics.json").write_text(
        json.dumps(flip_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_step_level_flip_metrics_csv(rows, out_dir / "step_level_flip_metrics.csv")
    print(f"flip    -> {out_dir / 'summary_flip_metrics.json'}", file=sys.stderr)
    print(f"        -> {out_dir / 'step_level_flip_metrics.csv'}", file=sys.stderr)
    print(
        "flip_summary:",
        "wrong_inducing_step_count=",
        flip_summary.get("wrong_inducing_step_count"),
        "correcting_step_count=",
        flip_summary.get("correcting_step_count"),
        "cptp_strong_steps=",
        flip_summary.get("cptp_strong_steps"),
        "cptp_strong_density=",
        flip_summary.get("cptp_strong_density"),
        file=sys.stderr,
    )

    # ------------------------------------------------------------------
    # 扩展分析：覆盖度 / 位置分桶 / step_index 暴露 / per-sample 表 / case shortlist
    # ------------------------------------------------------------------
    usable_counts = load_usable_step_counts_from_segmented(args.segmented_jsonl)
    sample_order = load_segmented_sample_order(args.segmented_jsonl)
    summary_coverage = compute_coverage_summary(rows, usable_counts, step_selection)
    summary_coverage = {**meta, **summary_coverage}
    (out_dir / "summary_coverage.json").write_text(
        json.dumps(summary_coverage, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_per_sample_coverage_csv(
        summary_coverage.get("per_sample") or [], out_dir / "per_sample_coverage.csv"
    )
    print(f"coverage -> {out_dir / 'summary_coverage.json'}", file=sys.stderr)
    print(f"         -> {out_dir / 'per_sample_coverage.csv'}", file=sys.stderr)

    summary_position_bins = compute_position_bins_summary(rows, ts_map)
    summary_position_bins = {**meta, **summary_position_bins}
    (out_dir / "summary_position_bins.json").write_text(
        json.dumps(summary_position_bins, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"pos_bins -> {out_dir / 'summary_position_bins.json'}", file=sys.stderr)

    summary_step_index_exposure = compute_step_index_exposure_summary(rows)
    summary_step_index_exposure = {**meta, **summary_step_index_exposure}
    (out_dir / "summary_step_index_exposure.json").write_text(
        json.dumps(summary_step_index_exposure, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"step_idx -> {out_dir / 'summary_step_index_exposure.json'}", file=sys.stderr)

    per_sample_full_rows = compute_per_sample_full_summary_rows(
        rows,
        ts_map,
        usable_counts,
        main_correct,
        sample_order,
    )
    write_per_sample_full_summary_csv(per_sample_full_rows, out_dir / "per_sample_full_summary.csv")
    print(f"per_sample_full -> {out_dir / 'per_sample_full_summary.csv'}", file=sys.stderr)

    case_paths = write_case_shortlists(rows, per_sample_full_rows, out_dir)
    for k, cp in case_paths.items():
        print(f"cases/{k} -> {cp}", file=sys.stderr)

    if not args.no_plots:
        try:
            figs = render_e1_figures(summary, out_dir)
            for fp in figs:
                print(f"figure -> {fp}", file=sys.stderr)
            pos_figs = render_cptp_position_figures(pos_summary, out_dir)
            for fp in pos_figs:
                print(f"plot   -> {fp}", file=sys.stderr)
            bin_figs = render_position_bin_rate_figure(summary_position_bins, out_dir)
            for fp in bin_figs:
                print(f"plot   -> {fp}", file=sys.stderr)
            idx_figs = render_step_index_exposure_figure(summary_step_index_exposure, out_dir)
            for fp in idx_figs:
                print(f"plot   -> {fp}", file=sys.stderr)
        except ImportError as e:
            print(f"跳过绘图: {e}", file=sys.stderr)

    # 自动汇总报告（每次运行都生成）
    _write_report(
        out_dir,
        meta=meta,
        summary_coverage=summary_coverage,
        summary_position_bins=summary_position_bins,
        summary_step_index_exposure=summary_step_index_exposure,
    )
    print(f"report  -> {out_dir / 'report' / 'report.json'}", file=sys.stderr)
    print(f"        -> {out_dir / 'report' / 'report.md'}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
