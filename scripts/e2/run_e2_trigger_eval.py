#!/usr/bin/env python3
"""
E2 离线 trigger 评估：基于 ``test_predictions.jsonl`` + ``probe_dataset.jsonl`` 对齐标签，
比较 random / highest_position_ratio / highest_step_char_len / highest_probe_score 的命中率。

示例：
  PYTHONPATH=src python scripts/e2/run_e2_trigger_eval.py \
    --config configs/e2/e2_trigger.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e2.config_loader import load_e2_config  # noqa: E402
from e2.trigger_policy import STRATEGY_NAMES, run_trigger_eval  # noqa: E402


def _print_offline_summary(summary: dict) -> None:
    """从 ``run_offline_trigger_hit_evaluation`` 返回的 dict 打印可读结果。"""
    n = summary.get("n_samples_evaluated", 0)
    print(f"n_samples_evaluated={n}", file=sys.stderr)
    if summary.get("rows_skipped_missing_probe_merge") is not None:
        print(
            f"rows_skipped_missing_probe_merge={summary['rows_skipped_missing_probe_merge']}",
            file=sys.stderr,
        )
    strategies = summary.get("strategies") or {}
    for name in STRATEGY_NAMES:
        if name not in strategies:
            continue
        s = strategies[name]
        print(
            f"\n[{name}]",
            file=sys.stderr,
        )
        print(
            f"  boundary_hit_rate={s.get('boundary_hit_rate', 0):.4f} "
            f"({s.get('boundary_hits', 0)}/{s.get('n_samples', n)})",
            file=sys.stderr,
        )
        print(
            f"  fate_critical_hit_rate={s.get('fate_critical_hit_rate', 0):.4f} "
            f"({s.get('fate_critical_hits', 0)}/{s.get('n_samples', n)})",
            file=sys.stderr,
        )
        dist = s.get("step_index_distribution") or {}
        print(f"  step_index_distribution={dist}", file=sys.stderr)


def _print_offline_baselines_conclusion(summary: dict) -> None:
    """对比 ``highest_probe_score`` 与 random、``highest_step_char_len``（stderr 中文）。"""
    strategies = summary.get("strategies") or {}
    probe = strategies.get("highest_probe_score")
    rnd = strategies.get("random")
    char_len = strategies.get("highest_step_char_len")
    if not probe or not rnd or not char_len:
        return
    n = int(summary.get("n_samples_evaluated") or probe.get("n_samples") or 0)

    def _line(name: str, s: dict) -> str:
        bh = s.get("boundary_hit_rate", 0.0)
        fh = s.get("fate_critical_hit_rate", 0.0)
        return f"{name}: boundary={bh:.4f}, fate_critical={fh:.4f} (n={n})"

    print("\n--- 离线结论（与 random / step_char_len 对比）---", file=sys.stderr)
    print(f"  {_line('random', rnd)}", file=sys.stderr)
    print(f"  {_line('highest_step_char_len', char_len)}", file=sys.stderr)
    print(f"  {_line('highest_probe_score', probe)}", file=sys.stderr)

    pb, pr = float(probe["boundary_hit_rate"]), float(rnd["boundary_hit_rate"])
    pc, prc = float(probe["fate_critical_hit_rate"]), float(rnd["fate_critical_hit_rate"])
    cb = float(char_len["boundary_hit_rate"])
    cf = float(char_len["fate_critical_hit_rate"])

    b_vs_r = "优于" if pb > pr else ("持平" if abs(pb - pr) < 1e-9 else "未优于")
    b_vs_c = "优于" if pb > cb else ("持平" if abs(pb - cb) < 1e-9 else "未优于")
    f_vs_r = "优于" if pc > prc else ("持平" if abs(pc - prc) < 1e-9 else "未优于")
    f_vs_c = "优于" if pc > cf else ("持平" if abs(pc - cf) < 1e-9 else "未优于")

    print(
        f"  boundary：相对 random {b_vs_r}；相对 step_char_len 启发式 {b_vs_c}。",
        file=sys.stderr,
    )
    print(
        f"  fate_critical：相对 random {f_vs_r}；相对 step_char_len 启发式 {f_vs_c}。",
        file=sys.stderr,
    )
    print(
        "  说明：离线命中率依赖 ``test_predictions.jsonl`` 所覆盖的测试折步；"
        "样本很少时波动大，可用 scripts/e2/merge_segmented_trajectories_jsonl.py + e2_labeling_scale 扩容后再标注重训。",
        file=sys.stderr,
    )


def main() -> int:
    p = argparse.ArgumentParser(description="E2 离线 trigger 命中率评估")
    p.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "configs" / "e2" / "e2_trigger.json",
        help="配置（.json 无需 PyYAML；.yaml 需 pip install pyyaml）",
    )
    args = p.parse_args()
    cfg = load_e2_config(args.config)
    out_dir, offline_summary = run_trigger_eval(cfg, project_root=_ROOT)
    if offline_summary is not None:
        _print_offline_summary(offline_summary)
        _print_offline_baselines_conclusion(offline_summary)
    print(f"[E2] trigger eval out_dir={out_dir}.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
