#!/usr/bin/env python3
"""
E2 特征消融：在固定 boundary_labels 真值上重建 probe_dataset（含熵/概率特征），
对 2 个 task × 4 组特征分别训练 probe、跑离线 trigger，并汇总最优组合与相对 char_len baseline。

前置：``configs/e2/e2_probe.json`` 中 ``probe_dataset.boundary_jsonl`` 指向当前标注。

示例：
  PYTHONPATH=src .venv/bin/python scripts/e2/run_e2_probe_feat_ablation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e2.config_loader import load_e2_config  # noqa: E402
from e2.probe_dataset import (  # noqa: E402
    build_probe_dataset_from_boundary_jsonl,
    write_probe_jsonl,
)
from e2.probe_model import FEATURE_PRESET_ORDER, run_probe_train  # noqa: E402
from e2.trigger_policy import run_offline_trigger_hit_evaluation  # noqa: E402


def _refresh_probe_dataset(project_root: Path) -> Path:
    cfg = load_e2_config(project_root / "configs" / "e2" / "e2_probe.json")
    pd_cfg = cfg.get("probe_dataset") or {}
    bj = pd_cfg.get("boundary_jsonl")
    if not bj:
        raise ValueError("e2_probe.json 缺少 probe_dataset.boundary_jsonl")
    boundary_path = project_root / str(bj)
    out_path = project_root / str(pd_cfg.get("out_path") or "outputs/e2/probe_dataset/probe_dataset.jsonl")
    split = str(pd_cfg.get("split") or "train")
    rows, n_in = build_probe_dataset_from_boundary_jsonl(boundary_path, split=split)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_probe_jsonl(rows, out_path)
    print(
        f"[ablation] probe_dataset 已写出 {len(rows)} 行（输入非空行 {n_in}）-> {out_path}",
        file=sys.stderr,
    )
    return out_path


def _trigger_rates(summary_path: Path) -> dict[str, float | int]:
    d = json.loads(summary_path.read_text(encoding="utf-8"))
    strat = d.get("strategies") or {}
    ps = strat.get("highest_probe_score") or {}
    cl = strat.get("highest_step_char_len") or {}
    return {
        "n_samples": int(d.get("n_samples_evaluated") or 0),
        "probe_boundary": float(ps.get("boundary_hit_rate") or 0.0),
        "probe_fate": float(ps.get("fate_critical_hit_rate") or 0.0),
        "char_boundary": float(cl.get("boundary_hit_rate") or 0.0),
        "char_fate": float(cl.get("fate_critical_hit_rate") or 0.0),
    }


def main() -> int:
    cfg = load_e2_config(_ROOT / "configs" / "e2" / "e2_probe.json")
    probe_ds = _refresh_probe_dataset(_ROOT)

    tasks: tuple[str, ...] = ("boundary_label", "fate_critical_label")
    summary_all: dict[str, Any] = {"probe_dataset": str(probe_ds.resolve()), "runs": {}}

    for task in tasks:
        summary_all["runs"][task] = {}
        for preset in FEATURE_PRESET_ORDER:
            probe_dir = _ROOT / "outputs" / "e2" / "probe_ablation" / task / preset
            trig_dir = _ROOT / "outputs" / "e2" / "trigger_ablation" / task / preset
            print(f"\n>>> {task} / {preset}", file=sys.stderr)
            run_probe_train(
                cfg,
                _ROOT,
                task=task,  # type: ignore[arg-type]
                probe_dataset_path=probe_ds,
                out_dir=probe_dir,
                feature_preset=preset,
            )
            run_offline_trigger_hit_evaluation(
                test_predictions_jsonl=probe_dir / "test_predictions.jsonl",
                probe_dataset_jsonl=probe_ds,
                out_dir=trig_dir,
                random_seed=int((cfg.get("experiment") or {}).get("seed", 42)),
            )
            rates = _trigger_rates(trig_dir / "offline_trigger_summary.json")
            rates["beats_char_boundary"] = rates["probe_boundary"] > rates["char_boundary"]
            rates["beats_char_fate"] = rates["probe_fate"] > rates["char_fate"]
            summary_all["runs"][task][preset] = rates

    # 按 task 选 probe 策略下最优 preset（以 highest_probe_score 的 hit rate 为准）
    best_by_task: dict[str, dict[str, Any]] = {}
    for task in tasks:
        runs = summary_all["runs"][task]
        best_b = max(FEATURE_PRESET_ORDER, key=lambda p: runs[p]["probe_boundary"])
        best_f = max(FEATURE_PRESET_ORDER, key=lambda p: runs[p]["probe_fate"])
        best_by_task[task] = {
            "best_boundary_hit_preset": best_b,
            "best_boundary_hit_rate": runs[best_b]["probe_boundary"],
            "best_fate_hit_preset": best_f,
            "best_fate_hit_rate": runs[best_f]["probe_fate"],
            "char_len_baseline_boundary": runs[best_b]["char_boundary"],
            "char_len_baseline_fate": runs[best_f]["char_fate"],
        }

    summary_all["best_by_task"] = best_by_task
    def _max_cell(
        metric: str,
    ) -> tuple[str, str, float]:
        best_t, best_p, best_v = "", "", -1.0
        for t in tasks:
            for p in FEATURE_PRESET_ORDER:
                v = float(summary_all["runs"][t][p][metric])
                if v > best_v:
                    best_v, best_t, best_p = v, t, p
        return best_t, best_p, best_v

    gb_t, gb_p, gb_v = _max_cell("probe_boundary")
    gf_t, gf_p, gf_v = _max_cell("probe_fate")
    summary_all["global_best_probe_boundary"] = {"task": gb_t, "preset": gb_p, "rate": gb_v}
    summary_all["global_best_probe_fate"] = {"task": gf_t, "preset": gf_p, "rate": gf_v}

    out_summary = _ROOT / "outputs" / "e2" / "probe_ablation" / "summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary_all, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n========== 消融汇总 ==========", file=sys.stderr)
    for task in tasks:
        bb = best_by_task[task]
        print(f"\n[{task}]", file=sys.stderr)
        print(
            f"  boundary hit（highest_probe_score）最佳 preset: {bb['best_boundary_hit_preset']} "
            f"→ {bb['best_boundary_hit_rate']:.4f}",
            file=sys.stderr,
        )
        print(
            f"  fate-critical hit（highest_probe_score）最佳 preset: {bb['best_fate_hit_preset']} "
            f"→ {bb['best_fate_hit_rate']:.4f}",
            file=sys.stderr,
        )
        print(
            f"  同折 highest_step_char_len baseline: boundary={bb['char_len_baseline_boundary']:.4f}, "
            f"fate_critical={bb['char_len_baseline_fate']:.4f}",
            file=sys.stderr,
        )
        # 全局是否超过 char：在该 task 下任一 preset 的 probe 是否严格大于 char
        any_b = any(summary_all["runs"][task][p]["beats_char_boundary"] for p in FEATURE_PRESET_ORDER)
        any_f = any(summary_all["runs"][task][p]["beats_char_fate"] for p in FEATURE_PRESET_ORDER)
        print(
            f"  是否曾 **严格超过** char_len baseline: boundary={'是' if any_b else '否'}, "
            f"fate_critical={'是' if any_f else '否'}",
            file=sys.stderr,
        )

    print("\n--- 全局（8 格: 2 task × 4 preset）---", file=sys.stderr)
    print(
        f"  boundary hit（highest_probe_score）最高: task={gb_t}, preset={gb_p}, rate={gb_v:.4f}",
        file=sys.stderr,
    )
    print(
        f"  fate-critical hit（highest_probe_score）最高: task={gf_t}, preset={gf_p}, rate={gf_v:.4f}",
        file=sys.stderr,
    )
    char_at_gb = summary_all["runs"][gb_t][gb_p]["char_boundary"]
    char_at_gf = summary_all["runs"][gf_t][gf_p]["char_fate"]
    print(
        f"  上述格子内 char_len baseline: boundary={char_at_gb:.4f}, fate={char_at_gf:.4f}",
        file=sys.stderr,
    )
    print(
        f"  全局最优 probe 是否超过同格 char baseline: "
        f"boundary={'是' if gb_v > char_at_gb else '否'}, "
        f"fate_critical={'是' if gf_v > char_at_gf else '否'}",
        file=sys.stderr,
    )

    print(f"\n详细 JSON: {out_summary.resolve()}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
