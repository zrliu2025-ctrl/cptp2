#!/usr/bin/env python3
"""
E2 收口实验 1：最优配置（默认 fate_critical_label + entropy_plus_gap）下多随机种子复验。

每个 seed 独立执行：train/test 划分、probe 训练、离线 trigger 评估（含 random 策略用同一 seed）。

输出 per-seed 命中率及 probe vs highest_step_char_len baseline 的均值、标准差、严格优于 baseline 的 seed 计数。

示例：
  PYTHONPATH=src python scripts/e2/run_e2_seed_stability.py \\
    --config configs/e2/e2_probe.json \\
    --seeds 42,43,44,45,46,47,48,49,50
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e2.config_loader import load_e2_config  # noqa: E402
from e2.probe_dataset import (  # noqa: E402
    build_probe_dataset_from_boundary_jsonl,
    write_probe_jsonl,
)
from e2.probe_model import run_probe_train  # noqa: E402
from e2.trigger_policy import run_offline_trigger_hit_evaluation  # noqa: E402


def _refresh_probe_dataset(project_root: Path, cfg: dict) -> Path:
    pd_cfg = cfg.get("probe_dataset") or {}
    bj = pd_cfg.get("boundary_jsonl")
    if not bj:
        raise ValueError("配置 probe_dataset.boundary_jsonl 未设置")
    boundary_path = project_root / str(bj)
    out_path = project_root / str(pd_cfg.get("out_path") or "outputs/e2/probe_dataset/probe_dataset.jsonl")
    split = str(pd_cfg.get("split") or "train")
    rows, n_in = build_probe_dataset_from_boundary_jsonl(boundary_path, split=split)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_probe_jsonl(rows, out_path)
    print(
        f"[stability] probe_dataset {len(rows)} 行（输入 {n_in}）-> {out_path}",
        file=sys.stderr,
    )
    return out_path


def _rates_from_summary_fixed(summary: dict) -> dict[str, float]:
    strat = summary.get("strategies") or {}
    ps = strat.get("highest_probe_score") or {}
    cl = strat.get("highest_step_char_len") or {}
    return {
        "probe_boundary": float(ps.get("boundary_hit_rate") or 0.0),
        "probe_fate": float(ps.get("fate_critical_hit_rate") or 0.0),
        "char_boundary": float(cl.get("boundary_hit_rate") or 0.0),
        "char_fate": float(cl.get("fate_critical_hit_rate") or 0.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="E2 最优配置多 seed 稳定性（probe + offline trigger）")
    ap.add_argument("--config", type=Path, default=_ROOT / "configs" / "e2" / "e2_probe.json")
    ap.add_argument(
        "--seeds",
        type=str,
        default="42,43,44,45,46,47,48,49,50",
        help="逗号分隔整数种子列表",
    )
    ap.add_argument("--task", type=str, default="fate_critical_label")
    ap.add_argument("--feature-preset", type=str, default="entropy_plus_gap")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=_ROOT / "outputs" / "e2" / "closing" / "seed_stability",
        help="每 seed 子目录与汇总 JSON 根目录",
    )
    ap.add_argument(
        "--skip-refresh-probe-dataset",
        action="store_true",
        help="不重建 probe_dataset.jsonl（沿用当前文件）",
    )
    args = ap.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if not seeds:
        print("错误: --seeds 为空", file=sys.stderr)
        return 1

    cfg = load_e2_config(args.config)
    probe_ds = (
        _ROOT / str((cfg.get("probe_dataset") or {}).get("out_path"))
        if args.skip_refresh_probe_dataset
        else None
    )
    if probe_ds is None or not probe_ds.is_file():
        probe_ds = _refresh_probe_dataset(_ROOT, cfg)
    else:
        probe_ds = probe_ds.resolve()
        print(f"[stability] 使用已有 probe_dataset: {probe_ds}", file=sys.stderr)

    out_root = args.out_dir
    if not out_root.is_absolute():
        out_root = _ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    per_seed: list[dict] = []
    pb_list: list[float] = []
    pf_list: list[float] = []
    cb_list: list[float] = []
    cf_list: list[float] = []
    beats_b = 0
    beats_f = 0

    for seed in seeds:
        sd = out_root / f"seed_{seed}"
        sd.mkdir(parents=True, exist_ok=True)
        print(f"\n[stability] seed={seed} -> {sd}", file=sys.stderr)
        run_probe_train(
            cfg,
            _ROOT,
            task=args.task,  # type: ignore[arg-type]
            probe_dataset_path=probe_ds,
            out_dir=sd,
            feature_preset=args.feature_preset,
            random_state=seed,
        )
        summary = run_offline_trigger_hit_evaluation(
            test_predictions_jsonl=sd / "test_predictions.jsonl",
            probe_dataset_jsonl=probe_ds,
            out_dir=sd,
            random_seed=seed,
        )
        r = _rates_from_summary_fixed(summary)
        r["seed"] = seed
        r["beats_char_boundary"] = r["probe_boundary"] > r["char_boundary"]
        r["beats_char_fate"] = r["probe_fate"] > r["char_fate"]
        per_seed.append(r)
        pb_list.append(r["probe_boundary"])
        pf_list.append(r["probe_fate"])
        cb_list.append(r["char_boundary"])
        cf_list.append(r["char_fate"])
        if r["beats_char_boundary"]:
            beats_b += 1
        if r["beats_char_fate"]:
            beats_f += 1

    def _ms(a: list[float]) -> tuple[float, float]:
        x = np.array(a, dtype=np.float64)
        return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0

    pb_m, pb_s = _ms(pb_list)
    pf_m, pf_s = _ms(pf_list)
    cb_m, cb_s = _ms(cb_list)
    cf_m, cf_s = _ms(cf_list)

    report = {
        "optimal_task": args.task,
        "optimal_feature_preset": args.feature_preset,
        "probe_dataset": str(probe_ds),
        "config": str(args.config.resolve()),
        "seeds": seeds,
        "per_seed": per_seed,
        "aggregate": {
            "n_seeds": len(seeds),
            "highest_probe_score": {
                "boundary_hit_rate_mean": pb_m,
                "boundary_hit_rate_std": pb_s,
                "fate_critical_hit_rate_mean": pf_m,
                "fate_critical_hit_rate_std": pf_s,
            },
            "highest_step_char_len_baseline": {
                "boundary_hit_rate_mean": cb_m,
                "boundary_hit_rate_std": cb_s,
                "fate_critical_hit_rate_mean": cf_m,
                "fate_critical_hit_rate_std": cf_s,
            },
            "n_seeds_probe_strictly_beats_char_on_boundary": beats_b,
            "n_seeds_probe_strictly_beats_char_on_fate_critical": beats_f,
        },
    }

    out_json = out_root / "seed_stability_summary.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n========== E2 稳定性汇总 ==========", file=sys.stderr)
    print(
        f"  highest_probe_score — boundary: mean={pb_m:.4f} std={pb_s:.4f}；"
        f"fate_critical: mean={pf_m:.4f} std={pf_s:.4f}",
        file=sys.stderr,
    )
    print(
        f"  highest_step_char_len — boundary: mean={cb_m:.4f} std={cb_s:.4f}；"
        f"fate_critical: mean={cf_m:.4f} std={cf_s:.4f}",
        file=sys.stderr,
    )
    print(
        f"  probe 严格优于 char baseline 的 seed 数: boundary={beats_b}/{len(seeds)}, "
        f"fate_critical={beats_f}/{len(seeds)}",
        file=sys.stderr,
    )
    print(f"  JSON: {out_json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
