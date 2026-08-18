#!/usr/bin/env python3
"""
E2 收口实验 2：机制解释 — 比较 non_boundary / boundary_only / fate_critical 三类 step 的
step_entropy 与 top1_top2_gap（样本数、均值、中位数）。

另：按轨迹定义「相变点」为首个 boundary=1 或 fate_critical=1 的步；汇总相变点**之前**所有 step
的熵/gap，与「临界点步」本身对比，用于判断相变点前是否更高熵、更小 gap。

示例：
  PYTHONPATH=src python scripts/e2/run_e2_mechanism_entropy_gap.py \\
    --probe-dataset outputs/e2/probe_dataset/probe_dataset.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Literal

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e2.probe_model import load_probe_dataset_jsonl  # noqa: E402
from e2.schema import ProbeDatasetRow  # noqa: E402

StepKind = Literal["non_boundary", "boundary_only", "fate_critical"]


def _ternary_kind(r: ProbeDatasetRow) -> StepKind:
    if r.fate_critical_label == 1:
        return "fate_critical"
    if r.boundary_label == 1:
        return "boundary_only"
    return "non_boundary"


def _stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0, "mean": None, "median": None}
    xs_sorted = sorted(xs)
    n = len(xs_sorted)
    return {
        "n": n,
        "mean": sum(xs_sorted) / n,
        "median": float(median(xs_sorted)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="E2 熵/gap 机制统计（三类 step + 相变点前）")
    ap.add_argument(
        "--probe-dataset",
        type=Path,
        default=_ROOT / "outputs" / "e2" / "probe_dataset" / "probe_dataset.jsonl",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=_ROOT / "outputs" / "e2" / "closing" / "mechanism_entropy_gap.json",
    )
    args = ap.parse_args()

    path = args.probe_dataset
    if not path.is_absolute():
        path = _ROOT / path
    if not path.is_file():
        print(f"错误: 文件不存在 {path}", file=sys.stderr)
        return 1

    rows = load_probe_dataset_jsonl(path)

    by_kind: dict[StepKind, list[ProbeDatasetRow]] = defaultdict(list)
    for r in rows:
        by_kind[_ternary_kind(r)].append(r)

    ternary_summary = {}
    for kind in ("non_boundary", "boundary_only", "fate_critical"):
        rs = by_kind[kind]
        ent = [float(r.step_entropy) for r in rs]
        gap = [float(r.top1_top2_gap) for r in rs]
        ternary_summary[kind] = {
            "step_entropy": _stats(ent),
            "top1_top2_gap": _stats(gap),
        }

    # 相变点：每样本首个 boundary=1 或 fate=1 的 step_index
    by_sample: dict[str, list[ProbeDatasetRow]] = defaultdict(list)
    for r in rows:
        if r.sample_id:
            by_sample[r.sample_id].append(r)
    for sid in by_sample:
        by_sample[sid].sort(key=lambda x: x.step_index)

    pre_ent: list[float] = []
    pre_gap: list[float] = []
    crit_ent: list[float] = []
    crit_gap: list[float] = []
    n_with_crit = 0
    n_only_pre = 0

    for sid, chain in by_sample.items():
        crit_idx: int | None = None
        for r in chain:
            if r.boundary_label == 1 or r.fate_critical_label == 1:
                crit_idx = r.step_index
                break
        if crit_idx is None:
            n_only_pre += 1
            for r in chain:
                pre_ent.append(float(r.step_entropy))
                pre_gap.append(float(r.top1_top2_gap))
            continue
        n_with_crit += 1
        for r in chain:
            if r.step_index < crit_idx:
                pre_ent.append(float(r.step_entropy))
                pre_gap.append(float(r.top1_top2_gap))
            elif r.step_index == crit_idx:
                crit_ent.append(float(r.step_entropy))
                crit_gap.append(float(r.top1_top2_gap))

    pre_e = _stats(pre_ent)
    pre_g = _stats(pre_gap)
    cr_e = _stats(crit_ent)
    cr_g = _stats(crit_gap)

    eps = 1e-9
    pre_ent_pos = [e for e, g in zip(pre_ent, pre_gap, strict=True) if e > eps]
    pre_gap_pos = [g for e, g in zip(pre_ent, pre_gap, strict=True) if e > eps]
    cr_ent_pos = [e for e in crit_ent if e > eps]
    cr_gap_pos = [g for e, g in zip(crit_ent, crit_gap, strict=True) if e > eps]

    pre_e_pos = _stats(pre_ent_pos)
    pre_g_pos = _stats(pre_gap_pos)
    cr_e_pos = _stats(cr_ent_pos)
    cr_g_pos = _stats(cr_gap_pos)

    higher_ent_before = (
        pre_e["mean"] is not None
        and cr_e["mean"] is not None
        and pre_e["mean"] > cr_e["mean"]
    )
    smaller_gap_before = (
        pre_g["mean"] is not None
        and cr_g["mean"] is not None
        and pre_g["mean"] < cr_g["mean"]
    )
    higher_ent_before_pos = (
        pre_e_pos["mean"] is not None
        and cr_e_pos["mean"] is not None
        and pre_e_pos["mean"] > cr_e_pos["mean"]
    )
    smaller_gap_before_pos = (
        pre_g_pos["mean"] is not None
        and cr_g_pos["mean"] is not None
        and pre_g_pos["mean"] < cr_g_pos["mean"]
    )

    report = {
        "probe_dataset": str(path.resolve()),
        "ternary_step_partition": {
            "definition": (
                "fate_critical: fate_critical_label==1；"
                "boundary_only: 非 fate 且 boundary_label==1；"
                "non_boundary: 其余"
            ),
            "per_class": ternary_summary,
        },
        "phase_transition_window": {
            "definition": (
                "临界点：该 sample 上首个 boundary_label==1 或 fate_critical_label==1 的 step；"
                "相变点前：同 sample 上 step_index 更小的所有 step；"
                "临界点步：恰为该 step 的特征（每样本至多 1 步）"
            ),
            "n_samples_with_critical_step": n_with_crit,
            "n_samples_without_any_critical_step": n_only_pre,
            "pre_critical_steps": {"step_entropy": pre_e, "top1_top2_gap": pre_g},
            "critical_step_itself": {"step_entropy": cr_e, "top1_top2_gap": cr_g},
            "subset_step_entropy_positive": {
                "definition": "仅统计 step_entropy>0 的步（多答案 rollout）；避免大量单分支步把相变前均值钉死在熵=0、gap=1。",
                "pre_critical_steps": {"step_entropy": pre_e_pos, "top1_top2_gap": pre_g_pos},
                "critical_step_itself": {"step_entropy": cr_e_pos, "top1_top2_gap": cr_g_pos},
                "mean_entropy_higher_before_than_at_critical": higher_ent_before_pos,
                "mean_gap_smaller_before_than_at_critical": smaller_gap_before_pos,
            },
            "interpretation_hint": {
                "mean_entropy_higher_before_than_at_critical_all_steps": higher_ent_before,
                "mean_gap_smaller_before_than_at_critical_all_steps": smaller_gap_before,
                "note": (
                    "全量相变前步常含大量单分支（熵=0、gap=1），宜同时看 ternary 三类表与 subset_step_entropy_positive；"
                    "若为 True，与「相变前更混乱（高熵）、分布更平（小 gap）」叙事一致。"
                ),
            },
        },
    }

    out_path = args.out_json
    if not out_path.is_absolute():
        out_path = _ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n========== E2 机制：熵 / top1-top2 gap ==========", file=sys.stderr)
    for kind in ("non_boundary", "boundary_only", "fate_critical"):
        block = ternary_summary[kind]
        print(f"\n[{kind}]", file=sys.stderr)
        for name in ("step_entropy", "top1_top2_gap"):
            s = block[name]
            print(
                f"  {name}: n={s['n']} mean={s['mean']} median={s['median']}",
                file=sys.stderr,
            )

    print("\n[相变点 vs 相变点前（均值对比）]", file=sys.stderr)
    print(
        f"  有临界点样本数={n_with_crit}，无临界点样本数={n_only_pre}",
        file=sys.stderr,
    )
    print(
        f"  相变点前 step_entropy: mean={pre_e['mean']} median={pre_e['median']} (n={pre_e['n']})",
        file=sys.stderr,
    )
    print(
        f"  临界点步 step_entropy: mean={cr_e['mean']} median={cr_e['median']} (n={cr_e['n']})",
        file=sys.stderr,
    )
    print(
        f"  相变点前 top1_top2_gap: mean={pre_g['mean']} median={pre_g['median']}",
        file=sys.stderr,
    )
    print(
        f"  临界点步 top1_top2_gap: mean={cr_g['mean']} median={cr_g['median']}",
        file=sys.stderr,
    )
    print(
        f"  结论（均值，全量相变前步）: 相变前熵更高? {higher_ent_before}；相变前 gap 更小? {smaller_gap_before}",
        file=sys.stderr,
    )
    print(
        f"  子集 step_entropy>0: 相变前 n={pre_e_pos['n']} mean_ent={pre_e_pos['mean']}；"
        f"临界点 n={cr_e_pos['n']} mean_ent={cr_e_pos['mean']}",
        file=sys.stderr,
    )
    print(
        f"  结论（子集均值）: 相变前熵更高? {higher_ent_before_pos}；相变前 gap 更小? {smaller_gap_before_pos}",
        file=sys.stderr,
    )
    print(f"\nJSON: {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
