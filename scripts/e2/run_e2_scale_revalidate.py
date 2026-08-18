#!/usr/bin/env python3
"""
E2 收口实验 3：扩样复验 — 在保持真值构造与最优配置（fate_critical_label + entropy_plus_gap）不变时，
使用更大 boundary 标注集重建 probe_dataset，再训练 probe 并跑离线 trigger。

默认读取 ``configs/e2/e2_probe_scale.json``（boundary 指向 ``boundary_labels_scale``）。
若扩样标注尚未生成，可先运行::

  PYTHONPATH=src python scripts/e2/run_e2_boundary_labeling.py \\
    --config configs/e2/e2_labeling_scale.json --overwrite

或使用 ``--fallback-boundary-jsonl`` 临时指定已有 boundary JSONL（例如主 corpus）。

示例：
  PYTHONPATH=src python scripts/e2/run_e2_scale_revalidate.py
  PYTHONPATH=src python scripts/e2/run_e2_scale_revalidate.py \\
    --fallback-boundary-jsonl outputs/e2/boundary_labels/boundary_labels.jsonl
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

from e2.config_loader import load_e2_config  # noqa: E402
from e2.probe_dataset import (  # noqa: E402
    build_probe_dataset_from_boundary_jsonl,
    write_probe_jsonl,
)
from e2.probe_model import run_probe_train  # noqa: E402
from e2.trigger_policy import run_offline_trigger_hit_evaluation  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="E2 扩样复验：最优配置 probe + offline trigger")
    ap.add_argument("--config", type=Path, default=_ROOT / "configs" / "e2" / "e2_probe_scale.json")
    ap.add_argument(
        "--fallback-boundary-jsonl",
        type=Path,
        default=None,
        help="当配置中的 boundary 文件不存在时改用此路径（不修改配置文件）",
    )
    ap.add_argument(
        "--note",
        type=str,
        default="",
        help="写入报告中的备注（例如实际使用的 corpus 说明）",
    )
    args = ap.parse_args()

    cfg = load_e2_config(args.config)
    pd_cfg = cfg.get("probe_dataset") or {}
    pt_cfg = cfg.get("probe_train") or {}
    bj = pd_cfg.get("boundary_jsonl")
    if not bj:
        print("错误: probe_dataset.boundary_jsonl 未配置", file=sys.stderr)
        return 1

    boundary_path = _ROOT / str(bj)
    if not boundary_path.is_file():
        if args.fallback_boundary_jsonl is not None:
            fb = args.fallback_boundary_jsonl
            boundary_path = fb if fb.is_absolute() else _ROOT / fb
        if not boundary_path.is_file():
            print(
                f"错误: boundary 不存在: {_ROOT / str(bj)}\n"
                "请先跑扩样标注: scripts/e2/run_e2_boundary_labeling.py --config configs/e2/e2_labeling_scale.json\n"
                "或传入 --fallback-boundary-jsonl 指向已有 boundary_labels.jsonl。",
                file=sys.stderr,
            )
            return 1
        print(f"[scale_reval] 使用 fallback boundary: {boundary_path}", file=sys.stderr)

    out_probe = _ROOT / str(pd_cfg.get("out_path") or "outputs/e2/probe_dataset/probe_dataset_scale.jsonl")
    split = str(pd_cfg.get("split") or "train")
    rows, n_in = build_probe_dataset_from_boundary_jsonl(boundary_path, split=split)
    Path(out_probe).parent.mkdir(parents=True, exist_ok=True)
    write_probe_jsonl(rows, Path(out_probe))
    print(
        f"[scale_reval] probe_dataset {len(rows)} 行（boundary 非空行 {n_in}）-> {out_probe}",
        file=sys.stderr,
    )

    train_out = _ROOT / str(pt_cfg.get("out_dir") or "outputs/e2/closing/scale_reval/probe_train")
    result = run_probe_train(
        cfg,
        _ROOT,
        probe_dataset_path=Path(out_probe),
        out_dir=Path(train_out),
        task=None,
        feature_preset=None,
        random_state=None,
    )
    m = result["metrics"]
    trig_out = Path(train_out).parent / "trigger_eval_offline"
    summary = run_offline_trigger_hit_evaluation(
        test_predictions_jsonl=Path(train_out) / "test_predictions.jsonl",
        probe_dataset_jsonl=Path(out_probe),
        out_dir=trig_out,
        random_seed=int((cfg.get("experiment") or {}).get("seed", 42)),
    )

    strat = summary.get("strategies") or {}
    ps = strat.get("highest_probe_score") or {}
    cl = strat.get("highest_step_char_len") or {}

    probe_fb = float(ps.get("fate_critical_hit_rate") or 0.0)
    char_fb = float(cl.get("fate_critical_hit_rate") or 0.0)
    probe_bb = float(ps.get("boundary_hit_rate") or 0.0)
    char_bb = float(cl.get("boundary_hit_rate") or 0.0)

    report = {
        "boundary_jsonl_used": str(boundary_path.resolve()),
        "probe_dataset": str(Path(out_probe).resolve()),
        "probe_train_out": str(Path(train_out).resolve()),
        "trigger_eval_out": str(trig_out.resolve()),
        "optimal_task": result["task"],
        "feature_preset": m.get("feature_preset"),
        "probe_metrics": {
            "accuracy": m.get("accuracy"),
            "precision": m.get("precision"),
            "recall": m.get("recall"),
            "f1": m.get("f1"),
            "roc_auc": m.get("roc_auc"),
            "average_precision": m.get("average_precision"),
            "n_train": m.get("n_train"),
            "n_test": m.get("n_test"),
        },
        "offline_trigger": {
            "n_samples_evaluated": summary.get("n_samples_evaluated"),
            "highest_probe_score": {
                "boundary_hit_rate": probe_bb,
                "fate_critical_hit_rate": probe_fb,
            },
            "highest_step_char_len_baseline": {
                "boundary_hit_rate": char_bb,
                "fate_critical_hit_rate": char_fb,
            },
            "probe_strictly_beats_char_on_boundary": probe_bb > char_bb,
            "probe_strictly_beats_char_on_fate_critical": probe_fb > char_fb,
        },
        "user_note": args.note or None,
    }

    rep_path = Path(train_out).parent / "scale_reval_report.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n========== E2 扩样复验 ==========", file=sys.stderr)
    print(f"  boundary: {boundary_path}", file=sys.stderr)
    print(f"  probe rows: {len(rows)}", file=sys.stderr)
    print(
        f"  probe metrics: acc={m.get('accuracy'):.4f} f1={m.get('f1'):.4f} "
        f"AP={m.get('average_precision')}",
        file=sys.stderr,
    )
    print(
        f"  offline fate_critical hit: probe={probe_fb:.4f} char_len={char_fb:.4f} "
        f"→ probe 严格优于 char? {report['offline_trigger']['probe_strictly_beats_char_on_fate_critical']}",
        file=sys.stderr,
    )
    print(
        f"  offline boundary hit: probe={probe_bb:.4f} char_len={char_bb:.4f} "
        f"→ probe 严格优于 char? {report['offline_trigger']['probe_strictly_beats_char_on_boundary']}",
        file=sys.stderr,
    )
    print(f"  报告: {rep_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
