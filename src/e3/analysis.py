"""Aggregate per-strategy summaries into comparison tables."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _fmt_rate(x: object) -> str:
    if x is None:
        return ""
    try:
        return f"{float(x):.4f}"
    except (TypeError, ValueError):
        return str(x)


def aggregate_summaries(
    strategy_dirs: list[Path],
    *,
    out_csv: Path,
    out_md: Path,
) -> None:
    rows: list[dict[str, str]] = []
    for d in strategy_dirs:
        sp = d / "summary.json"
        if not sp.is_file():
            continue
        try:
            s = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(s, dict):
            continue
        rows.append(
            {
                "strategy": str(s.get("strategy", d.name)),
                "accuracy": _fmt_rate(s.get("accuracy")),
                "wrong_to_right_count": str(s.get("wrong_to_right_count", "")),
                "right_to_wrong_count": str(s.get("right_to_wrong_count", "")),
                "avg_extra_tokens": _fmt_rate(s.get("avg_extra_tokens")),
                "avg_latency_ms": _fmt_rate(s.get("avg_latency_ms")),
                "boundary_hit_rate": _fmt_rate(s.get("boundary_hit_rate")),
                "fate_critical_hit_rate": _fmt_rate(s.get("fate_critical_hit_rate")),
                "num_samples": str(s.get("num_samples", "")),
                "solo_accuracy": _fmt_rate(s.get("solo_accuracy")),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    names = [
        "strategy",
        "accuracy",
        "solo_accuracy",
        "wrong_to_right_count",
        "right_to_wrong_count",
        "avg_extra_tokens",
        "avg_latency_ms",
        "boundary_hit_rate",
        "fate_critical_hit_rate",
        "num_samples",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in names})

    lines = [
        "| strategy | accuracy | wrong_to_right_count | right_to_wrong_count | avg_extra_tokens | avg_latency_ms | boundary_hit_rate | fate_critical_hit_rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['strategy']} | {r['accuracy']} | {r['wrong_to_right_count']} | {r['right_to_wrong_count']} | "
            f"{r['avg_extra_tokens']} | {r['avg_latency_ms']} | {r['boundary_hit_rate']} | {r['fate_critical_hit_rate']} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E3 汇总各策略 summary.json")
    ap.add_argument(
        "--root",
        type=Path,
        default=_ROOT / "outputs" / "e3" / "gsm8k_qwen9b_qwen27b",
        help="含各策略子目录的根路径",
    )
    ap.add_argument("--out-csv", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args(argv)

    root = args.root.resolve()
    if not root.is_dir():
        print(f"错误: 目录不存在 {root}", file=sys.stderr)
        return 1
    subdirs = [p for p in root.iterdir() if p.is_dir()]
    out_csv = args.out_csv or (root / "overall_comparison.csv")
    out_md = args.out_md or (root / "overall_comparison.md")
    aggregate_summaries(sorted(subdirs, key=lambda p: p.name), out_csv=out_csv, out_md=out_md)
    print(f"已写入 {out_csv} 与 {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
