#!/usr/bin/env python3
"""
E2 Probe 数据集：由 ``boundary_labels.jsonl`` 写出 ``probe_dataset.jsonl`` 或 CSV。

示例：
  PYTHONPATH=src python scripts/e2/run_e2_probe_dataset.py \
    --config configs/e2/e2_probe.json \
    --overwrite
  参数解释：
    --config: 配置文件路径
    --overwrite: 是否覆盖已存在的输出文件
    --boundary-jsonl: 边界标注结果文件路径
    --out: 输出文件路径
    --format: 输出格式
    --split: 数据集分割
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
from e2.probe_dataset import (  # noqa: E402
    build_probe_dataset_from_boundary_jsonl,
    summarize_probe_dataset_rows,
    write_probe_csv,
    write_probe_jsonl,
)


def _resolve(root: Path, p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (root / path)


def main() -> int:
    p = argparse.ArgumentParser(description="E2：boundary_labels.jsonl → probe 数据集（JSONL/CSV）")
    p.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "configs" / "e2" / "e2_probe.json",
        help="配置（.json 或 .yaml；yaml 需 PyYAML）",
    )
    p.add_argument("--boundary-jsonl", type=Path, default=None, help="覆盖配置 probe_dataset.boundary_jsonl")
    p.add_argument("--out", type=Path, default=None, help="覆盖输出文件路径")
    p.add_argument(
        "--format",
        choices=("jsonl", "csv"),
        default=None,
        help="覆盖 probe_dataset.format（jsonl|csv）",
    )
    p.add_argument("--split", type=str, default=None, help="ProbeDatasetRow.split（默认取配置）")
    p.add_argument("--overwrite", action="store_true", help="允许覆盖已存在输出文件")
    args = p.parse_args()

    cfg = load_e2_config(args.config)
    pd_cfg = cfg.get("probe_dataset") or {}

    bj = args.boundary_jsonl or pd_cfg.get("boundary_jsonl")
    if not bj:
        print("错误: 未配置 boundary_jsonl（probe_dataset.boundary_jsonl 或 --boundary-jsonl）", file=sys.stderr)
        return 1

    fmt = (args.format or pd_cfg.get("format") or "jsonl").lower()
    if fmt not in ("jsonl", "csv"):
        print(f"错误: format 须为 jsonl 或 csv，当前为 {fmt!r}", file=sys.stderr)
        return 1

    out_default = pd_cfg.get("out_path") or pd_cfg.get("out_jsonl")
    if not out_default:
        out_default = (
            "outputs/e2/probe_dataset/probe_dataset.csv"
            if fmt == "csv"
            else "outputs/e2/probe_dataset/probe_dataset.jsonl"
        )

    out_path = _resolve(_ROOT, args.out or out_default)
    if out_path.is_file() and not args.overwrite:
        print(f"错误: 输出已存在 {out_path}，请加 --overwrite 或换路径", file=sys.stderr)
        return 1

    split = args.split if args.split is not None else str(pd_cfg.get("split") or "train")
    boundary_path = _resolve(_ROOT, bj)

    if not boundary_path.is_file():
        print(f"错误: 找不到 boundary JSONL: {boundary_path}", file=sys.stderr)
        return 1

    try:
        rows, n_in = build_probe_dataset_from_boundary_jsonl(boundary_path, split=split)
    except (ValueError, OSError) as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1

    if fmt == "csv":
        write_probe_csv(rows, out_path)
    else:
        write_probe_jsonl(rows, out_path)

    stats = summarize_probe_dataset_rows(rows, n_input_nonempty_lines=n_in)

    print("--- E2 probe dataset ---")
    print(f"  输入 boundary_labels 非空行数: {stats['n_input_nonempty_lines']}")
    print(f"  输出 probe dataset 条数:       {stats['n_output_rows']}")
    if stats["count_mismatch"]:
        print("  警告: 输入/输出条数不一致（不应出现）", file=sys.stderr)

    print(f"  boundary_label 分布: {stats['boundary_label_distribution']}")
    print(f"  fate_critical_label 分布: {stats['fate_critical_label_distribution']}")

    issues: list[str] = []
    if stats["step_char_len_zero"]:
        issues.append(f"step_char_len=0 × {stats['step_char_len_zero']}")
    if stats["step_token_len_est_zero"]:
        issues.append(f"step_token_len_est=0 × {stats['step_token_len_est_zero']}")
    if stats["missing_sample_id"]:
        issues.append(f"缺 sample_id × {stats['missing_sample_id']}")
    if stats["step_index_negative"]:
        issues.append(f"step_index<0 × {stats['step_index_negative']}")
    if stats["position_ratio_out_of_range_or_nan"]:
        issues.append(
            f"position_ratio 非 [0,1] 或 NaN（且 num_steps>1）× {stats['position_ratio_out_of_range_or_nan']}"
        )
    if issues:
        print("  空特征/异常值摘要:")
        for it in issues:
            print(f"    - {it}")
    else:
        print("  空特征/异常值摘要: 未发现上述问题")
    print(f"  已写出: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
