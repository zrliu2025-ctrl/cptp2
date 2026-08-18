#!/usr/bin/env python3
"""
按 ``probe_dataset_resplit.jsonl`` 中 ``split=test`` 的 ``sample_id`` 顺序，
从完整 ``GSM8K_zh.json`` 的 test 池取出对应题目，写出 ``test/gsm8k.jsonl``。

每行带 ``sample_id``（如 ``test_00173``），供 ``load_gsm8k`` 与 E3/E2 对齐。
未匹配或下标越界会报错并退出。

示例：
  PYTHONPATH=src python scripts/e3/build_test_gsm8k_jsonl_align_probe.py \\
    --resplit outputs/pipeline_runs/20260408T112612Z/e2/probe_train/probe_dataset_resplit.jsonl \\
    --gsm8k src/shared/data/GSM8K_zh.json \\
    --out src/shared/data/test/gsm8k.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from copy import deepcopy
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e3.discovery import load_test_sample_ids_from_resplit  # noqa: E402
from shared.data.gsm8k_loader import default_gsm8k_zh_path, filter_records_by_split, read_dataset_records  # noqa: E402


def _test_index(sid: str) -> int:
    m = re.fullmatch(r"test_0*(\d+)", sid.strip(), flags=re.I)
    if not m:
        raise ValueError(f"非 test_* sample_id: {sid!r}")
    return int(m.group(1), 10)


def main() -> int:
    ap = argparse.ArgumentParser(description="重写 test/gsm8k.jsonl 与 E2 probe test sample_id 对齐")
    ap.add_argument(
        "--resplit",
        type=Path,
        default=_ROOT / "outputs/pipeline_runs/20260408T112612Z/e2/probe_train/probe_dataset_resplit.jsonl",
        help="probe_dataset_resplit.jsonl",
    )
    ap.add_argument(
        "--gsm8k",
        type=Path,
        default=None,
        help="完整 GSM8K JSON；默认随附 GSM8K_zh.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=_SRC / "shared/data/test/gsm8k.jsonl",
        help="输出 JSONL",
    )
    ap.add_argument("--dry-run", action="store_true", help="只打印条数，不写文件")
    args = ap.parse_args()

    resplit = args.resplit if args.resplit.is_absolute() else _ROOT / args.resplit
    if not resplit.is_file():
        print(f"错误: 找不到 {resplit}", file=sys.stderr)
        return 1

    zh = args.gsm8k or default_gsm8k_zh_path()
    if not zh.is_absolute():
        zh = _ROOT / zh
    if not zh.is_file():
        print(f"错误: 找不到 {zh}", file=sys.stderr)
        return 1

    ids = load_test_sample_ids_from_resplit(resplit)
    if not ids:
        print("错误: resplit 中无 split=test 的 sample_id", file=sys.stderr)
        return 1

    records = read_dataset_records(zh)
    test_rows = filter_records_by_split(records, "test")
    n = len(test_rows)
    if n == 0:
        print("错误: GSM8K 中无 test 记录", file=sys.stderr)
        return 1

    out_lines: list[str] = []
    for sid in ids:
        idx = _test_index(sid)
        if idx < 0 or idx >= n:
            print(f"错误: {sid!r} 对应下标 {idx} 越界（test 共 {n} 条）", file=sys.stderr)
            return 1
        row = deepcopy(test_rows[idx])
        row["sample_id"] = sid
        row["split"] = "test"
        out_lines.append(json.dumps(row, ensure_ascii=False))

    out_path = args.out if args.out.is_absolute() else _ROOT / args.out
    print(f"将写出 {len(out_lines)} 行 -> {out_path}", flush=True)
    if args.dry_run:
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print("完成。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
