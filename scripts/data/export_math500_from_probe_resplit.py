#!/usr/bin/env python3
"""
从某次 run 的 ``probe_dataset_resplit.jsonl`` 中的 ``split`` 字段，
将 MATH-500 原题写入 ``src/shared/data/train/math500.jsonl`` 与 ``test/math500.jsonl``，
使预切分与 **probe 的 GroupShuffleSplit 训练/测试折** 完全一致。

默认对齐 ``outputs/pipeline_runs/20260407T150006Z/e2/probe_train/probe_dataset_resplit.jsonl``。

用法（仓库根）::

  python scripts/data/export_math500_from_probe_resplit.py
  python scripts/data/export_math500_from_probe_resplit.py --resplit path/to/probe_dataset_resplit.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from shared.data.gsm8k_loader import read_dataset_records  # noqa: E402
from shared.data.math500_loader import _sample_id_for_record, default_math500_path  # noqa: E402


def _ordered_unique_ids_by_split(resplit_path: Path) -> tuple[list[str], list[str]]:
    train_order: list[str] = []
    test_order: list[str] = []
    seen_tr: set[str] = set()
    seen_te: set[str] = set()
    with resplit_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            sid = str(r.get("sample_id", "")).strip()
            if not sid:
                continue
            sp = str(r.get("split", "")).lower()
            if sp == "train" and sid not in seen_tr:
                seen_tr.add(sid)
                train_order.append(sid)
            elif sp == "test" and sid not in seen_te:
                seen_te.add(sid)
                test_order.append(sid)
    return train_order, test_order


def _build_sid_to_record(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        sid = _sample_id_for_record(rec, "test", i)
        if sid not in out:
            out[sid] = rec
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="按 probe resplit 导出 train/test math500.jsonl")
    ap.add_argument(
        "--resplit",
        type=Path,
        default=_ROOT / "outputs/pipeline_runs/20260407T150006Z/e2/probe_train/probe_dataset_resplit.jsonl",
        help="probe_dataset_resplit.jsonl 路径",
    )
    ap.add_argument(
        "--math500-source",
        type=Path,
        default=default_math500_path(),
        help="原始 MATH-500.jsonl",
    )
    ap.add_argument(
        "--out-train",
        type=Path,
        default=_ROOT / "src/shared/data/train/math500.jsonl",
    )
    ap.add_argument(
        "--out-test",
        type=Path,
        default=_ROOT / "src/shared/data/test/math500.jsonl",
    )
    ap.add_argument("--project-root", type=Path, default=_ROOT)
    args = ap.parse_args()
    root = args.project_root.resolve()
    resplit = args.resplit if args.resplit.is_absolute() else root / args.resplit
    src = args.math500_source if args.math500_source.is_absolute() else root / args.math500_source
    out_tr = args.out_train if args.out_train.is_absolute() else root / args.out_train
    out_te = args.out_test if args.out_test.is_absolute() else root / args.out_test

    if not resplit.is_file():
        print(f"错误: 找不到 resplit: {resplit}", file=sys.stderr)
        return 1
    if not src.is_file():
        print(f"错误: 找不到 MATH-500: {src}", file=sys.stderr)
        return 1

    train_ids, test_ids = _ordered_unique_ids_by_split(resplit)
    records = read_dataset_records(src)
    sid_map = _build_sid_to_record(records)

    def _rows(ids: list[str], split_val: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for sid in ids:
            rec = sid_map.get(sid)
            if rec is None:
                print(f"[WARN] sample_id 在 MATH-500 源中未找到: {sid!r}", file=sys.stderr)
                continue
            row = dict(rec)
            row["split"] = split_val
            rows.append(row)
        return rows

    tr_rows = _rows(train_ids, "train")
    te_rows = _rows(test_ids, "test")
    if len(tr_rows) != len(train_ids) or len(te_rows) != len(test_ids):
        print("错误: 有 sample_id 未匹配到源数据，中止写出。", file=sys.stderr)
        return 1

    _write_jsonl(out_tr, tr_rows)
    _write_jsonl(out_te, te_rows)
    print(
        f"[ok] train={len(tr_rows)} -> {out_tr}\n     test={len(te_rows)} -> {out_te}\n"
        f"     resplit={resplit}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
