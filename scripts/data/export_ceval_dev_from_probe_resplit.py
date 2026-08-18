#!/usr/bin/env python3
"""
从某次流水线的 ``probe_dataset_resplit.jsonl`` 与同目录 ``pipeline_manifest.json``，
将 **原始** ``ceval_dev.json`` 记录写入 ``src/shared/data/train/ceval_dev.jsonl``、
``test/ceval_dev.jsonl``，使预切分与 probe 的 ``split`` 列（train/test）一致。

``sample_id`` 须为 E1 形态 ``ceval_dev_{e1_split}_{index:05d}``（如 ``ceval_dev_test_00042`` 表示
manifest 的 ``split`` + ``samples`` 截断池中的下标 42）。

题池构造与 ``load_ceval_dev(..., pilot_from_end=False)`` 一致（含 ``samples`` 与全量长度的 ``min``）。

**注意**：写出后仅含该次 run 使用的子集，不再等同仓库内原先全量 ceval 预切分。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from shared.data.ceval_dev_loader import default_ceval_dev_path  # noqa: E402
from shared.data.gsm8k_loader import filter_records_by_split, read_dataset_records  # noqa: E402

_SAMPLE_ID_RE = re.compile(r"^ceval_dev_(train|test)_(\d{5})$")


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


def _parse_sample_id(sid: str) -> tuple[str, int]:
    m = _SAMPLE_ID_RE.match(sid.strip())
    if not m:
        raise ValueError(f"无法解析 CEval sample_id（期望 ceval_dev_train|test_#####）: {sid!r}")
    return m.group(1), int(m.group(2), 10)


def _e1_pool_records(*, ceval_path: Path, e1_split: str, pilot_n: int | None) -> list[dict[str, Any]]:
    records = read_dataset_records(ceval_path)
    filtered = filter_records_by_split(records, e1_split)  # type: ignore[arg-type]
    n_all = len(filtered)
    if pilot_n is None:
        return filtered
    k = min(max(0, int(pilot_n)), n_all)
    return filtered[:k]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="按 probe resplit 导出 train/test ceval_dev.jsonl")
    ap.add_argument(
        "--run-root",
        type=Path,
        default=_ROOT / "outputs/pipeline_runs/20260407T150050Z",
        help="流水线 run 根目录",
    )
    ap.add_argument("--resplit", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument(
        "--out-train",
        type=Path,
        default=_ROOT / "src/shared/data/train/ceval_dev.jsonl",
    )
    ap.add_argument(
        "--out-test",
        type=Path,
        default=_ROOT / "src/shared/data/test/ceval_dev.jsonl",
    )
    ap.add_argument("--project-root", type=Path, default=_ROOT)
    args = ap.parse_args()
    root = args.project_root.resolve()
    run_root = args.run_root if args.run_root.is_absolute() else root / args.run_root
    manifest = args.manifest or (run_root / "pipeline_manifest.json")
    if not manifest.is_absolute():
        manifest = root / manifest
    resplit = args.resplit or (run_root / "e2" / "probe_train" / "probe_dataset_resplit.jsonl")
    if not resplit.is_absolute():
        resplit = root / resplit
    out_tr = args.out_train if args.out_train.is_absolute() else root / args.out_train
    out_te = args.out_test if args.out_test.is_absolute() else root / args.out_test

    if not manifest.is_file():
        print(f"错误: 找不到 manifest: {manifest}", file=sys.stderr)
        return 1
    if not resplit.is_file():
        print(f"错误: 找不到 resplit: {resplit}", file=sys.stderr)
        return 1

    mf = json.loads(manifest.read_text(encoding="utf-8"))
    a = mf.get("args") or {}
    if str(a.get("dataset_name", "")).lower() != "ceval_dev":
        print("错误: manifest 的 dataset_name 不是 ceval_dev", file=sys.stderr)
        return 1

    e1_split = str(a.get("split", "test"))
    pilot_n = a.get("samples")
    pilot_n = int(pilot_n) if pilot_n is not None else None
    data_arg = a.get("data")
    ceval_path = Path(str(data_arg)) if data_arg else default_ceval_dev_path()
    if not ceval_path.is_absolute():
        ceval_path = root / ceval_path
    if not ceval_path.is_file():
        print(f"错误: 找不到 CEval 源: {ceval_path}", file=sys.stderr)
        return 1

    pool = _e1_pool_records(ceval_path=ceval_path, e1_split=e1_split, pilot_n=pilot_n)
    if not pool:
        print("错误: E1 题池为空", file=sys.stderr)
        return 1

    train_ids, test_ids = _ordered_unique_ids_by_split(resplit)

    def _rows(ids: list[str], out_split: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for sid in ids:
            pool_split, idx = _parse_sample_id(sid)
            if pool_split != e1_split:
                print(
                    f"[WARN] sample_id={sid!r} 中池前缀为 {pool_split!r}，与 manifest E1 split={e1_split!r} 不一致，仍按下标取池内记录",
                    file=sys.stderr,
                )
            if idx < 0 or idx >= len(pool):
                print(f"错误: sample_id={sid!r} 下标 {idx} 超出池长 {len(pool)}", file=sys.stderr)
                raise SystemExit(1)
            rec = dict(pool[idx])
            rec["split"] = out_split
            rows.append(rec)
        return rows

    tr_rows = _rows(train_ids, "train")
    te_rows = _rows(test_ids, "test")

    _write_jsonl(out_tr, tr_rows)
    _write_jsonl(out_te, te_rows)
    print(
        f"[ok] train={len(tr_rows)} -> {out_tr}\n"
        f"     test={len(te_rows)} -> {out_te}\n"
        f"     e1_pool={len(pool)} (split={e1_split!r}, samples cap={pilot_n})\n"
        f"     source={ceval_path}\n"
        f"     resplit={resplit}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
