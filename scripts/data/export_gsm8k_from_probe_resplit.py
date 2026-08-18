#!/usr/bin/env python3
"""
从某次流水线的 ``probe_dataset_resplit.jsonl`` 与 **同次 E1 的 manifest**，
将 GSM8K 原始记录写入 ``src/shared/data/train/gsm8k.jsonl``、``test/gsm8k.jsonl``，
使预切分与 **probe 的 GroupShuffleSplit（split 列 train/test）** 完全一致。

``sample_id`` 须为 E1 使用的 ``{e1_split}_{index:05d}``（如 ``test_00042`` 表示在 manifest 的
``split`` + ``samples`` 截断池中的下标 42）。

**注意**：写出后这两个 JSONL **仅含该次 run 的题子集**（如 500 题），不再等同官方全量
train/test；若需全量请重新跑 ``scripts/data/build_pre_split_jsonl.py``。

用法::

  python scripts/data/export_gsm8k_from_probe_resplit.py --run-root outputs/pipeline_runs/20260408T112612Z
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

from shared.data.gsm8k_loader import _filter_by_split, _read_all_records, default_gsm8k_zh_path  # noqa: E402

_SAMPLE_ID_RE = re.compile(r"^(train|test)_(\d{5})$")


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
        raise ValueError(f"无法解析 GSM8K sample_id（期望 train|test_#####）: {sid!r}")
    return m.group(1), int(m.group(2), 10)


def _e1_pool_records(
    *,
    gsm8k_path: Path,
    e1_split: str,
    pilot_n: int | None,
) -> list[dict[str, Any]]:
    records = _read_all_records(gsm8k_path)
    filtered = _filter_by_split(records, e1_split)  # type: ignore[arg-type]
    if pilot_n is not None:
        n = max(0, int(pilot_n))
        filtered = filtered[: min(n, len(filtered))]
    return filtered


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="按 probe resplit 导出 train/test gsm8k.jsonl")
    ap.add_argument(
        "--run-root",
        type=Path,
        default=_ROOT / "outputs/pipeline_runs/20260408T112612Z",
        help="流水线 run 根目录（读 pipeline_manifest.json 与 e2/probe_train/probe_dataset_resplit.jsonl）",
    )
    ap.add_argument(
        "--resplit",
        type=Path,
        default=None,
        help="覆盖 resplit 路径（默认 run-root/e2/probe_train/probe_dataset_resplit.jsonl）",
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="覆盖 manifest 路径（默认 run-root/pipeline_manifest.json）",
    )
    ap.add_argument(
        "--out-train",
        type=Path,
        default=_ROOT / "src/shared/data/train/gsm8k.jsonl",
    )
    ap.add_argument(
        "--out-test",
        type=Path,
        default=_ROOT / "src/shared/data/test/gsm8k.jsonl",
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
    if str(a.get("dataset_name", "")).lower() != "gsm8k":
        print("错误: manifest 的 dataset_name 不是 gsm8k", file=sys.stderr)
        return 1

    e1_split = str(a.get("split", "test"))
    pilot_n = a.get("samples")
    pilot_n = int(pilot_n) if pilot_n is not None else None
    data_arg = a.get("data")
    gsm8k_path = Path(str(data_arg)) if data_arg else default_gsm8k_zh_path()
    if not gsm8k_path.is_absolute():
        gsm8k_path = root / gsm8k_path
    if not gsm8k_path.is_file():
        print(f"错误: 找不到 GSM8K 源: {gsm8k_path}", file=sys.stderr)
        return 1

    pool = _e1_pool_records(gsm8k_path=gsm8k_path, e1_split=e1_split, pilot_n=pilot_n)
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
                    f"[WARN] sample_id={sid!r} 前缀为 {pool_split!r}，与 manifest E1 split={e1_split!r} 不一致，仍按下标取池内记录",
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
    if len(tr_rows) != len(train_ids) or len(te_rows) != len(test_ids):
        return 1

    _write_jsonl(out_tr, tr_rows)
    _write_jsonl(out_te, te_rows)
    print(
        f"[ok] train={len(tr_rows)} -> {out_tr}\n"
        f"     test={len(te_rows)} -> {out_te}\n"
        f"     e1_pool={len(pool)} (split={e1_split!r}, samples cap={pilot_n})\n"
        f"     source={gsm8k_path}\n"
        f"     resplit={resplit}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
