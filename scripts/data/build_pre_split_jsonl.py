#!/usr/bin/env python3
"""
从仓库随附原始数据生成 ``src/shared/data/train/*.jsonl`` 与 ``test/*.jsonl``。

- **gsm8k**：按记录 ``split`` 字段写入 ``train/gsm8k.jsonl``、``test/gsm8k.jsonl``（与官方一致）。
- **math500**：默认仍按行序 **前 400 / 后 100** 写入合成 ``split``。若需与某次 probe 的 GroupShuffleSplit 完全一致，请改跑 ``scripts/data/export_math500_from_probe_resplit.py``（默认对齐 ``20260407T150006Z``）。
- **ceval_dev**：无 ``split`` 时按行序 **前 208 条 train / 后 52 条 test**（共 260），并写入合成 ``split``。

用法（仓库根）::

  python scripts/data/build_pre_split_jsonl.py

重新生成会覆盖同名 JSONL。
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

from shared.data.gsm8k_loader import default_gsm8k_zh_path, read_dataset_records  # noqa: E402
from shared.data.math500_loader import default_math500_path  # noqa: E402
from shared.data.ceval_dev_loader import default_ceval_dev_path  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_gsm8k(out_train: Path, out_test: Path) -> tuple[int, int]:
    src = default_gsm8k_zh_path()
    records = read_dataset_records(src)
    tr = [r for r in records if isinstance(r, dict) and r.get("split") == "train"]
    te = [r for r in records if isinstance(r, dict) and r.get("split") == "test"]
    _write_jsonl(out_train, tr)
    _write_jsonl(out_test, te)
    return len(tr), len(te)


def build_math500(out_train: Path, out_test: Path, *, n_train: int = 400, n_test: int = 100) -> tuple[int, int]:
    src = default_math500_path()
    records = read_dataset_records(src)
    n = len(records)
    if n < n_train + n_test:
        raise SystemExit(f"MATH-500 行数 {n} < {n_train}+{n_test}，无法按固定行序切分")
    if n != n_train + n_test:
        print(
            f"[WARN] MATH-500 行数={n}，与 {n_train}+{n_test} 不同；"
            f"使用连续块：train=[0:{n_train}) test=[{n_train}:{n_train + n_test})。",
            file=sys.stderr,
        )
    head = records[:n_train]
    tail = records[n_train : n_train + n_test]
    for r in head:
        if isinstance(r, dict):
            r["split"] = "train"
    for r in tail:
        if isinstance(r, dict):
            r["split"] = "test"
    _write_jsonl(out_train, [x for x in head if isinstance(x, dict)])
    _write_jsonl(out_test, [x for x in tail if isinstance(x, dict)])
    return len(head), len(tail)


def build_ceval(out_train: Path, out_test: Path, *, n_train: int = 208, n_test: int = 52) -> tuple[int, int]:
    src = default_ceval_dev_path()
    records = read_dataset_records(src)
    if len(records) < n_train + n_test:
        raise SystemExit(f"ceval_dev 记录不足 {n_train + n_test} 条: {len(records)}")
    head = records[:n_train]
    tail = records[n_train : n_train + n_test]
    for r in head:
        if isinstance(r, dict):
            r["split"] = "train"
    for r in tail:
        if isinstance(r, dict):
            r["split"] = "test"
    _write_jsonl(out_train, [x for x in head if isinstance(x, dict)])
    _write_jsonl(out_test, [x for x in tail if isinstance(x, dict)])
    return len(head), len(tail)


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 shared/data/train|test 预切分 JSONL")
    ap.add_argument("--project-root", type=Path, default=_ROOT)
    args = ap.parse_args()
    root = args.project_root.resolve()
    data = root / "src" / "shared" / "data"
    tr = data / "train"
    te = data / "test"

    g_tr, g_te = build_gsm8k(tr / "gsm8k.jsonl", te / "gsm8k.jsonl")
    print(f"[gsm8k] train={g_tr} test={g_te} -> {tr/'gsm8k.jsonl'} , {te/'gsm8k.jsonl'}")

    m_tr, m_te = build_math500(tr / "math500.jsonl", te / "math500.jsonl")
    print(f"[math500] train={m_tr} test={m_te} (行序切分)")

    c_tr, c_te = build_ceval(tr / "ceval_dev.jsonl", te / "ceval_dev.jsonl")
    print(f"[ceval_dev] train={c_tr} test={c_te} (行序切分)")

    print("完成。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
