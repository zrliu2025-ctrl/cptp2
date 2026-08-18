"""
C-Eval dev 子集（``ceval_dev.json``）：选择题，与 GSM8K / MATH-500 统一的 ``E1UnifiedSample`` 形态。

原始字段：``question``（已含选项）、``answer``（选项字母）、``explaination``（数据文件内拼写）、
``category``、``subject`` 等。不修改源 JSON。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shared.data.gsm8k_loader import (
    SplitName,
    filter_records_by_split,
    parse_gold_fields_for_dataset,
    read_dataset_records,
)
from shared.data.schema import (
    FIELD_DATASET_NAME,
    FIELD_GOLD_ANSWER_NORMALIZED,
    FIELD_GOLD_ANSWER_RAW,
    FIELD_QUESTION,
    FIELD_SAMPLE_ID,
    FIELD_SPLIT,
    E1UnifiedSample,
)

_BUNDLED_CEVAL_DEV = "ceval_dev.json"


def default_ceval_dev_path() -> Path:
    """仓库内随附 ``ceval_dev.json`` 路径（与 ``gsm8k_loader`` 同目录）。"""
    return Path(__file__).resolve().parent / _BUNDLED_CEVAL_DEV


def _sample_id(split: SplitName, index_in_split: int) -> str:
    return f"ceval_dev_{split}_{index_in_split:05d}"


def record_to_sample(
    record: dict[str, Any],
    *,
    split: SplitName,
    index_in_split: int,
) -> E1UnifiedSample:
    q_text, raw_full, norm = parse_gold_fields_for_dataset("ceval_dev", record)
    meta: dict[str, Any] = {}
    for k in ("subject", "category"):
        v = record.get(k)
        if isinstance(v, str) and v.strip():
            meta[k] = v.strip()
    out: E1UnifiedSample = {
        FIELD_SAMPLE_ID: _sample_id(split, index_in_split),
        FIELD_SPLIT: split,
        FIELD_QUESTION: q_text,
        FIELD_GOLD_ANSWER_RAW: raw_full,
        FIELD_GOLD_ANSWER_NORMALIZED: norm,
        FIELD_DATASET_NAME: "ceval_dev",
    }
    if meta:
        out["sample_metadata"] = meta  # type: ignore[typeddict-item]
    return out


def load_ceval_dev(
    path: str | Path,
    *,
    split: SplitName,
    pilot_n: int | None = None,
    pilot_from_end: bool = False,
) -> list[E1UnifiedSample]:
    """
    从 ``ceval_dev.json``（JSON 数组）加载；无 ``split`` 字段时整文件视为请求的 ``split``。

    ``pilot_from_end`` 为真时取末尾 ``pilot_n`` 条，``sample_id`` 下标为全局位置（同 ``load_gsm8k``）。
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"数据文件不存在: {p.resolve()}")

    records = read_dataset_records(p)
    filtered = filter_records_by_split(records, split)
    n_all = len(filtered)
    base = 0
    if pilot_n is not None:
        if pilot_n < 0:
            raise ValueError("pilot_n 必须 >= 0")
        k = min(pilot_n, n_all)
        if k == 0:
            filtered = []
        elif pilot_from_end:
            filtered = filtered[-k:]
            base = n_all - k
        else:
            filtered = filtered[:k]

    return [record_to_sample(r, split=split, index_in_split=base + i) for i, r in enumerate(filtered)]


def write_jsonl(samples: list[E1UnifiedSample], path: str | Path) -> None:
    """将样本列表写入 JSONL（UTF-8）。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
