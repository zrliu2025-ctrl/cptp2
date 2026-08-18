"""
预切分数据路径（``shared/data/train/*.jsonl`` / ``shared/data/test/*.jsonl``）。

E1/E2 默认从 ``train`` 池读入；E3 默认从 ``test`` 池读入，便于核对 train/test 无交集。
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

SplitName = Literal["train", "test"]

_DATA_ROOT = Path(__file__).resolve().parent


def data_root() -> Path:
    return _DATA_ROOT


def pre_split_train_jsonl(dataset_name: str) -> Path:
    """``train/{dataset}.jsonl``（如 ``train/gsm8k.jsonl``）。"""
    dn = (dataset_name or "gsm8k").strip().lower()
    return _DATA_ROOT / "train" / f"{dn}.jsonl"


def pre_split_test_jsonl(dataset_name: str) -> Path:
    """``test/{dataset}.jsonl``。"""
    dn = (dataset_name or "gsm8k").strip().lower()
    return _DATA_ROOT / "test" / f"{dn}.jsonl"


def default_e1_data_path(dataset_name: str) -> Path | None:
    """
    E1/E2 默认数据：若存在预切分 **train** JSONL 则返回该路径；否则 ``None``（由调用方回退到旧单文件）。
    """
    p = pre_split_train_jsonl(dataset_name)
    return p if p.is_file() else None


def default_e3_gsm8k_data_path() -> Path | None:
    """E3 默认 GSM8K 全量 test 池：``test/gsm8k.jsonl``。"""
    p = pre_split_test_jsonl("gsm8k")
    return p if p.is_file() else None


def infer_split_for_e1_data_path(data_path: Path, cli_split: SplitName) -> SplitName:
    """
    若 ``data_path`` 位于 ``.../train/`` 或 ``.../test/`` 下，则 **以目录名为准** 选择 split，
    避免整文件均为 train 行时用 ``--split test`` 过滤成空集。
    """
    name = data_path.expanduser().resolve().parent.name.lower()
    if name == "train":
        return "train"
    if name == "test":
        return "test"
    return cli_split


def resolve_e1_data_path(
    *,
    dataset_name: str,
    data_arg: Path | None,
    math500_default: Path,
    ceval_default: Path,
    gsm8k_legacy: Path,
) -> Path:
    """与 ``test_e1_closed_loop`` / 流水线一致的默认路径解析。"""
    if data_arg is not None:
        return data_arg
    pre = default_e1_data_path(dataset_name)
    if pre is not None:
        return pre
    dn = (dataset_name or "gsm8k").strip().lower()
    if dn == "math500":
        return math500_default
    if dn == "ceval_dev":
        return ceval_default
    return gsm8k_legacy
