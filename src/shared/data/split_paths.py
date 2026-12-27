from __future__ import annotations

from pathlib import Path
from typing import Literal

SplitName = Literal["train", "test"]

_DATA_ROOT = Path(__file__).resolve().parent


def data_root() -> Path:
    return _DATA_ROOT


def pre_split_train_jsonl(dataset_name: str) -> Path:
    dn = (dataset_name or "gsm8k").strip().lower()
    return _DATA_ROOT / "train" / f"{dn}.jsonl"


def pre_split_test_jsonl(dataset_name: str) -> Path:
    dn = (dataset_name or "gsm8k").strip().lower()
    return _DATA_ROOT / "test" / f"{dn}.jsonl"


def default_e1_data_path(dataset_name: str) -> Path | None:
    p = pre_split_train_jsonl(dataset_name)
    return p if p.is_file() else None


def default_e3_gsm8k_data_path() -> Path | None:
    p = pre_split_test_jsonl("gsm8k")
    return p if p.is_file() else None


def infer_split_for_e1_data_path(data_path: Path, cli_split: SplitName) -> SplitName:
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
