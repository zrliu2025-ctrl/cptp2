"""
E1 数据入口：按 ``dataset_name`` 分发到 GSM8K / MATH-500 / ceval_dev 加载器，返回统一样本 dict。
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from shared.data.ceval_dev_loader import load_ceval_dev
from shared.data.gsm8k_loader import QuestionKey, SplitName, load_gsm8k
from shared.data.math500_loader import load_math500
from shared.data.schema import E1UnifiedSample, GSM8KSample

DatasetName = Literal["gsm8k", "math500", "ceval_dev"]


def load_e1_samples(
    dataset_name: str,
    dataset_path: str | Path,
    *,
    split: SplitName,
    pilot_n: int | None = None,
    pilot_from_end: bool = False,
    question_key: QuestionKey = "question",
) -> list[GSM8KSample] | list[E1UnifiedSample]:
    """
    加载 E1 闭环用样本列表；``math500`` / ``ceval_dev`` 时每条含对应 ``dataset_name``。

    ``pilot_from_end``：见各 loader；为真时取 split 内末尾 ``pilot_n`` 条且 ``sample_id`` 全局编号。
    """
    dn = (dataset_name or "gsm8k").strip().lower()
    path = Path(dataset_path)
    if dn == "math500":
        return load_math500(path, split=split, pilot_n=pilot_n, pilot_from_end=pilot_from_end)
    if dn == "ceval_dev":
        return load_ceval_dev(path, split=split, pilot_n=pilot_n, pilot_from_end=pilot_from_end)
    if dn == "gsm8k":
        return load_gsm8k(
            path,
            split=split,
            pilot_n=pilot_n,
            pilot_from_end=pilot_from_end,
            question_key=question_key,
        )
    raise ValueError(f"不支持的 dataset_name: {dataset_name!r}（支持 gsm8k、math500、ceval_dev）")
