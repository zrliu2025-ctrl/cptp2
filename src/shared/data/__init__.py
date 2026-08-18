"""
GSM8K 等数据加载子包（位于 ``shared/data``；顶层 ``data`` 包为兼容别名）。

对外可从此处导入常用符号。
"""

from shared.data.ceval_dev_loader import default_ceval_dev_path, load_ceval_dev
from shared.data.e1_dataset import load_e1_samples
from shared.data.gsm8k_loader import (
    default_gsm8k_zh_path,
    load_gsm8k,
    parse_gold_fields_for_dataset,
    read_dataset_records,
    write_jsonl,
)
from shared.data.math500_loader import default_math500_path, load_math500
from shared.data.schema import (
    FIELD_DATASET_NAME,
    FIELD_GOLD_ANSWER_NORMALIZED,
    FIELD_GOLD_ANSWER_RAW,
    FIELD_QUESTION,
    FIELD_SAMPLE_ID,
)

__all__ = [
    "default_ceval_dev_path",
    "default_gsm8k_zh_path",
    "default_math500_path",
    "load_e1_samples",
    "load_ceval_dev",
    "load_gsm8k",
    "load_math500",
    "parse_gold_fields_for_dataset",
    "read_dataset_records",
    "write_jsonl",
    "FIELD_SAMPLE_ID",
    "FIELD_QUESTION",
    "FIELD_GOLD_ANSWER_RAW",
    "FIELD_GOLD_ANSWER_NORMALIZED",
    "FIELD_DATASET_NAME",
]
