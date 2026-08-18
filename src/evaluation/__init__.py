"""
兼容别名（deprecated）：历史 ``from evaluation....`` 仍可用。

- 答案工具 → ``shared.answer_extractor`` / ``shared.answer_normalizer``
- E1 分叉与统计 → ``e1.evaluation....``
"""

from __future__ import annotations

from e1.evaluation.bifurcation_labeler import (
    bifurcation_label_from_distinct_count,
    build_all_labels,
    build_label_row_from_rollout_dict,
    distinct_normalized_answers,
)
from e1.evaluation.e1_statistics import (
    compute_e1_summary,
    load_bifurcation_jsonl,
    load_total_steps_from_segmented,
    write_summary_csv,
    write_summary_json,
)
from shared.answer_extractor import extract_predicted_answer_raw
from shared.answer_normalizer import answers_equal, normalize_numeric_answer

__all__ = [
    "answers_equal",
    "bifurcation_label_from_distinct_count",
    "build_all_labels",
    "build_label_row_from_rollout_dict",
    "compute_e1_summary",
    "distinct_normalized_answers",
    "extract_predicted_answer_raw",
    "load_bifurcation_jsonl",
    "load_total_steps_from_segmented",
    "normalize_numeric_answer",
    "write_summary_csv",
    "write_summary_json",
]
