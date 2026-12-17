"""Rollout-independent, inexpensive step features for CPTP V2."""

from __future__ import annotations

import math
import re
from typing import Any

FEATURE_NAMES = (
    "position_ratio", "step_char_log", "prefix_char_log", "step_number_count",
    "new_number_ratio", "operator_count", "equals_count", "question_overlap",
    "prefix_repeat_ratio", "uncertainty_count", "correction_count",
    "conclusion_marker", "unit_count", "step_index_log", "num_steps_log",
)

_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?")
_WORD = re.compile(r"[A-Za-z]+|[\u4e00-\u9fff]")
_OPERATORS = re.compile(r"[+\-*/×÷^]")
_UNCERTAINTY = ("maybe", "perhaps", "likely", "guess", "可能", "也许", "大概", "假设")
_CORRECTION = ("actually", "instead", "correction", "mistake", "重新", "修正", "错误", "应为")
_CONCLUSION = ("therefore", "thus", "hence", "answer", "因此", "所以", "答案", "结论")
_UNITS = ("dollar", "hour", "minute", "meter", "mile", "kg", "美元", "小时", "分钟", "米", "千克", "%")


def _tokens(text: str) -> set[str]:
    return {x.lower() for x in _WORD.findall(text or "")}


def _jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def independent_feature_dict(row: dict[str, Any]) -> dict[str, float]:
    """Features depend only on question, prefix, step text and position."""
    question = str(row.get("question", ""))
    prefix = str(row.get("prefix_text", ""))
    step = str(row.get("original_step_text", ""))
    lower = step.lower()
    nums = _NUMBER.findall(step)
    question_nums = set(_NUMBER.findall(question))
    new_nums = [x for x in nums if x not in question_nums]
    last_prefix_line = next((x for x in reversed(prefix.splitlines()) if x.strip()), "")
    step_index = int(row.get("step_index", 0) or 0)
    num_steps = max(1, int(row.get("num_steps", 1) or 1))
    return {
        "position_ratio": step_index / max(1, num_steps - 1),
        "step_char_log": math.log1p(len(step)),
        "prefix_char_log": math.log1p(len(prefix)),
        "step_number_count": float(len(nums)),
        "new_number_ratio": len(new_nums) / len(nums) if nums else 0.0,
        "operator_count": float(len(_OPERATORS.findall(step))),
        "equals_count": float(step.count("=")),
        "question_overlap": _jaccard(_tokens(step), _tokens(question)),
        "prefix_repeat_ratio": _jaccard(_tokens(step), _tokens(last_prefix_line)),
        "uncertainty_count": float(sum(lower.count(x) for x in _UNCERTAINTY)),
        "correction_count": float(sum(lower.count(x) for x in _CORRECTION)),
        "conclusion_marker": float(any(x in lower for x in _CONCLUSION)),
        "unit_count": float(sum(lower.count(x) for x in _UNITS)),
        "step_index_log": math.log1p(step_index),
        "num_steps_log": math.log1p(num_steps),
    }


def feature_vector(row: dict[str, Any]) -> list[float]:
    values = independent_feature_dict(row)
    return [values[name] for name in FEATURE_NAMES]
