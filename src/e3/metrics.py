"""
E3 答案抽取、判分、flip 分类与 token 用量汇总（复用 shared 逻辑）。
"""

from __future__ import annotations

import time
from typing import Any, Literal

from shared.answer_extractor import extract_predicted_answer_raw
from shared.answer_normalizer import answers_equal, normalize_answer_for_dataset
from shared.data.schema import FIELD_GOLD_ANSWER_NORMALIZED, GSM8KSample

FlipType = Literal["none", "wrong_to_right", "right_to_wrong", "wrong_to_wrong"]


def normalize_pred(raw: str, sample: GSM8KSample) -> str:
    dn = sample.get("dataset_name")
    return normalize_answer_for_dataset(
        extract_predicted_answer_raw(raw),
        dn if isinstance(dn, str) else None,
    )


def is_correct(raw_response: str, sample: GSM8KSample) -> tuple[str, bool]:
    """(规范化预测, 是否与 gold 一致)。"""
    pred_norm = normalize_pred(raw_response, sample)
    gold_norm = normalize_answer_for_dataset(
        sample[FIELD_GOLD_ANSWER_NORMALIZED],
        sample.get("dataset_name") if isinstance(sample.get("dataset_name"), str) else None,
    )
    return pred_norm, answers_equal(pred_norm, gold_norm)


def flip_type_for(solo_correct: bool, final_correct: bool) -> FlipType:
    if solo_correct == final_correct:
        return "none"
    if (not solo_correct) and final_correct:
        return "wrong_to_right"
    if solo_correct and (not final_correct):
        return "right_to_wrong"
    return "wrong_to_wrong"


def usage_to_int_pair(usage: dict[str, Any] | None) -> tuple[int, int]:
    """OpenAI 风格 ``usage`` → (prompt_tokens, completion_tokens)；缺失时 0。"""
    if not isinstance(usage, dict):
        return 0, 0
    try:
        pt = int(usage.get("prompt_tokens", 0) or 0)
    except (TypeError, ValueError):
        pt = 0
    try:
        ct = int(usage.get("completion_tokens", 0) or 0)
    except (TypeError, ValueError):
        ct = 0
    return pt, ct


def rough_token_estimate(text: str) -> int:
    """服务端未返回 usage 时的粗估（非关键路径）。"""
    s = text or ""
    if not s.strip():
        return 0
    return max(1, len(s) // 4)


class LatencyTimer:
    """简单 wall-clock 计时（毫秒）。"""

    def __init__(self) -> None:
        self._t0 = time.perf_counter()

    def ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0
