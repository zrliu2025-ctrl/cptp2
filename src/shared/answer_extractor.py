"""
从模型完整回复中抽取 GSM8K 风格预测答案（模型侧）。

优先级
------
1. 最后一次独立成行的 ``####`` 之后内容（与官方 GSM8K ``answer`` 格式一致）
2. 若无，则从**最后一句**中提取数值（取该句中最后一个数式匹配）
"""

from __future__ import annotations

import re

# 句末切分（含中英文标点）；用于界定「最后一句」
_SENTENCE_END_SPLIT = re.compile(r"(?<=[.!?。！？;；])\s+")

# 数值：整数/小数（含千分位）、简单分数、可选前导负号
_NUMBER_PATTERN = re.compile(
    r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?|\d+\s*/\s*\d+"
)


def _extract_after_hashes(text: str) -> str | None:
    """取文本中最后一次独立成行的 ``####`` 后的内容。"""
    if not text or not text.strip():
        return None
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("####"):
            frag = s[4:].strip()
            return frag if frag else None
    return None


def _last_sentence(text: str) -> str:
    """粗略取最后一句；若无句读则退回最后一行非空文本。"""
    t = text.strip()
    if not t:
        return ""
    parts = _SENTENCE_END_SPLIT.split(t)
    parts = [p.strip() for p in parts if p.strip()]
    if parts:
        return parts[-1]
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    return lines[-1] if lines else t


def _last_number_in_segment(segment: str) -> str | None:
    """在片段中找所有数值匹配，返回最后一个匹配的规范化子串（去掉千分位逗号旁空格）。"""
    if not segment:
        return None
    matches = list(_NUMBER_PATTERN.finditer(segment))
    if not matches:
        return None
    raw = matches[-1].group(0)
    return raw.replace(" ", "")


def extract_predicted_answer_raw(response: str) -> str:
    """
    抽取预测侧「最终答案」原始字符串。

    - 优先 ``####`` 行
    - 否则从最后一句中取最后一个数值；若该句无数，再尝试最后一行非空行的最后一个数值
    """
    if not response or not str(response).strip():
        return ""

    h = _extract_after_hashes(response)
    if h is not None:
        return h.strip()

    sent = _last_sentence(response)
    n = _last_number_in_segment(sent)
    if n is not None:
        return n

    lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
    if lines:
        n2 = _last_number_in_segment(lines[-1])
        if n2 is not None:
            return n2

    return ""
