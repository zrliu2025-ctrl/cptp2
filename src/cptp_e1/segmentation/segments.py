"""
分段策略占位：例如按句、按 token 窗口、按推理步骤等。

TODO(E1): 与 CPTP 操作化定义对齐后再实现。
"""
from __future__ import annotations

from typing import Any


def segment_placeholder(generation_output: dict[str, Any]) -> list[dict[str, Any]]:
    """占位：整段作为单一 segment。"""
    return [{"id": 0, "text": generation_output.get("text", "")}]
