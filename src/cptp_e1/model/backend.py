"""
单模型调用接口占位。

TODO(E1): 对接 OpenAI-compatible chat、本地 llama.cpp 等之一；
本骨架不绑定具体实现。
"""
from __future__ import annotations

from typing import Any


def complete_placeholder(prompt: str, config: dict[str, Any]) -> str:
    """占位：不发起真实请求，仅返回固定串便于流水线贯通。"""
    _ = config
    return f"[placeholder completion for: {prompt[:40]}...]"
