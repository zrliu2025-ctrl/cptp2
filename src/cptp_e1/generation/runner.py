"""
生成 runner：调用 model.backend，可选记录 token 级轨迹（未实现）。

TODO(E1): 若需 CPTP，需暴露逐步生成或 logprobs 等；此处仅占位。
"""
from __future__ import annotations

from typing import Any

from cptp_e1.model import backend as model_backend


def run_generation(prompt: str, config: dict[str, Any]) -> dict[str, Any]:
    """返回最小 dict：text 与占位 metadata。"""
    text = model_backend.complete_placeholder(prompt, config)
    return {"text": text, "meta": {"stub": True}}
