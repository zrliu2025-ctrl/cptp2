"""
扰动算子占位：如 prompt 改写、温度扫描等。

TODO(E1): 与 configs.perturbation 联动。
"""
from __future__ import annotations

from typing import Any


def maybe_perturb(prompt: str, config: dict[str, Any]) -> str:
    """若配置关闭扰动则原样返回。"""
    pcfg = config.get("perturbation") or {}
    if not pcfg.get("enabled", False):
        return prompt
    # TODO: 实现具体扰动
    return prompt
