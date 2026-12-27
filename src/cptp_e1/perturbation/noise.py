from __future__ import annotations

from typing import Any


def maybe_perturb(prompt: str, config: dict[str, Any]) -> str:
    pcfg = config.get("perturbation") or {}
    if not pcfg.get("enabled", False):
        return prompt
    return prompt
