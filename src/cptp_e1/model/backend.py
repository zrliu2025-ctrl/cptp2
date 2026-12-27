from __future__ import annotations

from typing import Any


def complete_placeholder(prompt: str, config: dict[str, Any]) -> str:
    _ = config
    return f"[placeholder completion for: {prompt[:40]}...]"
