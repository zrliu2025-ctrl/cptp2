from __future__ import annotations

from typing import Any


def segment_placeholder(generation_output: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"id": 0, "text": generation_output.get("text", "")}]
