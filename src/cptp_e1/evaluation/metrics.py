from __future__ import annotations

from typing import Any


def score_placeholder(segments: list[dict[str, Any]]) -> dict[str, float]:
    _ = segments
    return {"stub_score": 0.0}
