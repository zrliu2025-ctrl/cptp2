from __future__ import annotations

from typing import Any

from cptp_e1.model import backend as model_backend


def run_generation(prompt: str, config: dict[str, Any]) -> dict[str, Any]:
    text = model_backend.complete_placeholder(prompt, config)
    return {"text": text, "meta": {"stub": True}}
