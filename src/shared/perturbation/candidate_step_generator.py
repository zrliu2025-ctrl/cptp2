from __future__ import annotations

import copy
from typing import Any, TYPE_CHECKING

from shared.segmentation.step_segmenter import steps_to_prefix

if TYPE_CHECKING:
    from shared.model.model_service import ModelService

def strip_thinking_preamble(text: str) -> str:
    s = text
    for marker in ("`</think>`", "</think>"):
        if marker in s:
            i = s.find(marker) + len(marker)
            s = s[i:].lstrip()
            break
    return s.strip()


def finalize_candidate_step_text(
    raw: str,
    *,
    strip_thinking: bool,
    first_line_only: bool,
) -> str:
    s = raw
    if strip_thinking:
        s = strip_thinking_preamble(s)
    if not first_line_only:
        return s.strip()
    for line in s.splitlines():
        t = line.strip()
        if t:
            return t
    return s.strip()


def build_assistant_prefix_before_step(
    parsed_steps: list[dict[str, Any]],
    current_step_index: int,
) -> str:
    if current_step_index <= 0:
        return ""
    if current_step_index > len(parsed_steps):
        raise ValueError(
            f"current_step_index={current_step_index} 超出 parsed_steps 长度 {len(parsed_steps)}"
        )
    return steps_to_prefix(parsed_steps[:current_step_index])


def generate_candidate_steps_at_index(
    *,
    question: str,
    original_prompt: str,
    parsed_steps: list[dict[str, Any]],
    current_step_index: int,
    model: "ModelService",
    top_k: int = 3,
    max_step_tokens: int | None = None,
    stop_on_newline: bool = False,
    strip_thinking: bool = True,
    first_line_only: bool = True,
) -> dict[str, Any]:
    if not parsed_steps:
        raise ValueError("parsed_steps 为空")
    if current_step_index < 0 or current_step_index >= len(parsed_steps):
        raise ValueError(
            f"current_step_index 必须在 [0, {len(parsed_steps) - 1}] 内，收到 {current_step_index}"
        )

    orig = parsed_steps[current_step_index]
    original_step_copy = copy.deepcopy(orig)

    tc = int(orig.get("token_count") or 0)
    if max_step_tokens is None:
        max_step_tokens = max(64, min(384, max(tc, 1) * 2))

    model.user_prompt_for_prefix = original_prompt
    prefix = build_assistant_prefix_before_step(parsed_steps, current_step_index)

    cand_rows = model.generate_step_candidates_with_scores(
        prefix,
        top_k=top_k,
        stop_on_newline=stop_on_newline,
        max_tokens=max_step_tokens,
    )

    candidates: list[dict[str, Any]] = []
    for row in cand_rows:
        raw = row.get("candidate_text", "")
        text = finalize_candidate_step_text(
            raw,
            strip_thinking=strip_thinking,
            first_line_only=first_line_only,
        )
        candidates.append(
            {
                "candidate_id": int(row.get("candidate_id", len(candidates))),
                "candidate_text": text,
                "candidate_text_raw": raw,
                "generation_score": row.get("generation_score"),
            }
        )

    return {
        "question": question,
        "original_prompt": original_prompt,
        "current_step_index": current_step_index,
        "assistant_prefix": prefix,
        "original_step": original_step_copy,
        "top_k": top_k,
        "max_step_tokens": max_step_tokens,
        "stop_on_newline": stop_on_newline,
        "strip_thinking": strip_thinking,
        "first_line_only": first_line_only,
        "candidates": candidates,
    }
