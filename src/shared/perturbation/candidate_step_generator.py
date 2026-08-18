"""
在已切分主轨迹的第 ``current_step_index`` 步处，生成多条「当前步」续写候选。

做法：将 ``original_prompt`` 作为 user 侧上下文，将 ``S_1..S_{i-1}`` 拼成 assistant 前缀，
再调用 ``ModelService.generate_step_candidates_with_scores``。

默认 ``stop_on_newline=False``、按当前步 ``token_count`` 设 ``max_step_tokens``，并在输出侧
剥离 ``</think>``、只保留首行，避免「遇换行即停」只得到思维链模板的一小段或单 token。

``question`` 仅用于记录与下游；实际续写上下文以 ``original_prompt`` 为准（应与主轨迹生成时一致）。
"""

from __future__ import annotations

import copy
from typing import Any, TYPE_CHECKING

from shared.segmentation.step_segmenter import steps_to_prefix

if TYPE_CHECKING:
    from shared.model.model_service import ModelService

def strip_thinking_preamble(text: str) -> str:
    """去掉 leading ``...``</think>`` / ``</think>`` 及之前内容，便于得到正文。"""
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
    """剥离思维链后，可选只保留首条非空行作为「一整步」。"""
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
    """
    第 ``current_step_index`` 步之前已生成的 assistant 文本（即 ``S_1`` 到 ``S_{i-1}``）。

    ``current_step_index == 0`` 时前缀为空串。
    """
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
    """
    为 ``parsed_steps[current_step_index]`` 生成 ``top_k`` 条候选续写（单步内容）。

    默认 ``stop_on_newline=False``：不少后端在正文前输出带换行的模板/思维链，
    若 ``stop_on_newline=True`` 会在第一个换行处截断，得到极短片段而非整步。

    ``max_step_tokens`` 为 ``None`` 时，按当前步 ``token_count`` 粗估为
    ``max(64, min(384, token_count * 2))``，避免一次续写跑过多后续步。

    ``first_line_only=True`` 时，在剥离思维链后只保留首条非空行，对应「一行一步」主轨迹形态。

    返回中包含 ``original_step``（该步完整字典副本）及 ``candidates`` 列表。
    ``generation_score`` 在服务端返回 ``logprobs`` 时填充，否则为 ``None``。
    """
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
