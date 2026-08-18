"""
从某个 candidate step 起，用同一模型 **greedy** 续写直至输出最终答案。

assistant 状态为：``S_1..S_{i-1}``（主轨迹前缀）+ **candidate** 作为第 ``i`` 步，
再调用 ``continue_from_prefix`` 得到后续续写，拼成 ``full_rollout_text`` 并抽取答案。
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from shared.answer_extractor import extract_predicted_answer_raw
from shared.answer_normalizer import answers_equal, normalize_answer_for_dataset
from shared.perturbation.candidate_step_generator import build_assistant_prefix_before_step

if TYPE_CHECKING:
    from shared.model.model_service import ModelService


def build_assistant_prefix_through_candidate(
    parsed_steps: list[dict[str, Any]],
    step_index: int,
    candidate_text: str,
) -> str:
    """
    将第 ``step_index`` 步替换为 ``candidate_text`` 后的 assistant 前缀：

    ``steps_to_prefix(S_1..S_{i-1}) + \\n + candidate``（首步无前缀时仅 candidate）。
    """
    before = build_assistant_prefix_before_step(parsed_steps, step_index)
    cand = (candidate_text or "").strip()
    if not before:
        return cand
    if not cand:
        return before
    return before + "\n" + cand


def greedy_rollout_from_candidate(
    *,
    original_prompt: str,
    parsed_steps: list[dict[str, Any]],
    step_index: int,
    candidate_text: str,
    model: "ModelService",
    max_tokens: int = 2048,
    greedy: bool = True,
    rollout_temperature: float | None = None,
) -> tuple[str, str]:
    """
    返回 ``(full_rollout_text, continuation_only)``。
    ``full_rollout_text`` = 前缀（含 candidate 步）+ 模型续写。
    ``greedy=False`` 时使用较高温度续写，便于 E2 边界步上产生答案分歧。
    """
    model.user_prompt_for_prefix = original_prompt
    prefix_through = build_assistant_prefix_through_candidate(
        parsed_steps, step_index, candidate_text
    )
    cont = model.continue_from_prefix(
        prefix_through,
        greedy=greedy,
        max_tokens=max_tokens,
        temperature=rollout_temperature,
    )
    full = prefix_through + cont
    return full, cont


def rollout_one_candidate(
    *,
    original_prompt: str,
    parsed_steps: list[dict[str, Any]],
    step_index: int,
    candidate_id: int,
    candidate_text: str,
    gold_answer_normalized: str,
    model: "ModelService",
    max_tokens: int = 2048,
    greedy: bool = True,
    rollout_temperature: float | None = None,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    """单条 candidate 的续写结果（含答案抽取与判分）；默认 greedy，与 E2 配置对齐时可关闭。"""
    full, _ = greedy_rollout_from_candidate(
        original_prompt=original_prompt,
        parsed_steps=parsed_steps,
        step_index=step_index,
        candidate_text=candidate_text,
        model=model,
        max_tokens=max_tokens,
        greedy=greedy,
        rollout_temperature=rollout_temperature,
    )
    final_raw = extract_predicted_answer_raw(full)
    final_norm = normalize_answer_for_dataset(final_raw, dataset_name)
    gold_norm = normalize_answer_for_dataset(gold_answer_normalized, dataset_name)
    return {
        "candidate_id": candidate_id,
        "candidate_text": candidate_text,
        "full_rollout_text": full,
        "final_answer_raw": final_raw,
        "final_answer_normalized": final_norm,
        "is_correct_against_gold": answers_equal(final_norm, gold_norm),
    }


def collect_rollouts_for_step(
    *,
    sample_id: str,
    step_index: int,
    question: str,
    original_prompt: str,
    gold_answer_normalized: str,
    parsed_steps: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    model: "ModelService",
    max_tokens: int = 2048,
    step_selection_strategy: str | None = None,
    step_selection_params: dict[str, Any] | None = None,
    usable_step_indices: list[int] | None = None,
    selected_step_indices: list[int] | None = None,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    """
    对同一 ``step_index`` 下所有 candidate 独立续写，并汇总为一条记录。

    ``candidates`` 每项至少含 ``candidate_text``；``candidate_id`` 可选。
    """
    step_id = int(parsed_steps[step_index].get("step_id", step_index))
    outs: list[dict[str, Any]] = []
    for i, c in enumerate(candidates):
        cid = int(c.get("candidate_id", i))
        ctext = str(c.get("candidate_text", ""))
        outs.append(
            rollout_one_candidate(
                original_prompt=original_prompt,
                parsed_steps=parsed_steps,
                step_index=step_index,
                candidate_id=cid,
                candidate_text=ctext,
                gold_answer_normalized=gold_answer_normalized,
                model=model,
                max_tokens=max_tokens,
                greedy=True,
                dataset_name=dataset_name,
            )
        )

    return {
        "sample_id": sample_id,
        "step_id": step_id,
        "step_index": step_index,
        "question": question,
        "original_prompt": original_prompt,
        "gold_answer_normalized": gold_answer_normalized,
        "parsed_steps": parsed_steps,
        "step_selection_strategy": step_selection_strategy,
        "step_selection_params": step_selection_params,
        "usable_step_indices": usable_step_indices,
        "selected_step_indices": selected_step_indices,
        "candidate_rollouts": outs,
    }
