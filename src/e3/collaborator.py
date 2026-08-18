"""
E3 主模型 / 协作模型调用编排：solo、单次触发续写、full_collab 交错生成。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

from e1.generation.main_trajectory import build_main_trajectory_prompt
from shared.data.schema import GSM8KSample
from shared.model.model_service import ModelService
from shared.segmentation.step_segmenter import ReasoningStep, segment_raw_response, steps_to_prefix

from e3.metrics import LatencyTimer, rough_token_estimate, usage_to_int_pair
from e3.prompts import collaborator_user_prompt, main_continue_user_prompt
from e3.strategies import TriggerSelection

SegmentMode = Literal["newline", "newline_plus_sentence_split"]


@dataclass
class DecodeConfig:
    """解码与长度上限（与 YAML 对齐）。"""

    temperature: float = 0.0
    top_p: float | None = None
    max_tokens_main: int = 2048
    max_tokens_collab: int = 512
    max_tokens_continue: int = 1536
    greedy_main: bool = True


@dataclass
class CollabCallRecord:
    collab_prompt_tokens: int
    collab_output_tokens: int
    feedback_text: str
    collab_user_prompt: str = ""


@dataclass
class RunTrace:
    """单次样本策略运行的可落盘中间结果。"""

    solo_raw_response: str
    final_raw_response: str
    parsed_steps: list[ReasoningStep]
    trigger: TriggerSelection | None
    collab_records: list[CollabCallRecord]
    main_extra_prompt_tokens: int
    main_extra_completion_tokens: int
    latency_ms: float


def _greedy_flag(cfg: DecodeConfig) -> bool:
    return bool(cfg.greedy_main) and cfg.temperature == 0.0


def _main_generate(svc: ModelService, prompt: str, cfg: DecodeConfig) -> tuple[str, int, int]:
    greedy = _greedy_flag(cfg)
    text, meta = svc.complete_chat(
        [{"role": "user", "content": prompt}],
        temperature=0.0 if greedy else float(cfg.temperature),
        max_tokens=int(cfg.max_tokens_main),
        top_p=cfg.top_p,
    )
    pt, ct = usage_to_int_pair(meta.get("usage"))
    if pt + ct == 0:
        ct = rough_token_estimate(text)
        pt = rough_token_estimate(prompt)
    return text, pt, ct


def _collab_generate(svc: ModelService, user_prompt: str, cfg: DecodeConfig) -> tuple[str, int, int]:
    text, meta = svc.complete_chat(
        [{"role": "user", "content": user_prompt}],
        temperature=float(cfg.temperature) if cfg.temperature > 0 else 0.3,
        max_tokens=int(cfg.max_tokens_collab),
        top_p=cfg.top_p,
    )
    pt, ct = usage_to_int_pair(meta.get("usage"))
    if pt + ct == 0:
        ct = rough_token_estimate(text)
        pt = rough_token_estimate(user_prompt)
    return text, pt, ct


def run_solo(
    sample: GSM8KSample,
    main: ModelService,
    cfg: DecodeConfig,
    *,
    segment_mode: SegmentMode,
    max_tokens_per_step: int,
) -> RunTrace:
    """仅主模型完整解题。"""
    timer = LatencyTimer()
    prompt = build_main_trajectory_prompt(sample["question"])
    raw, _, _ = _main_generate(main, prompt, cfg)
    steps = segment_raw_response(raw, max_tokens_per_step=max_tokens_per_step, mode=segment_mode)
    return RunTrace(
        solo_raw_response=raw,
        final_raw_response=raw,
        parsed_steps=steps,
        trigger=None,
        collab_records=[],
        main_extra_prompt_tokens=0,
        main_extra_completion_tokens=0,
        latency_ms=timer.ms(),
    )


def _messages_assistant_prefix(svc: ModelService, assistant_prefix: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": svc.user_prompt_for_prefix or ""},
        {"role": "assistant", "content": assistant_prefix},
    ]


def _continue_one_line(
    main: ModelService,
    assistant_prefix: str,
    cfg: DecodeConfig,
) -> tuple[str, int, int]:
    """与 ``continue_from_prefix(..., stop=['\\\\n'])`` 等价，并返回 usage。"""
    greedy = _greedy_flag(cfg)
    text, meta = main.complete_chat(
        _messages_assistant_prefix(main, assistant_prefix),
        temperature=0.0 if greedy else float(cfg.temperature),
        max_tokens=512,
        top_p=cfg.top_p,
        stop=["\n"],
    )
    pt, ct = usage_to_int_pair(meta.get("usage"))
    if pt + ct == 0:
        ct = rough_token_estimate(text)
        pt = rough_token_estimate(main.user_prompt_for_prefix or "") + rough_token_estimate(assistant_prefix)
    return text, pt, ct


def run_trigger_once_then_continue(
    sample: GSM8KSample,
    main: ModelService,
    collab: ModelService,
    cfg: DecodeConfig,
    *,
    segment_mode: SegmentMode,
    max_tokens_per_step: int,
    trigger: TriggerSelection,
    solo_raw_precomputed: str | None = None,
    parsed_steps_precomputed: list[ReasoningStep] | None = None,
) -> RunTrace:
    """
    主模型先完整生成 → 按触发步调用协作模型 → 主模型续写完成。
    ``trigger.selected_step`` 为 ``None`` 时退化为不再协作（等同 solo 输出）。

    若传入 ``solo_raw_precomputed`` 与 ``parsed_steps_precomputed``，则跳过首次主模型全量生成
    （避免与外层触发选择重复计费）。
    """
    timer = LatencyTimer()
    q = sample["question"]
    base_prompt = build_main_trajectory_prompt(q)
    if solo_raw_precomputed is not None and parsed_steps_precomputed is not None:
        solo_raw = solo_raw_precomputed
        steps = parsed_steps_precomputed
    else:
        solo_raw, _, _ = _main_generate(main, base_prompt, cfg)
        steps = segment_raw_response(solo_raw, max_tokens_per_step=max_tokens_per_step, mode=segment_mode)
    collab_records: list[CollabCallRecord] = []
    main_pt_extra = 0
    main_ct_extra = 0

    if trigger.selected_step is None or not steps:
        return RunTrace(
            solo_raw_response=solo_raw,
            final_raw_response=solo_raw,
            parsed_steps=steps,
            trigger=trigger,
            collab_records=[],
            main_extra_prompt_tokens=0,
            main_extra_completion_tokens=0,
            latency_ms=timer.ms(),
        )

    t = int(trigger.selected_step)
    if t < 0 or t >= len(steps):
        return RunTrace(
            solo_raw_response=solo_raw,
            final_raw_response=solo_raw,
            parsed_steps=steps,
            trigger=trigger,
            collab_records=[],
            main_extra_prompt_tokens=0,
            main_extra_completion_tokens=0,
            latency_ms=timer.ms(),
        )

    reasoning_prefix = steps_to_prefix(steps, t)
    current_step = str(steps[t]["step_text"])
    cu = collaborator_user_prompt(question=q, reasoning_prefix=reasoning_prefix, current_step=current_step)
    fb, cpt, cct = _collab_generate(collab, cu, cfg)
    collab_records.append(
        CollabCallRecord(
            collab_prompt_tokens=cpt,
            collab_output_tokens=cct,
            feedback_text=fb,
            collab_user_prompt=cu,
        )
    )

    reasoning_so_far = steps_to_prefix(steps, t + 1)
    mu = main_continue_user_prompt(question=q, reasoning_prefix=reasoning_so_far, assistant_feedback=fb)
    cont_decode = replace(cfg, max_tokens_main=cfg.max_tokens_continue)
    cont, mpt, mct = _main_generate(main, mu, cont_decode)
    main_pt_extra += mpt
    main_ct_extra += mct
    final_raw = f"{reasoning_so_far}\n{cont}".strip() + "\n"

    return RunTrace(
        solo_raw_response=solo_raw,
        final_raw_response=final_raw,
        parsed_steps=steps,
        trigger=trigger,
        collab_records=collab_records,
        main_extra_prompt_tokens=main_pt_extra,
        main_extra_completion_tokens=main_ct_extra,
        latency_ms=timer.ms(),
    )


def run_full_collaborative(
    sample: GSM8KSample,
    main: ModelService,
    collab: ModelService,
    cfg: DecodeConfig,
    *,
    segment_mode: SegmentMode,
    max_tokens_per_step: int,
    max_line_steps: int = 128,
) -> RunTrace:
    """
    每一步：主模型续写一行 → 协作建议写入 assistant 前缀 → 循环直至出现 ``####`` 或步数上限。

    另：单独跑一次 solo 轨迹用于 ``solo_pred``（与本策略的最终轨迹独立）。
    """
    timer = LatencyTimer()
    q = sample["question"]
    base_prompt = build_main_trajectory_prompt(q)
    main.user_prompt_for_prefix = base_prompt
    solo_raw, _, _ = _main_generate(main, base_prompt, cfg)

    collab_records: list[CollabCallRecord] = []
    main_pt_extra = 0
    main_ct_extra = 0
    prefix = ""

    for _ in range(max_line_steps):
        chunk, lpt, lct = _continue_one_line(main, prefix, cfg)
        main_pt_extra += lpt
        main_ct_extra += lct
        line = (chunk or "").split("\n", 1)[0].rstrip("\r")
        if not line.strip():
            break
        old_prefix = prefix
        prefix = prefix + line + "\n"
        if "####" in line:
            break

        reasoning_prefix = old_prefix.rstrip("\n")
        cu = collaborator_user_prompt(question=q, reasoning_prefix=reasoning_prefix, current_step=line)
        fb, cpt, cct = _collab_generate(collab, cu, cfg)
        collab_records.append(
            CollabCallRecord(
                collab_prompt_tokens=cpt,
                collab_output_tokens=cct,
                feedback_text=fb,
                collab_user_prompt=cu,
            )
        )
        prefix = prefix + "[Collaborator]\n" + fb.strip() + "\n"

    final_raw = prefix
    steps = segment_raw_response(final_raw, max_tokens_per_step=max_tokens_per_step, mode=segment_mode)
    return RunTrace(
        solo_raw_response=solo_raw,
        final_raw_response=final_raw,
        parsed_steps=steps,
        trigger=TriggerSelection(
            selected_step=None,
            candidate_steps=list(range(len(collab_records))),
            selection_reason="full_collab_per_step",
            trigger_score=float(len(collab_records)),
        ),
        collab_records=collab_records,
        main_extra_prompt_tokens=main_pt_extra,
        main_extra_completion_tokens=main_ct_extra,
        latency_ms=timer.ms(),
    )
