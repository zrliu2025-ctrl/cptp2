"""E3 collaboration execution with explicit, testable termination semantics."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

from e1.generation.main_trajectory import build_main_trajectory_prompt
from shared.data.schema import GSM8KSample
from shared.model.model_service import ModelService
from shared.segmentation.step_segmenter import ReasoningStep, segment_raw_response, steps_to_prefix

from e3.metrics import LatencyTimer, rough_token_estimate, usage_to_int_pair
from e3.prompts import collaborator_user_prompt, conservative_verifier_prompt, main_continue_user_prompt
from e3.strategies import TriggerSelection

SegmentMode = Literal["newline", "newline_plus_sentence_split"]


@dataclass
class DecodeConfig:
    temperature: float = 0.0
    top_p: float | None = None
    max_tokens_main: int = 2048
    max_tokens_collab: int = 512
    max_tokens_continue: int = 1536
    greedy_main: bool = True
    max_full_steps: int = 32
    max_full_total_tokens: int = 4096
    max_empty_generations: int = 1


@dataclass
class CollabCallRecord:
    collab_prompt_tokens: int
    collab_output_tokens: int
    feedback_text: str
    collab_user_prompt: str = ""


@dataclass
class RunTrace:
    solo_raw_response: str
    final_raw_response: str
    parsed_steps: list[ReasoningStep]
    trigger: TriggerSelection | None
    collab_records: list[CollabCallRecord]
    main_extra_prompt_tokens: int
    main_extra_completion_tokens: int
    latency_ms: float
    exit_reason: str = "completed"
    parseable_final_answer: bool = False
    api_error: str | None = None


def _has_final_answer(text: str) -> bool:
    if "####" not in (text or ""):
        return False
    tail = text.rsplit("####", 1)[1].strip()
    return bool(tail and tail.splitlines()[0].strip())


def _greedy_flag(cfg: DecodeConfig) -> bool:
    return bool(cfg.greedy_main) and cfg.temperature == 0.0


def _main_generate(svc: ModelService, prompt: str, cfg: DecodeConfig) -> tuple[str, int, int]:
    text, meta = svc.complete_chat(
        [{"role": "user", "content": prompt}], temperature=0.0 if _greedy_flag(cfg) else float(cfg.temperature),
        max_tokens=int(cfg.max_tokens_main), top_p=cfg.top_p,
    )
    pt, ct = usage_to_int_pair(meta.get("usage"))
    return text, pt or rough_token_estimate(prompt), ct or rough_token_estimate(text)


def _collab_generate(svc: ModelService, prompt: str, cfg: DecodeConfig) -> tuple[str, int, int]:
    text, meta = svc.complete_chat(
        [{"role": "user", "content": prompt}], temperature=float(cfg.temperature) if cfg.temperature > 0 else 0.3,
        max_tokens=int(cfg.max_tokens_collab), top_p=cfg.top_p,
    )
    pt, ct = usage_to_int_pair(meta.get("usage"))
    return text, pt or rough_token_estimate(prompt), ct or rough_token_estimate(text)


def run_solo(sample: GSM8KSample, main: ModelService, cfg: DecodeConfig, *, segment_mode: SegmentMode, max_tokens_per_step: int) -> RunTrace:
    timer = LatencyTimer()
    prompt = build_main_trajectory_prompt(sample["question"])
    try:
        raw, _, _ = _main_generate(main, prompt, cfg)
        reason = "answer_detected" if _has_final_answer(raw) else ("empty_generation" if not raw.strip() else "completed_without_marker")
        error = None
    except Exception as exc:  # API failures are experiment records, not corrupt partial runs.
        raw, reason, error = "", "api_error", f"{type(exc).__name__}: {exc}"
    steps = segment_raw_response(raw, max_tokens_per_step=max_tokens_per_step, mode=segment_mode)
    return RunTrace(raw, raw, steps, None, [], 0, 0, timer.ms(), reason, _has_final_answer(raw), error)


def run_trigger_once_then_continue(
    sample: GSM8KSample, main: ModelService, collab: ModelService, cfg: DecodeConfig, *,
    segment_mode: SegmentMode, max_tokens_per_step: int, trigger: TriggerSelection,
    solo_raw_precomputed: str, parsed_steps_precomputed: list[ReasoningStep],
) -> RunTrace:
    """Apply one collaboration to the frozen Solo path; never regenerate the Solo baseline."""
    timer = LatencyTimer()
    solo_raw, steps = solo_raw_precomputed, parsed_steps_precomputed
    if trigger.selected_step is None or not steps:
        return RunTrace(solo_raw, solo_raw, steps, trigger, [], 0, 0, timer.ms(), "no_trigger", _has_final_answer(solo_raw))
    t = int(trigger.selected_step)
    if t < 0 or t >= len(steps):
        return RunTrace(solo_raw, solo_raw, steps, trigger, [], 0, 0, timer.ms(), "invalid_trigger", _has_final_answer(solo_raw))
    q = sample["question"]
    prefix_before = steps_to_prefix(steps, t)
    current = str(steps[t]["step_text"])
    records: list[CollabCallRecord] = []
    try:
        cp = collaborator_user_prompt(question=q, reasoning_prefix=prefix_before, current_step=current)
        feedback, cpt, cct = _collab_generate(collab, cp, cfg)
        records.append(CollabCallRecord(cpt, cct, feedback, cp))
        reasoning = steps_to_prefix(steps, t + 1)
        mp = main_continue_user_prompt(question=q, reasoning_prefix=reasoning, assistant_feedback=feedback)
        cont, mpt, mct = _main_generate(main, mp, replace(cfg, max_tokens_main=cfg.max_tokens_continue))
        final = f"{reasoning}\n{cont}".strip() + "\n"
        reason = "answer_detected" if _has_final_answer(final) else ("empty_generation" if not cont.strip() else "completed_without_marker")
        return RunTrace(solo_raw, final, steps, trigger, records, mpt, mct, timer.ms(), reason, _has_final_answer(final))
    except Exception as exc:
        return RunTrace(solo_raw, solo_raw, steps, trigger, records, 0, 0, timer.ms(), "api_error", _has_final_answer(solo_raw), f"{type(exc).__name__}: {exc}")


def run_guarded_trigger_once_then_continue(
    sample: GSM8KSample, main: ModelService, collab: ModelService, cfg: DecodeConfig, *,
    segment_mode: SegmentMode, max_tokens_per_step: int, trigger: TriggerSelection,
    solo_raw_precomputed: str, parsed_steps_precomputed: list[ReasoningStep],
) -> RunTrace:
    """Propose a correction, then accept it only after a conservative second review.

    The frozen Solo response is the fail-closed result for malformed verifier output,
    uncertainty, or any API failure.  This is intentionally more conservative than
    one-shot continuation for strong Solo baselines.
    """
    proposed = run_trigger_once_then_continue(
        sample, main, collab, cfg,
        segment_mode=segment_mode,
        max_tokens_per_step=max_tokens_per_step,
        trigger=trigger,
        solo_raw_precomputed=solo_raw_precomputed,
        parsed_steps_precomputed=parsed_steps_precomputed,
    )
    if proposed.api_error or not proposed.collab_records or not proposed.parseable_final_answer:
        return RunTrace(
            solo_raw_precomputed, solo_raw_precomputed, parsed_steps_precomputed, trigger,
            proposed.collab_records, proposed.main_extra_prompt_tokens,
            proposed.main_extra_completion_tokens, proposed.latency_ms,
            "guarded_keep_solo_proposal_invalid", _has_final_answer(solo_raw_precomputed),
            proposed.api_error,
        )
    prompt = conservative_verifier_prompt(
        question=sample["question"], solo_response=solo_raw_precomputed,
        revised_response=proposed.final_raw_response,
    )
    try:
        verdict, vpt, vct = _collab_generate(collab, prompt, replace(cfg, max_tokens_collab=256))
        proposed.collab_records.append(CollabCallRecord(vpt, vct, verdict, prompt))
    except Exception as exc:
        return RunTrace(
            solo_raw_precomputed, solo_raw_precomputed, parsed_steps_precomputed, trigger,
            proposed.collab_records, proposed.main_extra_prompt_tokens,
            proposed.main_extra_completion_tokens, proposed.latency_ms,
            "guarded_keep_solo_verifier_error", _has_final_answer(solo_raw_precomputed),
            f"{type(exc).__name__}: {exc}",
        )
    normalized = (verdict or "").strip().upper()
    accept = normalized == "ACCEPT_REVISED"
    final = proposed.final_raw_response if accept else solo_raw_precomputed
    reason = "guarded_accept_revised" if accept else "guarded_keep_solo"
    return RunTrace(
        solo_raw_precomputed, final,
        segment_raw_response(final, max_tokens_per_step=max_tokens_per_step, mode=segment_mode),
        trigger, proposed.collab_records, proposed.main_extra_prompt_tokens,
        proposed.main_extra_completion_tokens, proposed.latency_ms, reason,
        _has_final_answer(final), None,
    )


def _continue_full_step(main: ModelService, *, question: str, main_prefix: str, feedback: str | None, cfg: DecodeConfig) -> tuple[str, int, int]:
    # Feedback is user-side context. It is never appended to the assistant prefix.
    prompt = (
        f"Problem:\n{question}\n\nReasoning produced by you so far:\n{main_prefix or '(none)'}\n\n"
        + (f"External advice for the next step:\n{feedback}\n\n" if feedback else "")
        + "Produce exactly one concise next reasoning step. Do not repeat any earlier step. "
        "If the solution is complete, the same line MUST end with `#### <answer>`."
    )
    text, meta = main.complete_chat(
        [{"role": "user", "content": prompt}], temperature=0.0 if _greedy_flag(cfg) else float(cfg.temperature),
        max_tokens=min(128, int(cfg.max_tokens_continue)), top_p=cfg.top_p, stop=["\n\n"],
    )
    pt, ct = usage_to_int_pair(meta.get("usage"))
    return text, pt or rough_token_estimate(prompt), ct or rough_token_estimate(text)


def run_full_collaborative(
    sample: GSM8KSample, main: ModelService, collab: ModelService, cfg: DecodeConfig, *,
    segment_mode: SegmentMode, max_tokens_per_step: int,
    solo_raw_precomputed: str, parsed_steps_precomputed: list[ReasoningStep],
) -> RunTrace:
    """Interleave main/collaborator calls with bounded steps and tokens, using frozen Solo only for comparison."""
    timer = LatencyTimer()
    q = sample["question"]
    # Start from one frozen Solo step so the comparison and the intervention share
    # the same initial trajectory.  Collaboration happens *before* every fresh
    # main-model continuation, preventing a one-shot main answer from bypassing
    # the collaborator on nearly every sample.
    seed_step = str(parsed_steps_precomputed[0]["step_text"]).strip() if parsed_steps_precomputed else ""
    prefix = seed_step
    records: list[CollabCallRecord] = []
    main_pt = main_ct = total_tokens = 0
    empty_count = 0
    exit_reason, api_error = "max_steps", None
    if _has_final_answer(prefix):
        final = prefix + "\n"
        return RunTrace(
            solo_raw_precomputed, final,
            segment_raw_response(final, max_tokens_per_step=max_tokens_per_step, mode=segment_mode),
            TriggerSelection(None, [], "full_collaboration_seed_already_complete"), [], 0, 0,
            timer.ms(), "answer_detected", True, None,
        )
    for _ in range(max(1, cfg.max_full_steps)):
        try:
            current = prefix.splitlines()[-1] if prefix else "(start of reasoning)"
            cp = collaborator_user_prompt(question=q, reasoning_prefix=prefix, current_step=current)
            feedback, cpt, cct = _collab_generate(collab, cp, cfg)
            records.append(CollabCallRecord(cpt, cct, feedback, cp))
            total_tokens += cpt + cct
            if total_tokens >= cfg.max_full_total_tokens:
                exit_reason = "max_tokens"
                break
            chunk, pt, ct = _continue_full_step(main, question=q, main_prefix=prefix, feedback=feedback, cfg=cfg)
        except Exception as exc:
            exit_reason, api_error = "api_error", f"{type(exc).__name__}: {exc}"
            break
        main_pt += pt
        main_ct += ct
        total_tokens += pt + ct
        cleaned = (chunk or "").strip()
        if not cleaned:
            empty_count += 1
            if empty_count >= max(1, cfg.max_empty_generations):
                exit_reason = "empty_generation"
                break
            continue
        empty_count = 0
        # Keep only model-authored content in its prefix. Repeated chunks terminate safely.
        if cleaned in {x.strip() for x in prefix.splitlines() if x.strip()}:
            exit_reason = "repeated_generation"
            break
        prefix = f"{prefix.rstrip()}\n{cleaned}".strip()
        if _has_final_answer(prefix):
            exit_reason = "answer_detected"
            break
        if total_tokens >= cfg.max_full_total_tokens:
            exit_reason = "max_tokens"
            break
    final = prefix + ("\n" if prefix else "")
    steps = segment_raw_response(final, max_tokens_per_step=max_tokens_per_step, mode=segment_mode)
    trigger = TriggerSelection(None, list(range(len(records))), "full_collaboration_state_machine", float(len(records)))
    return RunTrace(
        solo_raw_precomputed, final, steps, trigger, records, main_pt, main_ct, timer.ms(),
        exit_reason, _has_final_answer(final), api_error,
    )
