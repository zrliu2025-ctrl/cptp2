"""
E2 lookahead 采样：在切分轨迹的指定步上生成候选步并（可选）greedy 续写到最终答案。

复用 E1：``candidate_step_generator``、``rollout_generator``、答案抽取与规范化。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Sequence

from shared.answer_normalizer import normalize_answer_for_dataset
from shared.perturbation.candidate_step_generator import (
    build_assistant_prefix_before_step,
    generate_candidate_steps_at_index,
)
from shared.perturbation.rollout_generator import (
    build_assistant_prefix_through_candidate,
    rollout_one_candidate,
)

from e2.schema import CandidateRollout, E2StepFrame

if TYPE_CHECKING:
    from shared.model.model_service import ModelService


@dataclass
class E2LookaheadSamplerConfig:
    """单步 lookahead / rollout 行为配置（轻量，不绑 YAML）。"""

    top_k: int = 3
    """传给 ``generate_candidate_steps_at_index`` 的 beam/采样宽度。"""
    max_candidates_per_step: int | None = None
    """截断候选条数；``None`` 表示不额外截断（实际条数 ≤ ``top_k``）。"""
    rollout_to_final: bool = True
    """为 ``True`` 时对每个候选做 greedy 续写直至抽取最终答案（第一版主路径）。"""
    rollout_max_tokens: int = 2048
    """单次 ``continue_from_prefix`` 的最大 token。"""
    max_step_tokens: int | None = None
    """单步候选生成的 ``max_step_tokens``；``None`` 表示沿用 E1 默认推断。"""
    stop_on_newline: bool = False
    strip_thinking: bool = True
    first_line_only: bool = True
    candidate_max_chars: int = 512
    """单条候选 ``candidate_text`` 超过该长度则丢弃（防整段说明泄漏）。"""
    filter_fallback_when_empty: bool = True
    """过滤后若 0 条候选，是否回退为去重后的原始列表前若干条（保证能 rollout）。"""
    filter_fallback_cap: int | None = None
    """回退时最多保留条数；``None`` 表示取 ``top_k``。"""
    rollout_greedy: bool = True
    """续写到最终答案时是否贪心；``False`` 时用较高温度，利于产生不同 ``final_answer`` 以形成 boundary。"""
    rollout_temperature: float | None = None
    """``rollout_greedy=False`` 时传给 ``continue_from_prefix`` 的温度；``None`` 表示用模型默认（0.7）。"""

    # TODO: lookahead_horizon — 限制续写深度而非一定要到最终答案
    # TODO: multi_sample_rollout — 每候选多次采样以估计方差
    # TODO: entropy / logprob 特征 — 从 ``generation_score`` 等写入 CandidateRollout 扩展字段


def _original_prompt_from_sample(record: dict[str, Any]) -> str:
    """与 E1 主轨迹 / 切分行对齐：优先 ``prompt``，其次 ``original_prompt``。"""
    p = record.get("prompt")
    if isinstance(p, str) and p.strip():
        return p
    o = record.get("original_prompt")
    if isinstance(o, str) and o.strip():
        return o
    return ""


def _gold_answer_normalized_from_sample(record: dict[str, Any]) -> str:
    """优先使用已规范化 gold，否则从 ``gold_answer`` 等字段规范化。"""
    dn = record.get("dataset_name") if isinstance(record.get("dataset_name"), str) else None
    gn = record.get("gold_answer_normalized")
    if isinstance(gn, str) and gn.strip():
        return normalize_answer_for_dataset(gn, dn)
    for key in ("gold_answer", "gold_answer_raw"):
        g = record.get(key)
        if isinstance(g, str) and g.strip():
            return normalize_answer_for_dataset(g, dn)
    return ""


def _position_ratio(step_index: int, num_steps: int) -> float:
    if num_steps <= 1:
        return 0.0 if step_index == 0 else -1.0
    if step_index < 0 or step_index >= num_steps:
        return -1.0
    return float(step_index) / float(max(num_steps - 1, 1))


def _truncate_candidates(
    candidates: list[dict[str, Any]],
    max_candidates_per_step: int | None,
) -> list[dict[str, Any]]:
    if max_candidates_per_step is None or max_candidates_per_step < 0:
        return candidates
    return candidates[: max_candidates_per_step]


def _dedupe_candidates_by_text_preserve_order(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """完全相同的 ``candidate_text``（strip 后）只保留首次出现。"""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for c in candidates:
        key = str(c.get("candidate_text", "")).strip()
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


# 英文元话语：优先看开头，避免误伤正文中的偶然子串
_EN_LEAD_STARTSWITH: tuple[str, ...] = (
    "we need",
    "we have",
    "let's solve",
    "let's ",
    "we should",
    "i need",
    "i'll ",
    "please provide",
    "you must",
)
_EN_LEAD_SUBSTRINGS: tuple[str, ...] = (
    "the user wants",
    "the problem:",
    "the question:",
    "step-by-step reasoning",
    "final answer line",
    "each step on",
    "output format",
)

# 中文系统/任务说明片段
_ZH_META_FRAGMENTS: tuple[str, ...] = (
    "请用逐步",
    "必须遵守",
    "分步推理",
    "输出必须",
    "用户希望",
    "按要求",
    "步骤有：",
)


def _looks_like_step_candidate(text: str) -> bool:
    """是否像「一步」正文（含中文步骤头或 Step N）。"""
    head = text[:100].strip()
    if "步骤" in head[:60]:
        return True
    if re.match(r"^Step\s*\d", head, re.I):
        return True
    if re.match(r"^步骤\s*\d", head):
        return True
    return False


def filter_candidates_before_rollout(
    candidates: list[dict[str, Any]],
    *,
    original_step_text: str,
    original_prompt: str,
    max_candidate_chars: int = 512,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    生成后、rollout 前的轻量过滤：去掉明显为说明/prompt 泄漏、非一步正文的候选。

    返回 ``(保留列表, {原因: 计数})``；原因键如 ``empty``、``too_long``、``prompt_leak_en`` 等。
    """
    reasons: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    prompt_head = (original_prompt or "").strip()[:280]

    for c in candidates:
        text = str(c.get("candidate_text", "")).strip()
        if not text:
            reasons["empty"] += 1
            continue
        if len(text) > max_candidate_chars:
            reasons["too_long"] += 1
            continue

        lead = text.lstrip()[:160].lower()
        has_step_marker_early = bool(
            re.search(r"(步骤\s*\d|Step\s*\d)", text[:100], re.I)
        )
        if not has_step_marker_early:
            if lead.startswith(_EN_LEAD_STARTSWITH) or any(s in lead for s in _EN_LEAD_SUBSTRINGS):
                reasons["prompt_leak_en"] += 1
                continue

        win_zh = text[: min(400, len(text))]
        if any(z in win_zh for z in _ZH_META_FRAGMENTS):
            reasons["prompt_leak_zh"] += 1
            continue

        if len(prompt_head) >= 80 and prompt_head in text[: min(320, len(text))]:
            reasons["prompt_echo"] += 1
            continue

        orig_head = (original_step_text or "").strip()[:36]
        if not _looks_like_step_candidate(text):
            if len(orig_head) >= 6 and orig_head in text[:120]:
                kept.append(c)
                continue
            n_lat = sum(1 for ch in text if ch.isascii() and ch.isalpha())
            if len(text) > 180 and n_lat > 110 and text.count(" ") > 15:
                reasons["meta_prose"] += 1
                continue

        kept.append(c)

    return kept, dict(reasons)


class E2LookaheadSampler:
    """
    在给定 **segmented trajectory** 行（dict）与 ``step_index`` 上，
    生成候选步并对每个候选做 greedy rollout，组装 ``CandidateRollout`` 列表。

    依赖已注入的 ``ModelService``（与 E1 脚本相同用法）。

    每次 ``sample_step_candidates_and_rollouts`` 返回后，可读取
    ``last_raw_candidate_count`` / ``last_dedup_candidate_count`` / ``last_filtered_candidate_count``
    及 ``last_filtered_out_reasons``。
    """

    def __init__(self, model: ModelService) -> None:
        self._model = model
        self.last_raw_candidate_count: int = 0
        self.last_dedup_candidate_count: int = 0
        self.last_filtered_candidate_count: int = 0
        self.last_filtered_out_reasons: dict[str, int] = {}
        self.last_step_frame: E2StepFrame | None = None

    def sample_step_candidates_and_rollouts(
        self,
        sample_record: dict[str, Any],
        step_index: int,
        config: E2LookaheadSamplerConfig,
    ) -> list[CandidateRollout]:
        """
        从 ``sample_record`` 读取 ``parsed_steps``，在 ``step_index`` 处生成 top-k 候选，
        再对每个候选 rollout 到最终答案并抽取/规范化答案，返回 ``CandidateRollout`` 列表。

        ``sample_record`` 须与 E1 ``segmented_trajectory`` JSONL 一行兼容：
        ``parsed_steps``、``prompt``（或 ``original_prompt``）、``question``、``sample_id``、
        ``gold_answer`` / ``gold_answer_normalized`` 等。
        """
        parsed_steps = sample_record.get("parsed_steps")
        if not isinstance(parsed_steps, list) or not parsed_steps:
            raise ValueError("sample_record 缺少非空 parsed_steps（list）")
        if step_index < 0 or step_index >= len(parsed_steps):
            raise ValueError(
                f"step_index={step_index} 与 parsed_steps 长度 {len(parsed_steps)} 不匹配"
            )

        sample_id = str(sample_record.get("sample_id", ""))
        question = str(sample_record.get("question", ""))
        original_prompt = _original_prompt_from_sample(sample_record)
        if not original_prompt:
            raise ValueError("sample_record 缺少 prompt / original_prompt，无法与 E1 生成上下文对齐")

        gold_norm = _gold_answer_normalized_from_sample(sample_record)
        ds_name = sample_record.get("dataset_name") if isinstance(sample_record.get("dataset_name"), str) else None
        num_steps = len(parsed_steps)
        prefix_text = build_assistant_prefix_before_step(parsed_steps, step_index)
        orig_step = parsed_steps[step_index]
        original_step_text = str(orig_step.get("step_text", "") if isinstance(orig_step, dict) else "")

        self.last_step_frame = E2StepFrame(
            sample_id=sample_id,
            question=question,
            step_index=step_index,
            num_steps=num_steps,
            position_ratio=_position_ratio(step_index, num_steps),
            prefix_text=prefix_text,
            original_step_text=original_step_text,
        )

        gen = generate_candidate_steps_at_index(
            question=question,
            original_prompt=original_prompt,
            parsed_steps=parsed_steps,
            current_step_index=step_index,
            model=self._model,
            top_k=config.top_k,
            max_step_tokens=config.max_step_tokens,
            stop_on_newline=config.stop_on_newline,
            strip_thinking=config.strip_thinking,
            first_line_only=config.first_line_only,
        )
        candidates = gen.get("candidates") or []
        if not isinstance(candidates, list):
            candidates = []
        candidates = _truncate_candidates(candidates, config.max_candidates_per_step)
        raw_n = len(candidates)
        candidates = _dedupe_candidates_by_text_preserve_order(candidates)
        dedup_n = len(candidates)
        candidates_dedup = list(candidates)
        filtered, filt_reasons = filter_candidates_before_rollout(
            candidates_dedup,
            original_step_text=original_step_text,
            original_prompt=original_prompt,
            max_candidate_chars=config.candidate_max_chars,
        )
        filt_reasons = dict(filt_reasons)
        candidates = filtered
        if not candidates and dedup_n > 0 and config.filter_fallback_when_empty:
            cap = config.filter_fallback_cap
            if cap is None or cap < 1:
                cap = max(1, int(config.top_k))
            else:
                cap = int(cap)
            candidates = candidates_dedup[: min(dedup_n, cap)]
            filt_reasons["fallback_kept_after_filter_empty"] = len(candidates)
        filt_n = len(candidates)
        self.last_raw_candidate_count = raw_n
        self.last_dedup_candidate_count = dedup_n
        self.last_filtered_candidate_count = filt_n
        self.last_filtered_out_reasons = filt_reasons

        if not config.rollout_to_final:
            # TODO: 仅候选、不续写时的特征与缓存格式
            return self._candidates_only_rollouts(
                sample_id=sample_id,
                question=question,
                step_index=step_index,
                num_steps=num_steps,
                prefix_text=prefix_text,
                original_step_text=original_step_text,
                candidates=candidates,
            )

        outs: list[CandidateRollout] = []
        norm_answers: list[str] = []
        pr = _position_ratio(step_index, num_steps)
        for c in candidates:
            ctext = str(c.get("candidate_text", ""))
            cid = int(c.get("candidate_id", len(outs)))
            one = rollout_one_candidate(
                original_prompt=original_prompt,
                parsed_steps=parsed_steps,
                step_index=step_index,
                candidate_id=cid,
                candidate_text=ctext,
                gold_answer_normalized=gold_norm,
                model=self._model,
                max_tokens=config.rollout_max_tokens,
                greedy=config.rollout_greedy,
                rollout_temperature=config.rollout_temperature,
                dataset_name=ds_name,
            )
            full_text = str(one.get("full_rollout_text", ""))
            prefix_through = build_assistant_prefix_through_candidate(parsed_steps, step_index, ctext)
            continuation = full_text[len(prefix_through) :] if full_text.startswith(prefix_through) else full_text

            final_raw = str(one.get("final_answer_raw", ""))
            final_norm = str(one.get("final_answer_normalized", ""))
            is_correct = bool(one.get("is_correct_against_gold", False))
            norm_answers.append(final_norm)

            outs.append(
                CandidateRollout(
                    sample_id=sample_id,
                    question=question,
                    step_index=step_index,
                    num_steps=num_steps,
                    position_ratio=pr,
                    prefix_text=prefix_text,
                    original_step_text=original_step_text,
                    candidate_text=ctext,
                    rollout_text=continuation,
                    final_answer_raw=final_raw,
                    final_answer_normalized=final_norm,
                    is_correct=is_correct,
                    distinct_answer_count=-1,
                )
            )

        non_empty_norms = [a for a in norm_answers if a]
        if not non_empty_norms:
            distinct_count = -1
        else:
            distinct_count = len(set(non_empty_norms))

        for row in outs:
            row.distinct_answer_count = distinct_count

        return outs

    def _candidates_only_rollouts(
        self,
        *,
        sample_id: str,
        question: str,
        step_index: int,
        num_steps: int,
        prefix_text: str,
        original_step_text: str,
        candidates: list[dict[str, Any]],
    ) -> list[CandidateRollout]:
        pr = _position_ratio(step_index, num_steps)
        out: list[CandidateRollout] = []
        for c in candidates:
            ctext = str(c.get("candidate_text", ""))
            out.append(
                CandidateRollout(
                    sample_id=sample_id,
                    question=question,
                    step_index=step_index,
                    num_steps=num_steps,
                    position_ratio=pr,
                    prefix_text=prefix_text,
                    original_step_text=original_step_text,
                    candidate_text=ctext,
                    rollout_text="",
                    final_answer_raw="",
                    final_answer_normalized="",
                    is_correct=False,
                    distinct_answer_count=-1,
                )
            )
        return out


# ---------------------------------------------------------------------------
# 旧骨架入口（保留占位，避免未改动的 import 断裂）
# ---------------------------------------------------------------------------

@dataclass
class LookaheadSamplerConfig:
    """兼容旧名；新代码请用 ``E2LookaheadSamplerConfig``。"""

    max_lookahead_tokens: int = 128
    n_branches: int = 1


def iter_lookahead_jobs(
    manifest_rows: Sequence[dict[str, Any]],
    *,
    cfg: LookaheadSamplerConfig | None = None,
) -> Iterator[dict[str, Any]]:
    """将 manifest 行展开为待执行的 lookahead 任务（占位）。"""
    _ = cfg
    for row in manifest_rows:
        yield dict(row)


def run_lookahead_sampling(
    cfg: dict[str, Any],
    project_root: Path,
) -> list[Path]:
    """从 YAML 配置驱动整段 lookahead 写出（占位）。"""
    _ = (cfg, project_root)
    return []
