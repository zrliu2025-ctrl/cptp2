"""
触发步选择策略（纯函数 + 数据结构），供 runner 调用。
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from e2.probe_dataset import estimate_step_token_len, step_char_len_of
from e2.probe_model import row_feature_vector
from e2.schema import ProbeDatasetRow

StrategyName = Literal[
    "solo",
    "full_collab",
    "random_once",
    "fixed_middle_once",
    "heuristic_entropy_once",
    "probe_top1_once",
    "oracle_boundary_once",
]


@dataclass
class TriggerSelection:
    """单样本触发决策。"""

    selected_step: int | None
    candidate_steps: list[int]
    selection_reason: str
    trigger_score: float | None = None
    boundary_label_at_trigger: int | None = None
    fate_critical_label_at_trigger: int | None = None


def _char_unigram_entropy(text: str) -> float:
    """无 rollout 时的步级不确定度代理：字元一元 Shannon 熵。"""
    t = (text or "").strip()
    if not t:
        return 0.0
    c = Counter(t)
    n = float(len(t))
    h = 0.0
    for cnt in c.values():
        p = cnt / n
        h -= p * math.log(p + 1e-12)
    return float(max(0.0, h))


def build_probe_row_for_step(
    *,
    sample_id: str,
    step_index: int,
    num_steps: int,
    step_text: str,
) -> ProbeDatasetRow:
    """由当前轨迹步构造与 E2 对齐的最小 ``ProbeDatasetRow``（无 rollout 时熵相关量为 0）。"""
    denom = max(num_steps - 1, 1)
    pr = float(step_index) / float(denom)
    ost = step_text or ""
    return ProbeDatasetRow(
        sample_id=sample_id,
        step_index=step_index,
        position_ratio=pr,
        step_char_len=step_char_len_of(ost),
        step_token_len_est=estimate_step_token_len(ost),
        step_entropy=0.0,
        top1_prob=0.0,
        top2_prob=0.0,
        top1_top2_gap=0.0,
        boundary_label=None,
        fate_critical_label=None,
        num_steps=num_steps,
        split="test",
    )


def _valid_trigger_indices(n_steps: int) -> list[int]:
    """可触发步：至少 1 步时全体；若最后一步仅为 ``####`` 答案行则排除之。"""
    if n_steps <= 0:
        return []
    idxs = list(range(n_steps))
    return idxs


def _middle_index(idxs: list[int]) -> int | None:
    if not idxs:
        return None
    return idxs[len(idxs) // 2]


def select_random_once(
    n_steps: int,
    rng: random.Random,
) -> TriggerSelection:
    idxs = _valid_trigger_indices(n_steps)
    if len(idxs) <= 1:
        # 过短：退化为唯一一步或不振
        if len(idxs) == 1:
            return TriggerSelection(
                selected_step=0,
                candidate_steps=idxs,
                selection_reason="fallback_single_step",
            )
        return TriggerSelection(selected_step=None, candidate_steps=[], selection_reason="no_steps")
    # 排除最后一步，避免常在答案行触发
    mid_candidates = idxs[:-1] if n_steps > 1 else idxs
    if not mid_candidates:
        mid_candidates = idxs
    j = rng.choice(mid_candidates)
    return TriggerSelection(
        selected_step=j,
        candidate_steps=mid_candidates,
        selection_reason="random_among_nonfinal_steps",
    )


def select_fixed_middle_once(n_steps: int) -> TriggerSelection:
    idxs = _valid_trigger_indices(n_steps)
    if not idxs:
        return TriggerSelection(selected_step=None, candidate_steps=[], selection_reason="no_steps")
    if len(idxs) == 1:
        return TriggerSelection(
            selected_step=0,
            candidate_steps=idxs,
            selection_reason="fallback_single_step",
        )
    nonfinal = idxs[:-1] if len(idxs) > 1 else idxs
    m = _middle_index(nonfinal)
    if m is None:
        return TriggerSelection(selected_step=None, candidate_steps=nonfinal, selection_reason="empty")
    return TriggerSelection(
        selected_step=m,
        candidate_steps=nonfinal,
        selection_reason="fixed_middle_nonfinal",
    )


def select_heuristic_entropy_once(step_texts: Sequence[str]) -> TriggerSelection:
    idxs = list(range(len(step_texts)))
    if not idxs:
        return TriggerSelection(selected_step=None, candidate_steps=[], selection_reason="no_steps")
    ents = [_char_unigram_entropy(step_texts[i]) for i in idxs]
    mx = max(ents) if ents else -1.0
    tied = [i for i in idxs if abs(ents[i] - mx) < 1e-12] if mx >= 0 else idxs
    if len(tied) == len(idxs) and mx == 0.0 and len(idxs) > 1:
        # 全零熵：退化为中间步
        fb = select_fixed_middle_once(len(step_texts))
        return TriggerSelection(
            selected_step=fb.selected_step,
            candidate_steps=idxs,
            selection_reason="fallback_all_zero_entropy_to_middle",
            trigger_score=0.0,
        )
    best = tied[0]
    return TriggerSelection(
        selected_step=best,
        candidate_steps=idxs,
        selection_reason="max_char_unigram_entropy_proxy",
        trigger_score=float(ents[best]),
    )


def select_probe_top1_once(
    step_texts: Sequence[str],
    sample_id: str,
    *,
    pipeline: Any,
    feature_names: tuple[str, ...],
) -> TriggerSelection:
    n = len(step_texts)
    idxs = _valid_trigger_indices(n)
    if not idxs:
        return TriggerSelection(selected_step=None, candidate_steps=[], selection_reason="no_steps")
    scores: list[float] = []
    for i in idxs:
        row = build_probe_row_for_step(
            sample_id=sample_id,
            step_index=i,
            num_steps=n,
            step_text=str(step_texts[i]),
        )
        x = row_feature_vector(row, feature_names).reshape(1, -1)
        proba = pipeline.predict_proba(x)
        classes = list(pipeline.named_steps["clf"].classes_)
        if 1 in classes:
            pos_col = classes.index(1)
        else:
            pos_col = 1 if proba.shape[1] > 1 else 0
        scores.append(float(proba[0, pos_col]))
    best_i = int(np.argmax(scores))
    sel = idxs[best_i]
    return TriggerSelection(
        selected_step=sel,
        candidate_steps=idxs,
        selection_reason="max_probe_positive_proba",
        trigger_score=float(scores[best_i]),
    )


def load_fate_critical_first_hit(
    boundary_rows: Sequence[dict[str, Any]],
    sample_id: str,
) -> int | None:
    """该样本首个 ``fate_critical_label==1`` 的 ``step_index``；若无则 ``None``。"""
    rows = [r for r in boundary_rows if str(r.get("sample_id", "")) == sample_id]
    rows.sort(key=lambda r: int(r.get("step_index", -1)))
    for r in rows:
        f = r.get("fate_critical_label")
        fi = int(f) if isinstance(f, (int, float)) and int(f) == 1 else None
        if fi == 1:
            return int(r.get("step_index", -1))
    return None


def load_boundary_first_hit(
    boundary_rows: Sequence[dict[str, Any]],
    sample_id: str,
) -> tuple[int | None, int | None, int | None]:
    """
    返回 ``(step_index, boundary_label, fate_critical_label)`` 于该样本的首个
    ``boundary==1 或 fate==1``；若无则为 ``(None, None, None)``。
    """
    rows = [r for r in boundary_rows if str(r.get("sample_id", "")) == sample_id]
    rows.sort(key=lambda r: int(r.get("step_index", -1)))
    for r in rows:
        b = r.get("boundary_label")
        f = r.get("fate_critical_label")
        bi = int(b) if isinstance(b, (int, float)) and int(b) in (0, 1) else None
        fi = int(f) if isinstance(f, (int, float)) and int(f) in (0, 1) else None
        if bi == 1 or fi == 1:
            return int(r.get("step_index", -1)), bi, fi
    return None, None, None


def select_oracle_boundary_once(
    n_steps: int,
    sample_id: str,
    boundary_rows: Sequence[dict[str, Any]],
) -> TriggerSelection:
    """将 E2 标注步索引夹到 ``[0, n_steps-1]``；若无标注命中则退化为中间步。"""
    idxs = _valid_trigger_indices(n_steps)
    if not idxs:
        return TriggerSelection(selected_step=None, candidate_steps=[], selection_reason="no_steps")
    raw_i, bl, fl = load_boundary_first_hit(boundary_rows, sample_id)
    if raw_i is None:
        fb = select_fixed_middle_once(n_steps)
        return TriggerSelection(
            selected_step=fb.selected_step,
            candidate_steps=idxs,
            selection_reason="oracle_miss_fallback_middle",
            boundary_label_at_trigger=None,
            fate_critical_label_at_trigger=None,
        )
    clamped = max(0, min(raw_i, n_steps - 1))
    return TriggerSelection(
        selected_step=clamped,
        candidate_steps=idxs,
        selection_reason="oracle_first_boundary_or_fate_critical",
        boundary_label_at_trigger=bl,
        fate_critical_label_at_trigger=fl,
        trigger_score=float(raw_i),
    )


def boundary_hit(
    trigger_step: int | None,
    oracle_step_raw: int | None,
    n_steps: int,
) -> bool:
    if trigger_step is None or oracle_step_raw is None:
        return False
    oc = max(0, min(oracle_step_raw, n_steps - 1))
    return int(trigger_step) == int(oc)
