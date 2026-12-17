"""E3 trigger-selection policies operating on a frozen Solo trajectory."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from e2.probe_model import row_feature_vector
from e2.schema import ProbeDatasetRow
from e3.alignment import StepAlignment

StrategyName = Literal[
    "solo", "full_collab", "random_once", "fixed_middle_once",
    "fixed_first_once", "heuristic_entropy_once", "offline_e2_risk_once", "probe_top1_once",
    "oracle_once", "oracle_boundary_once", "oracle_middle_fallback_once",
]


@dataclass
class TriggerSelection:
    selected_step: int | None
    candidate_steps: list[int]
    selection_reason: str
    trigger_score: float | None = None
    boundary_label_at_trigger: int | None = None
    fate_critical_label_at_trigger: int | None = None
    aligned: bool = False
    alignment_reason: str = "not_applicable"
    oracle_positive_available: bool | None = None
    strategy_label: str | None = None


def _valid_trigger_indices(n_steps: int) -> list[int]:
    return list(range(max(0, n_steps)))


def select_random_once(n_steps: int, rng: random.Random) -> TriggerSelection:
    idxs = _valid_trigger_indices(n_steps)
    candidates = idxs[:-1] if len(idxs) > 1 else idxs
    if not candidates:
        return TriggerSelection(None, [], "no_steps")
    return TriggerSelection(rng.choice(candidates), candidates, "random_among_nonfinal_steps")


def select_fixed_middle_once(n_steps: int) -> TriggerSelection:
    idxs = _valid_trigger_indices(n_steps)
    candidates = idxs[:-1] if len(idxs) > 1 else idxs
    if not candidates:
        return TriggerSelection(None, [], "no_steps")
    return TriggerSelection(candidates[len(candidates) // 2], candidates, "fixed_middle_nonfinal")


def select_fixed_first_once(n_steps: int) -> TriggerSelection:
    idxs = _valid_trigger_indices(n_steps)
    candidates = idxs[:-1] if len(idxs) > 1 else idxs
    if not candidates:
        return TriggerSelection(None, [], "no_steps")
    return TriggerSelection(candidates[0], candidates, "fixed_first_nonfinal")


def _char_unigram_entropy(text: str) -> float:
    text = (text or "").strip()
    if not text:
        return 0.0
    counts = Counter(text)
    n = float(len(text))
    return -sum((v / n) * math.log(v / n) for v in counts.values())


def select_heuristic_entropy_once(step_texts: Sequence[str]) -> TriggerSelection:
    if not step_texts:
        return TriggerSelection(None, [], "no_steps")
    scores = [_char_unigram_entropy(x) for x in step_texts]
    best = int(np.argmax(scores))
    return TriggerSelection(best, list(range(len(step_texts))), "max_char_unigram_entropy_proxy", scores[best])


def _label_int(row: dict[str, Any], key: str) -> int | None:
    value = row.get(key)
    return int(value) if isinstance(value, (int, float)) and int(value) in (0, 1) else None


def _selection_from_alignment(alignment: StepAlignment, score: float, candidates: list[int], reason: str) -> TriggerSelection:
    label = alignment.boundary_row or {}
    return TriggerSelection(
        alignment.step_index, candidates, reason, score,
        _label_int(label, "boundary_label"), _label_int(label, "fate_critical_label"),
        True, "aligned", strategy_label="offline E2 risk score trigger",
    )


def select_offline_e2_risk_once(
    alignments: Sequence[StepAlignment], *, pipeline: Any, feature_names: tuple[str, ...],
    risk_threshold: float = 0.0,
) -> TriggerSelection:
    """Score only strictly aligned, precomputed E2 test rows; never manufacture missing features."""
    if not alignments:
        return TriggerSelection(None, [], "no_steps", aligned=False, alignment_reason="no_steps", strategy_label="offline E2 risk score trigger")
    bad = [a for a in alignments if not a.aligned]
    if bad:
        reasons = sorted({a.reason for a in bad})
        return TriggerSelection(
            None, [a.step_index for a in alignments], "alignment_mismatch_no_trigger",
            aligned=False, alignment_reason=";".join(reasons), strategy_label="offline E2 risk score trigger",
        )
    scores: list[float] = []
    for a in alignments:
        assert a.feature_row is not None
        row = ProbeDatasetRow.from_dict(a.feature_row)
        x = row_feature_vector(row, feature_names).reshape(1, -1)
        proba = pipeline.predict_proba(x)
        clf = pipeline.named_steps["clf"]
        classes = list(clf.classes_)
        pos_col = classes.index(1) if 1 in classes else (1 if proba.shape[1] > 1 else 0)
        scores.append(float(proba[0, pos_col]))
    best = int(np.argmax(scores))
    if scores[best] < float(risk_threshold):
        return TriggerSelection(
            None, [a.step_index for a in alignments], "risk_below_threshold_no_trigger",
            scores[best], aligned=True, alignment_reason="aligned_below_threshold",
            strategy_label=f"offline E2 risk score trigger (threshold={risk_threshold:g})",
        )
    return _selection_from_alignment(alignments[best], scores[best], [a.step_index for a in alignments], "max_offline_e2_test_risk_score")


def select_probe_top1_once(
    step_texts: Sequence[str], sample_id: str, *, pipeline: Any, feature_names: tuple[str, ...], alignments: Sequence[StepAlignment] | None = None
) -> TriggerSelection:
    """Compatibility name; now requires authentic aligned E2 rows and never inserts zeros."""
    if alignments is None:
        raise ValueError("probe_top1_once requires offline E2 alignments; zero-filled online features are forbidden")
    return select_offline_e2_risk_once(alignments, pipeline=pipeline, feature_names=feature_names)


def select_oracle_once(alignments: Sequence[StepAlignment], oracle_target: str = "fate_then_boundary") -> TriggerSelection:
    aligned = [a for a in alignments if a.aligned and a.boundary_row is not None]
    if not aligned:
        reason = ";".join(sorted({a.reason for a in alignments if not a.aligned})) or "no_steps"
        return TriggerSelection(None, [a.step_index for a in alignments], "oracle_alignment_failure_no_trigger", aligned=False, alignment_reason=reason, oracle_positive_available=None)
    def positive(a: StepAlignment, target: str) -> bool:
        row = a.boundary_row or {}
        b = int(row.get("boundary_label", 0) or 0)
        f = int(row.get("fate_critical_label", 0) or 0)
        return (target == "fate_critical" and f == 1) or (target == "boundary" and b == 1)
    ordered_targets = [oracle_target]
    if oracle_target == "fate_then_boundary":
        ordered_targets = ["fate_critical", "boundary"]
    for target in ordered_targets:
        for a in sorted(aligned, key=lambda x: x.step_index):
            if positive(a, target):
                label = a.boundary_row or {}
                return TriggerSelection(
                    a.step_index, [x.step_index for x in aligned], f"oracle_first_{target}_positive", float(a.step_index),
                    _label_int(label, "boundary_label"), _label_int(label, "fate_critical_label"),
                    True, "aligned", True, f"oracle:{oracle_target}",
                )
    return TriggerSelection(None, [a.step_index for a in aligned], "oracle_no_positive_no_trigger", aligned=True, alignment_reason="aligned_no_positive", oracle_positive_available=False, strategy_label=f"oracle:{oracle_target}")


def select_oracle_boundary_once(
    n_steps: int, sample_id: str, boundary_rows: Sequence[dict[str, Any]] | None = None, *, alignments: Sequence[StepAlignment] | None = None, oracle_target: str = "fate_then_boundary"
) -> TriggerSelection:
    if alignments is None:
        raise ValueError("oracle requires strict E2/E3 alignments; raw index clamping is forbidden")
    return select_oracle_once(alignments, oracle_target)


def select_oracle_middle_fallback_once(alignments: Sequence[StepAlignment], oracle_target: str = "fate_then_boundary") -> TriggerSelection:
    oracle = select_oracle_once(alignments, oracle_target)
    if oracle.selected_step is not None or oracle.oracle_positive_available is not False:
        return oracle
    middle = select_fixed_middle_once(len(alignments))
    middle.selection_reason = "explicit_middle_fallback_after_oracle_no_positive"
    middle.oracle_positive_available = False
    middle.strategy_label = f"oracle:{oracle_target}+middle_fallback"
    return middle


def load_fate_critical_first_hit(rows: Sequence[dict[str, Any]], sample_id: str) -> int | None:
    hits = sorted(int(r.get("step_index", -1)) for r in rows if str(r.get("sample_id")) == sample_id and int(r.get("fate_critical_label", 0) or 0) == 1)
    return hits[0] if hits else None


def load_boundary_first_hit(rows: Sequence[dict[str, Any]], sample_id: str) -> tuple[int | None, int | None, int | None]:
    candidates = sorted((int(r.get("step_index", -1)), r) for r in rows if str(r.get("sample_id")) == sample_id and (int(r.get("boundary_label", 0) or 0) == 1 or int(r.get("fate_critical_label", 0) or 0) == 1))
    if not candidates:
        return None, None, None
    i, r = candidates[0]
    return i, _label_int(r, "boundary_label"), _label_int(r, "fate_critical_label")


def boundary_hit(trigger_step: int | None, oracle_step_raw: int | None, n_steps: int) -> bool:
    return trigger_step is not None and oracle_step_raw is not None and trigger_step == oracle_step_raw
