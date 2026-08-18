"""
E2 触发策略：离线评估（基于 ``test_predictions.jsonl`` + ``probe_dataset`` 对齐标签与特征）。

不做真实协作重跑，仅比较各策略在测试折候选步上选中单步后，是否命中 ``boundary_label=1`` / ``fate_critical_label=1``。
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from e2.schema import ProbeDatasetRow, TriggerEvalRecord

StrategyName = Literal[
    "random",
    "highest_position_ratio",
    "highest_step_char_len",
    "highest_probe_score",
]

STRATEGY_NAMES: tuple[StrategyName, ...] = (
    "random",
    "highest_position_ratio",
    "highest_step_char_len",
    "highest_probe_score",
)


@dataclass
class MergedCandidate:
    """测试折一行预测 + probe_dataset 对齐后的候选触发步。"""

    sample_id: str
    step_index: int
    y_score: float
    position_ratio: float
    step_char_len: int
    boundary_label: int
    fate_critical_label: int


def load_probe_dataset_index(path: Path) -> dict[tuple[str, int], ProbeDatasetRow]:
    """``(sample_id, step_index)`` → 行。"""
    out: dict[tuple[str, int], ProbeDatasetRow] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = ProbeDatasetRow.from_dict(json.loads(s))
            out[(row.sample_id, row.step_index)] = row
    return out


def load_test_predictions_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def _label_int(v: int | None) -> int:
    return int(v) if v is not None else 0


def merge_test_predictions_with_probe(
    test_pred_rows: list[dict[str, Any]],
    probe_by_key: dict[tuple[str, int], ProbeDatasetRow],
) -> tuple[list[MergedCandidate], int]:
    """返回合并后的候选列表（扁平），及因缺少 probe 对齐而跳过的行数。"""
    merged: list[MergedCandidate] = []
    skipped = 0
    for row in test_pred_rows:
        sid = str(row.get("sample_id", ""))
        st = int(row.get("step_index", -1))
        key = (sid, st)
        pr = probe_by_key.get(key)
        if pr is None:
            skipped += 1
            continue
        merged.append(
            MergedCandidate(
                sample_id=sid,
                step_index=st,
                y_score=float(row.get("y_prob", row.get("y_score", 0.0))),
                position_ratio=float(pr.position_ratio),
                step_char_len=int(pr.step_char_len),
                boundary_label=_label_int(pr.boundary_label),
                fate_critical_label=_label_int(pr.fate_critical_label),
            )
        )
    return merged, skipped


def group_candidates_by_sample(
    merged: list[MergedCandidate],
) -> dict[str, list[MergedCandidate]]:
    g: dict[str, list[MergedCandidate]] = {}
    for m in merged:
        g.setdefault(m.sample_id, []).append(m)
    return g


def _pick_max_tie_smallest_step(
    cands: list[MergedCandidate],
    key_fn: Callable[[MergedCandidate], float],
) -> MergedCandidate:
    """主键最大；并列时选更小 ``step_index``。"""
    return max(cands, key=lambda r: (key_fn(r), -r.step_index))


def select_trigger_step(
    cands: list[MergedCandidate],
    strategy: StrategyName,
    rng: random.Random,
) -> MergedCandidate:
    if not cands:
        raise ValueError("empty candidates")
    if strategy == "random":
        return rng.choice(cands)
    if strategy == "highest_position_ratio":
        return _pick_max_tie_smallest_step(cands, lambda r: r.position_ratio)
    if strategy == "highest_step_char_len":
        return _pick_max_tie_smallest_step(cands, lambda r: float(r.step_char_len))
    if strategy == "highest_probe_score":
        return _pick_max_tie_smallest_step(cands, lambda r: r.y_score)
    raise ValueError(f"unknown strategy: {strategy!r}")


def evaluate_offline_trigger_strategies(
    groups: dict[str, list[MergedCandidate]],
    *,
    random_seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    对每个 ``sample_id``、每种策略选唯一 trigger step，统计命中率与 ``step_index`` 分布。

    Returns:
        ``(summary_dict, flat_selection_rows)``；summary 不含逐条 selections，明细写入 jsonl。
    """
    sample_ids = sorted(groups.keys())
    n_samples = len(sample_ids)

    per_strategy: dict[str, Any] = {}
    flat_selections: list[dict[str, Any]] = []
    rng = random.Random(random_seed)

    for strat in STRATEGY_NAMES:
        boundary_hits = 0
        fate_hits = 0
        step_dist: Counter[int] = Counter()

        for sid in sample_ids:
            cands = groups[sid]
            if not cands:
                continue
            pick = select_trigger_step(cands, strat, rng)
            b_hit = pick.boundary_label == 1
            f_hit = pick.fate_critical_label == 1
            if b_hit:
                boundary_hits += 1
            if f_hit:
                fate_hits += 1
            step_dist[pick.step_index] += 1
            flat_selections.append(
                {
                    "strategy": strat,
                    "sample_id": sid,
                    "step_index": pick.step_index,
                    "boundary_hit": b_hit,
                    "fate_critical_hit": f_hit,
                }
            )

        per_strategy[strat] = {
            "n_samples": n_samples,
            "boundary_hits": boundary_hits,
            "fate_critical_hits": fate_hits,
            "boundary_hit_rate": (boundary_hits / n_samples) if n_samples else 0.0,
            "fate_critical_hit_rate": (fate_hits / n_samples) if n_samples else 0.0,
            "step_index_distribution": {str(k): v for k, v in sorted(step_dist.items())},
        }

    summary = {
        "n_samples_evaluated": n_samples,
        "sample_ids": sample_ids,
        "strategies": per_strategy,
        "random_seed": random_seed,
    }
    return summary, flat_selections


def run_offline_trigger_hit_evaluation(
    *,
    test_predictions_jsonl: Path,
    probe_dataset_jsonl: Path,
    out_dir: Path,
    random_seed: int,
) -> dict[str, Any]:
    """
    读入测试预测与 probe 数据集，写出 ``offline_trigger_summary.json``（汇总指标与 ``step_index`` 分布）与 ``offline_trigger_selections.jsonl``（逐策略逐样本选中明细）。

    Returns:
        汇总 dict（与写出 summary JSON 内容一致）。
    """
    test_rows = load_test_predictions_rows(test_predictions_jsonl)
    probe_idx = load_probe_dataset_index(probe_dataset_jsonl)
    merged, skipped = merge_test_predictions_with_probe(test_rows, probe_idx)
    groups = group_candidates_by_sample(merged)

    summary, flat_selections = evaluate_offline_trigger_strategies(groups, random_seed=random_seed)
    summary["inputs"] = {
        "test_predictions_jsonl": str(test_predictions_jsonl.resolve()),
        "probe_dataset_jsonl": str(probe_dataset_jsonl.resolve()),
    }
    summary["rows_skipped_missing_probe_merge"] = skipped
    summary["n_merged_candidates"] = len(merged)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "offline_trigger_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    flat_path = out_dir / "offline_trigger_selections.jsonl"
    with flat_path.open("w", encoding="utf-8") as f:
        for row in flat_selections:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return summary


# ---------------------------------------------------------------------------
# 遗留骨架（manifest + 占位打分）；新流水线请用 ``run_offline_trigger_hit_evaluation``
# ---------------------------------------------------------------------------


@dataclass
class TriggerEvalConfig:
    """评估运行参数占位。"""

    probe_checkpoint: Path
    eval_manifest: Path
    out_dir: Path


def score_batch(
    checkpoint: Path,
    manifest_rows: list[dict[str, Any]],
) -> list[float]:
    _ = checkpoint
    return [0.0] * len(manifest_rows)


def decisions_from_scores(
    scores: list[float],
    *,
    threshold: float = 0.5,
    sample_ids: list[str] | None = None,
) -> list[TriggerEvalRecord]:
    ids = sample_ids or [f"row_{i}" for i in range(len(scores))]
    out: list[TriggerEvalRecord] = []
    for i, s in enumerate(scores):
        out.append(
            TriggerEvalRecord(
                sample_id=ids[i],
                trigger_score=float(s),
                threshold=float(threshold),
                should_trigger=bool(s >= threshold),
            )
        )
    return out


def run_trigger_eval(cfg: dict[str, Any], project_root: Path) -> tuple[Path, dict[str, Any] | None]:
    """
    若配置含 ``trigger_eval``，执行离线命中率评估并返回 ``(out_dir, summary)``；
    否则走旧版 manifest 骨架，返回 ``(out_dir, None)``。
    """
    te = cfg.get("trigger_eval")
    if isinstance(te, dict) and te.get("test_predictions_jsonl"):
        seed = int(te.get("random_seed", cfg.get("experiment", {}).get("seed", 42)))
        tp = project_root / str(te["test_predictions_jsonl"])
        pd_path = project_root / str(te.get("probe_dataset_jsonl", "outputs/e2/probe_dataset/probe_dataset.jsonl"))
        out_dir = project_root / str(te.get("out_dir", "outputs/e2/trigger_eval_offline"))
        summary = run_offline_trigger_hit_evaluation(
            test_predictions_jsonl=tp,
            probe_dataset_jsonl=pd_path,
            out_dir=Path(out_dir),
            random_seed=seed,
        )
        return Path(out_dir), summary

    import json as _json

    tr = cfg.get("trigger") or {}
    te_cfg = TriggerEvalConfig(
        probe_checkpoint=project_root / str(tr.get("probe_checkpoint", "")),
        eval_manifest=project_root / str(tr.get("eval_manifest", "")),
        out_dir=project_root / str(tr.get("out_dir", "results/e2/trigger_eval")),
    )
    te_cfg.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    if te_cfg.eval_manifest.is_file():
        with te_cfg.eval_manifest.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    manifest_rows.append(_json.loads(line))
    threshold = float(tr.get("threshold", 0.5))
    scores = score_batch(te_cfg.probe_checkpoint, manifest_rows)
    decisions: list[TriggerEvalRecord] = []
    for i, s in enumerate(scores):
        base = dict(manifest_rows[i]) if i < len(manifest_rows) else {}
        base["trigger_score"] = float(s)
        base["threshold"] = threshold
        base["should_trigger"] = bool(s >= threshold)
        decisions.append(TriggerEvalRecord.from_dict(base))
    out_jsonl = te_cfg.out_dir / "decisions.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for d in decisions:
            f.write(_json.dumps(d.to_dict(), ensure_ascii=False) + "\n")
    return te_cfg.out_dir, None
