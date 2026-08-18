"""
由 ``boundary_labels.jsonl``（``StepBoundaryRecord`` 行）构建最小 probe 数据集（``ProbeDatasetRow``）。

- **一行输入 → 一行输出**，不静默丢弃；非对象 JSON 或解析失败会报错并标明行号。
- 不依赖 tokenizer；``step_token_len_est`` 为可复现的启发式估计。
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from typing import Sequence
from dataclasses import fields
from pathlib import Path
from typing import Any, Iterable, Iterator

from e2.schema import CandidateRollout, ProbeDatasetRow, StepBoundaryRecord


def answer_distribution_stats_from_rollouts(
    rollouts: Sequence[CandidateRollout],
) -> tuple[float, float, float, float]:
    """
    对非空 ``final_answer_normalized`` 计经验分布，返回
    ``(step_entropy 自然底, top1_prob, top2_prob, top1_top2_gap)``。

    无 rollout 或无非空答案时全为 0；仅一种答案时熵为 0、top1=1、gap=1。
    """
    norms = [(r.final_answer_normalized or "").strip() for r in rollouts]
    norms = [n for n in norms if n]
    if not norms:
        return 0.0, 0.0, 0.0, 0.0
    c = Counter(norms)
    total = float(sum(c.values()))
    probs_sorted = sorted((cnt / total for cnt in c.values()), reverse=True)
    top1 = float(probs_sorted[0])
    top2 = float(probs_sorted[1]) if len(probs_sorted) > 1 else 0.0
    h = 0.0
    for cnt in c.values():
        p = cnt / total
        h -= p * math.log(p + 1e-12)
    gap = top1 - top2
    h = max(0.0, float(h))
    return h, top1, top2, float(gap)


def estimate_step_token_len(text: str) -> int:
    """
    极简稳定估计：
    - 空串 → 0
    - 英文为主（较多空白分词、CJK 占比低）→ ``len(text.split())``，至少为 1
    - 中文为主 → ``(字符数 + 2) // 3``
    """
    t = (text or "").strip()
    if not t:
        return 0
    n = len(t)
    parts = t.split()
    n_cjk = sum(1 for c in t if "\u4e00" <= c <= "\u9fff")
    cjk_ratio = n_cjk / n if n else 0.0
    if len(parts) >= 2 or (cjk_ratio < 0.15 and len(parts) >= 1):
        return max(1, len(parts))
    return max(1, (n + 2) // 3)


def step_char_len_of(original_step_text: str) -> int:
    """原始步文本字符长度（含空白），与协议一致。"""
    return len(original_step_text or "")


def count_nonempty_lines(path: Path) -> int:
    """物理行中非空（strip 后非空）行数，与解析迭代次数一致。"""
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def iter_nonempty_lines(path: Path) -> Iterator[tuple[int, str]]:
    """``(行号, strip 后内容)``，跳过空行；行号为文件中的物理行号（从 1 起）。"""
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            yield lineno, s


def boundary_record_to_probe_row(row: StepBoundaryRecord, *, split: str) -> ProbeDatasetRow:
    """一步一条最小 probe 行（不复制 question / prefix / candidate_rollouts 等）。"""
    ost = row.original_step_text or ""
    h, p1, p2, gap = answer_distribution_stats_from_rollouts(row.candidate_rollouts or [])
    return ProbeDatasetRow(
        sample_id=row.sample_id,
        step_index=row.step_index,
        position_ratio=row.position_ratio,
        step_char_len=step_char_len_of(ost),
        step_token_len_est=estimate_step_token_len(ost),
        step_entropy=h,
        top1_prob=p1,
        top2_prob=p2,
        top1_top2_gap=gap,
        boundary_label=row.boundary_label,
        fate_critical_label=row.fate_critical_label,
        num_steps=row.num_steps,
        split=split,
    )


def build_probe_dataset_from_boundary_jsonl(
    boundary_jsonl: Path,
    *,
    split: str = "train",
) -> tuple[list[ProbeDatasetRow], int]:
    """
    读取 boundary JSONL，**每条非空行**严格解析为一条 ``ProbeDatasetRow``。

    Returns:
        ``(rows, n_input_nonempty_lines)``；恒有 ``len(rows) == n_input_nonempty_lines``。
    """
    n_in = count_nonempty_lines(boundary_jsonl)
    rows: list[ProbeDatasetRow] = []
    for lineno, s in iter_nonempty_lines(boundary_jsonl):
        try:
            d = json.loads(s)
        except json.JSONDecodeError as e:
            raise ValueError(f"boundary_labels.jsonl 第 {lineno} 行 JSON 解析失败: {e}") from e
        if not isinstance(d, dict):
            raise ValueError(
                f"boundary_labels.jsonl 第 {lineno} 行应为 JSON 对象，实际为 {type(d).__name__}"
            )
        rec = StepBoundaryRecord.from_dict(d)
        rows.append(boundary_record_to_probe_row(rec, split=split))

    if len(rows) != n_in:
        raise RuntimeError(
            f"内部不一致: 非空输入行数 {n_in} 与写出条数 {len(rows)}（不应发生，请报告）"
        )
    return rows, n_in


def write_probe_jsonl(rows: Iterable[ProbeDatasetRow], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")


def _probe_dataset_csv_fieldnames() -> list[str]:
    return [f.name for f in fields(ProbeDatasetRow)]


def write_probe_csv(rows: Iterable[ProbeDatasetRow], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = _probe_dataset_csv_fieldnames()
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            d = row.to_dict()
            flat: dict[str, Any] = {}
            for k in names:
                v = d.get(k)
                if v is None:
                    flat[k] = ""
                else:
                    flat[k] = v
            w.writerow(flat)


def _ternary_label_dist(rows: list[ProbeDatasetRow], attr: str) -> dict[str, int]:
    c: Counter[str] = Counter()
    for r in rows:
        v = getattr(r, attr)
        if v is None:
            c["null"] += 1
        elif v == 0:
            c["0"] += 1
        elif v == 1:
            c["1"] += 1
        else:
            c[f"other({v!r})"] += 1
    return dict(c)


def summarize_probe_dataset_rows(
    rows: list[ProbeDatasetRow],
    *,
    n_input_nonempty_lines: int,
) -> dict[str, Any]:
    """计数、标签分布、异常摘要（不依赖 boundary 全文，仅行内字段）。"""
    n = len(rows)
    b_pos = sum(1 for r in rows if r.boundary_label == 1)
    f_pos = sum(1 for r in rows if r.fate_critical_label == 1)

    empty_char = sum(1 for r in rows if r.step_char_len == 0)
    empty_tok = sum(1 for r in rows if r.step_token_len_est == 0)

    bad_sample = sum(1 for r in rows if not (r.sample_id or "").strip())
    bad_step_idx = sum(1 for r in rows if r.step_index < 0)

    pr_bad = 0
    for r in rows:
        pr = r.position_ratio
        if isinstance(pr, float) and math.isnan(pr):
            pr_bad += 1
        elif r.num_steps > 1 and (pr < 0.0 or pr > 1.0):
            pr_bad += 1

    count_mismatch = n != n_input_nonempty_lines

    return {
        "n_input_nonempty_lines": n_input_nonempty_lines,
        "n_output_rows": n,
        "count_mismatch": count_mismatch,
        "boundary_label_1": b_pos,
        "boundary_label_1_ratio": (b_pos / n) if n else 0.0,
        "fate_critical_label_1": f_pos,
        "fate_critical_label_1_ratio": (f_pos / n) if n else 0.0,
        "boundary_label_distribution": _ternary_label_dist(rows, "boundary_label"),
        "fate_critical_label_distribution": _ternary_label_dist(rows, "fate_critical_label"),
        "step_char_len_zero": empty_char,
        "step_token_len_est_zero": empty_tok,
        "missing_sample_id": bad_sample,
        "step_index_negative": bad_step_idx,
        "position_ratio_out_of_range_or_nan": pr_bad,
    }


# 向后兼容旧名（若外部引用）
def build_probe_examples_from_boundary_jsonl(
    boundary_jsonl: Path,
    *,
    split: str = "train",
) -> list[ProbeDatasetRow]:
    rows, _ = build_probe_dataset_from_boundary_jsonl(boundary_jsonl, split=split)
    return rows
