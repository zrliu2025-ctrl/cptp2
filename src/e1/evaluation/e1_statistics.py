"""
E1：基于 bifurcation 标注的核心汇总统计（CPTP density、每题分叉数、与主轨迹正确率关系、位置分布等）。
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_bifurcation_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"bifurcation JSONL 不存在: {p.resolve()}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def load_total_steps_from_segmented(path: str | Path) -> dict[str, int]:
    """每个 ``sample_id`` 对应 ``len(parsed_steps)``（主轨迹步数）。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"segmented JSONL 不存在: {p.resolve()}")
    out: dict[str, int] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        sid = str(row.get("sample_id", ""))
        ps = row.get("parsed_steps") or []
        if sid:
            out[sid] = len(ps)
    return out


def load_main_trajectory_correctness(path: str | Path) -> dict[str, bool]:
    """
    从主轨迹 JSONL 加载 ``sample_id -> is_correct``。

    若同一 ``sample_id`` 重复出现，以最后一条为准（但正常情况下应唯一）。
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"main_trajectory JSONL 不存在: {p.resolve()}")
    out: dict[str, bool] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        sid = str(row.get("sample_id", ""))
        if not sid:
            continue
        out[sid] = bool(row.get("is_correct", False))
    return out


def compute_e1_summary(
    bifurcation_rows: list[dict[str, Any]],
    total_steps_by_sample: dict[str, int],
) -> dict[str, Any]:
    """
    计算 E1 汇总指标。

    Parameters
    ----------
    total_steps_by_sample:
        用于 ``step_id / total_steps`` 归一化；缺失的 ``sample_id`` 将用该样本已出现行的
        ``max(step_id)+1`` 作为 ``total_steps`` 的启发式回退。
    """
    if not bifurcation_rows:
        return {
            "n_step_records": 0,
            "n_samples": 0,
            "cptp_density": None,
            "total_cptp_steps": 0,
            "per_sample_cptp_count": {},
            "cptp_count_histogram": {},
            "final_wrong_rate_samples_with_any_cptp": None,
            "final_wrong_rate_samples_with_no_cptp": None,
            "n_samples_with_any_cptp": 0,
            "n_samples_with_no_cptp": 0,
            "cptp_normalized_positions": [],
            "notes": "empty bifurcation rows",
        }

    n = len(bifurcation_rows)
    total_cptp = sum(1 for r in bifurcation_rows if int(r.get("bifurcation_label", 0)) == 1)
    cptp_density = total_cptp / n if n else 0.0
    cptp_density_denominator = "tested_step_records"

    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bifurcation_rows:
        sid = str(r.get("sample_id", ""))
        if sid:
            by_sample[sid].append(r)

    # 回退：未在 segmented 中出现的样本
    fallback_ts: dict[str, int] = {}
    for sid, rs in by_sample.items():
        if sid not in total_steps_by_sample:
            max_sid = max(int(x.get("step_id", 0)) for x in rs)
            fallback_ts[sid] = max_sid + 1

    per_sample_cptp: dict[str, int] = {}
    for sid, rs in by_sample.items():
        per_sample_cptp[sid] = sum(1 for x in rs if int(x.get("bifurcation_label", 0)) == 1)

    # 每题 CPTP 个数分布（样本级直方图）
    cptp_count_hist: dict[int, int] = defaultdict(int)
    for c in per_sample_cptp.values():
        cptp_count_hist[int(c)] += 1

    samples_with_cptp: list[str] = [s for s, c in per_sample_cptp.items() if c > 0]
    samples_no_cptp: list[str] = [s for s, c in per_sample_cptp.items() if c == 0]

    def _wrong(rs: list[dict[str, Any]]) -> bool:
        return not bool(rs[0].get("original_path_correct", False))

    def _rate(sids: list[str]) -> float | None:
        if not sids:
            return None
        wrong = sum(1 for s in sids if _wrong(by_sample[s]))
        return wrong / len(sids)

    rate_any = _rate(samples_with_cptp)
    rate_none = _rate(samples_no_cptp)

    # 归一化位置（标准定义）：step_index / max(total_steps - 1, 1)
    norm_positions: list[float] = []
    for r in bifurcation_rows:
        if int(r.get("bifurcation_label", 0)) != 1:
            continue
        sid = str(r.get("sample_id", ""))
        si_raw = r.get("step_index", r.get("step_id", 0))
        try:
            step_index = int(si_raw)
        except (TypeError, ValueError):
            step_index = 0
        ts = total_steps_by_sample.get(sid) or fallback_ts.get(sid, 0)
        if ts <= 0:
            continue
        norm_positions.append(normalized_step_position(step_index, int(ts)))

    return {
        "n_step_records": n,
        "n_samples": len(by_sample),
        "cptp_density": cptp_density,
        "cptp_density_denominator": cptp_density_denominator,
        "tested_step_records": n,
        "total_cptp_steps": total_cptp,
        "per_sample_cptp_count": dict(sorted(per_sample_cptp.items())),
        "cptp_count_histogram": {str(k): v for k, v in sorted(cptp_count_hist.items())},
        "final_wrong_rate_samples_with_any_cptp": rate_any,
        "final_wrong_rate_samples_with_no_cptp": rate_none,
        "n_samples_with_any_cptp": len(samples_with_cptp),
        "n_samples_with_no_cptp": len(samples_no_cptp),
        "cptp_normalized_positions": norm_positions,
        "normalized_step_position_definition": "step_index / max(total_steps - 1, 1)",
        "total_steps_by_sample": {**total_steps_by_sample, **fallback_ts},
    }


def normalized_step_position(step_index: int, total_steps: int) -> float:
    """
    归一化位置定义（冻结公式，避免除零）：

        normalized_step_position = step_index / max(total_steps - 1, 1)

    其中 ``step_index`` 与 ``total_steps`` 均为 0-based 语义下的计数：
    - ``step_index``：该样本的第几个 step（从 0 开始）
    - ``total_steps``：该样本总 step 数（等于 ``len(parsed_steps)``）

    当 ``total_steps <= 1`` 时，分母取 1，使得位置落在 [0, +inf) 的可计算值，
    且不会因除零导致崩溃。
    """
    denom = max(int(total_steps) - 1, 1)
    return float(int(step_index)) / float(denom)


def compute_cptp_position_summary(
    bifurcation_rows: list[dict[str, Any]],
    total_steps_by_sample: dict[str, int],
) -> dict[str, Any]:
    """
    CPTP 位置分布相关聚合（只在统计层新增，不改主流程）。

    输入约定：
    - ``bifurcation_rows``：至少含 ``sample_id``、``bifurcation_label``，以及 ``step_index`` 或 ``step_id``。
    - ``total_steps_by_sample``：``sample_id -> total_steps``（通常由 segmented JSONL 的 ``len(parsed_steps)`` 得到）。
    """
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bifurcation_rows:
        sid = str(r.get("sample_id", ""))
        if sid:
            by_sample[sid].append(r)

    skipped_sample_count = 0
    cptp_norm_positions: list[float] = []

    first_step_index: dict[str, int | None] = {}
    last_step_index: dict[str, int | None] = {}
    first_norm_pos: dict[str, float | None] = {}
    last_norm_pos: dict[str, float | None] = {}
    is_correct_by_sample: dict[str, bool | None] = {}

    for sid, rs in by_sample.items():
        # correctness：沿用 bifurcation 行内的 original_path_correct（同一 sample 下应一致）
        if rs:
            is_correct_by_sample[sid] = bool(rs[0].get("original_path_correct", False))
        else:
            is_correct_by_sample[sid] = None

        total_steps = total_steps_by_sample.get(sid)
        if total_steps is None:
            skipped_sample_count += 1
            total_steps = -1

        cptp_steps: list[int] = []
        for r in rs:
            if int(r.get("bifurcation_label", 0)) != 1:
                continue
            si = r.get("step_index", r.get("step_id"))
            if si is None:
                continue
            try:
                cptp_steps.append(int(si))
            except (TypeError, ValueError):
                continue

        cptp_steps_sorted = sorted(set(cptp_steps))
        if not cptp_steps_sorted:
            first_step_index[sid] = None
            last_step_index[sid] = None
            first_norm_pos[sid] = None
            last_norm_pos[sid] = None
            continue

        first_si = cptp_steps_sorted[0]
        last_si = cptp_steps_sorted[-1]
        first_step_index[sid] = first_si
        last_step_index[sid] = last_si

        if total_steps is None or int(total_steps) <= 0:
            # total_steps 缺失：位置置 null，但仍保留 step_index
            first_norm_pos[sid] = None
            last_norm_pos[sid] = None
            continue

        first_norm_pos[sid] = normalized_step_position(first_si, int(total_steps))
        last_norm_pos[sid] = normalized_step_position(last_si, int(total_steps))

        for si in cptp_steps_sorted:
            cptp_norm_positions.append(normalized_step_position(si, int(total_steps)))

    def _mean(xs: list[float]) -> float | None:
        return (sum(xs) / len(xs)) if xs else None

    defined_first: list[tuple[str, float]] = [
        (sid, float(pos)) for sid, pos in first_norm_pos.items() if pos is not None
    ]
    mean_all = _mean([p for _, p in defined_first])

    defined_first_correct = [
        p
        for sid, p in defined_first
        if is_correct_by_sample.get(sid) is True
    ]
    defined_first_wrong = [
        p
        for sid, p in defined_first
        if is_correct_by_sample.get(sid) is False
    ]

    return {
        "normalized_step_position_definition": "step_index / max(total_steps - 1, 1)",
        "skipped_sample_count": skipped_sample_count,
        "cptp_position_distribution": cptp_norm_positions,
        "first_cptp_step_index_per_sample": first_step_index,
        "first_cptp_normalized_position_per_sample": first_norm_pos,
        "last_cptp_step_index_per_sample": last_step_index,
        "last_cptp_normalized_position_per_sample": last_norm_pos,
        "mean_first_cptp_pos_all": mean_all,
        "mean_first_cptp_pos_correct": _mean(defined_first_correct),
        "mean_first_cptp_pos_wrong": _mean(defined_first_wrong),
        "num_samples_with_defined_first_cptp": len(defined_first),
    }


def write_first_cptp_per_sample_csv(
    position_summary: dict[str, Any],
    total_steps_by_sample: dict[str, int],
    path: str | Path,
) -> None:
    """
    输出每个 sample 的 first/last CPTP 位置（无 CPTP 则为 null），用于人工核查与下游分析。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    first_si = position_summary.get("first_cptp_step_index_per_sample") or {}
    last_si = position_summary.get("last_cptp_step_index_per_sample") or {}
    first_pos = position_summary.get("first_cptp_normalized_position_per_sample") or {}
    last_pos = position_summary.get("last_cptp_normalized_position_per_sample") or {}

    # is_correct 从 position_summary 无法直接保证齐全；使用 first_pos 的键集合做输出并尽量覆盖 total_steps_by_sample
    sids = sorted({*first_si.keys(), *total_steps_by_sample.keys()})

    # 尝试从 per-sample normalized pos 推断 correctness（它在 summary 中不一定包含）
    # 这里不强依赖 correctness：若无则空
    lines: list[str] = [
        "sample_id,total_steps,first_cptp_step_index,first_cptp_normalized_position,last_cptp_step_index,last_cptp_normalized_position"
    ]
    for sid in sids:
        ts = total_steps_by_sample.get(sid)
        v_ts = "" if ts is None else str(int(ts))

        fsi = first_si.get(sid, None)
        lsi = last_si.get(sid, None)
        fpos = first_pos.get(sid, None)
        lpos = last_pos.get(sid, None)

        def _v(x: Any) -> str:
            return "" if x is None else str(x)

        lines.append(
            ",".join(
                [
                    sid,
                    v_ts,
                    _v(fsi),
                    _v(fpos),
                    _v(lsi),
                    _v(lpos),
                ]
            )
        )

    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compute_sample_level_risk_summary(
    bifurcation_rows: list[dict[str, Any]],
    main_correct_by_sample: dict[str, bool],
) -> dict[str, Any]:
    """
    sample-level 风险指标（新增聚合，不改主流程）。

    输入：
    - ``bifurcation_rows``：含 ``sample_id`` 与 ``bifurcation_label`` 的 step 级记录
    - ``main_correct_by_sample``：``sample_id -> is_correct``（来自主轨迹 JSONL）

    缺失处理：
    - 若某 sample 只在 bifurcation 中出现但不在 main 里，则计入 ``skipped_missing_main_count``，
      且与正确率相关的条件概率/均值统计中跳过该 sample。
    """
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bifurcation_rows:
        sid = str(r.get("sample_id", ""))
        if sid:
            by_sample[sid].append(r)

    total_samples = len(by_sample)

    cptp_count_per_sample: dict[str, int] = {}
    for sid, rs in by_sample.items():
        cptp_count_per_sample[sid] = sum(
            1 for x in rs if int(x.get("bifurcation_label", 0)) == 1
        )

    samples_with_any_cptp = [sid for sid, c in cptp_count_per_sample.items() if c > 0]
    samples_without_cptp = [sid for sid, c in cptp_count_per_sample.items() if c == 0]

    sample_cptp_rate = (len(samples_with_any_cptp) / total_samples) if total_samples else None

    # 分布统计（0/1/2+）
    num_samples_with_0_cptp = sum(1 for c in cptp_count_per_sample.values() if c == 0)
    num_samples_with_1_cptp = sum(1 for c in cptp_count_per_sample.values() if c == 1)
    num_samples_with_2plus_cptp = sum(1 for c in cptp_count_per_sample.values() if c >= 2)

    # 完整直方图（样本级）
    hist: dict[int, int] = defaultdict(int)
    for c in cptp_count_per_sample.values():
        hist[int(c)] += 1

    skipped_missing_main_count = 0

    def _wrong_rate(sids: list[str]) -> float | None:
        known: list[bool] = []
        nonlocal skipped_missing_main_count
        for sid in sids:
            if sid not in main_correct_by_sample:
                skipped_missing_main_count += 1
                continue
            known.append(bool(main_correct_by_sample[sid]))
        if not known:
            return None
        wrong = sum(1 for ok in known if not ok)
        return wrong / len(known)

    wr_has = _wrong_rate(samples_with_any_cptp)
    wr_no = _wrong_rate(samples_without_cptp)

    acc_has = (1.0 - wr_has) if wr_has is not None else None
    acc_no = (1.0 - wr_no) if wr_no is not None else None

    # 平均 CPTP 个数（按主轨迹正确性分组，仅使用 main 中存在的样本）
    correct_counts: list[int] = []
    wrong_counts: list[int] = []
    for sid, c in cptp_count_per_sample.items():
        ok = main_correct_by_sample.get(sid)
        if ok is None:
            continue
        if ok:
            correct_counts.append(int(c))
        else:
            wrong_counts.append(int(c))

    def _mean_int(xs: list[int]) -> float | None:
        return (sum(xs) / len(xs)) if xs else None

    return {
        "total_samples": total_samples,
        "samples_with_any_cptp": len(samples_with_any_cptp),
        "samples_without_cptp": len(samples_without_cptp),
        "sample_cptp_rate": sample_cptp_rate,
        "cptp_count_per_sample": dict(sorted(cptp_count_per_sample.items())),
        "num_samples_with_0_cptp": num_samples_with_0_cptp,
        "num_samples_with_1_cptp": num_samples_with_1_cptp,
        "num_samples_with_2plus_cptp": num_samples_with_2plus_cptp,
        "cptp_count_per_sample_histogram": {str(k): v for k, v in sorted(hist.items())},
        "wrong_rate_given_has_cptp": wr_has,
        "wrong_rate_given_no_cptp": wr_no,
        "accuracy_given_has_cptp": acc_has,
        "accuracy_given_no_cptp": acc_no,
        "avg_cptp_count_in_correct_samples": _mean_int(correct_counts),
        "avg_cptp_count_in_wrong_samples": _mean_int(wrong_counts),
        "skipped_missing_main_count": skipped_missing_main_count,
    }


def write_sample_level_summary_csv(summary: dict[str, Any], path: str | Path) -> None:
    """标量写入 ``metric,value``；分布类写入多行带前缀。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["metric,value"]

    scalar_keys = [
        "total_samples",
        "samples_with_any_cptp",
        "samples_without_cptp",
        "sample_cptp_rate",
        "num_samples_with_0_cptp",
        "num_samples_with_1_cptp",
        "num_samples_with_2plus_cptp",
        "wrong_rate_given_has_cptp",
        "wrong_rate_given_no_cptp",
        "accuracy_given_has_cptp",
        "accuracy_given_no_cptp",
        "avg_cptp_count_in_correct_samples",
        "avg_cptp_count_in_wrong_samples",
        "skipped_missing_main_count",
    ]
    for k in scalar_keys:
        v = summary.get(k)
        if v is None:
            continue
        lines.append(f"{k},{v}")

    hist = summary.get("cptp_count_per_sample_histogram") or {}
    for k, v in sorted(hist.items(), key=lambda x: int(x[0])):
        lines.append(f"cptp_count_per_sample_bin_{k},{v}")

    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compute_flip_metrics_summary(bifurcation_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    命运翻转指标与 strong CPTP（v1）聚合。

    依赖 step-level 行中字段（由 bifurcation_labeler 生成）：
    - deviation_from_original_path
    - correct_to_wrong_exists
    - wrong_to_correct_exists
    - answer_flip_severity
    - cptp_flip_strong_v1（兼容旧字段：cptp_strong_v1）
    """
    n = len(bifurcation_rows)
    if n == 0:
        return {
            "n_step_records": 0,
            "deviation_from_original_path_rate": None,
            "wrong_inducing_step_count": 0,
            "correcting_step_count": 0,
            "correct_to_wrong_rate": None,
            "wrong_to_correct_rate": None,
            "num_steps_with_both_direction_flips": 0,
            "cptp_strong_steps": 0,
            "cptp_strong_density": None,
            "notes": "empty bifurcation rows",
        }

    dev_count = sum(1 for r in bifurcation_rows if bool(r.get("deviation_from_original_path", False)))
    wrong_inducing = sum(1 for r in bifurcation_rows if bool(r.get("correct_to_wrong_exists", False)))
    correcting = sum(1 for r in bifurcation_rows if bool(r.get("wrong_to_correct_exists", False)))
    both_dir = sum(1 for r in bifurcation_rows if str(r.get("answer_flip_severity", "")) == "both_directions_possible")
    strong_steps = sum(
        1
        for r in bifurcation_rows
        if bool(r.get("cptp_flip_strong_v1", r.get("cptp_strong_v1", False)))
    )

    return {
        "n_step_records": n,
        "deviation_from_original_path_rate": dev_count / n,
        "wrong_inducing_step_count": wrong_inducing,
        "correcting_step_count": correcting,
        "correct_to_wrong_rate": wrong_inducing / n,
        "wrong_to_correct_rate": correcting / n,
        "num_steps_with_both_direction_flips": both_dir,
        # 新字段（推荐）
        "cptp_flip_strong_steps_v1": strong_steps,
        "cptp_flip_strong_density_v1": strong_steps / n,
        "flip_strong_definition_v1": "bifurcation_label==1 AND deviation_from_original_path==True AND (correct_to_wrong_exists OR wrong_to_correct_exists)",
        # 兼容旧字段：保留一轮（deprecated）
        "cptp_strong_steps": strong_steps,
        "cptp_strong_density": strong_steps / n,
        "strong_definition": "DEPRECATED: use flip_strong_definition_v1; this is flip-based strong (not protocol strong).",
        "cptp_strong_deprecated": True,
    }


def write_step_level_flip_metrics_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    """
    step-level 明细落盘（CSV），用于人工审查与复现。

    无法保证字段全存在时，用空单元格输出。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    cols = [
        "sample_id",
        "step_id",
        "step_index",
        "bifurcation_label",
        "original_path_answer",
        "original_path_correct",
        "candidate_answers",
        "candidate_correctness_list",
        "deviation_from_original_path",
        "correct_to_wrong_exists",
        "wrong_to_correct_exists",
        "answer_flip_severity",
        # 新字段（推荐）
        "cptp_flip_strong_v1",
        # 兼容旧字段：保留一轮（deprecated）
        "cptp_strong_v1",
    ]

    def esc(x: Any) -> str:
        s = "" if x is None else str(x)
        if any(ch in s for ch in [",", "\"", "\n"]):
            s = s.replace("\"", "\"\"")
            return f"\"{s}\""
        return s

    lines: list[str] = [",".join(cols)]
    for r in rows:
        row_out: list[str] = []
        for c in cols:
            v = r.get(c)
            # 列表字段用 JSON 字符串
            if c in ("candidate_answers", "candidate_correctness_list"):
                v = json.dumps(v if v is not None else [], ensure_ascii=False)
            row_out.append(esc(v))
        lines.append(",".join(row_out))

    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary_json(summary: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def write_summary_csv(summary: dict[str, Any], path: str | Path) -> None:
    """标量写入 ``metric,value``；分布类写入多行带前缀。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["metric,value"]

    scalar_keys = [
        "n_step_records",
        "n_samples",
        "cptp_density",
        "total_cptp_steps",
        "final_wrong_rate_samples_with_any_cptp",
        "final_wrong_rate_samples_with_no_cptp",
        "n_samples_with_any_cptp",
        "n_samples_with_no_cptp",
    ]
    for k in scalar_keys:
        if k in summary and summary[k] is not None:
            v = summary[k]
            lines.append(f"{k},{v}")

    cch = summary.get("cptp_count_histogram") or {}
    for k, v in sorted(cch.items(), key=lambda x: int(x[0])):
        lines.append(f"cptp_count_per_sample_bin_{k},{v}")

    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Extended analytics (coverage / position bins / step exposure / case lists)
# 与主实验解耦：仅基于 segmented + bifurcation 行做后验统计。
# ---------------------------------------------------------------------------


def is_usable_step_dict(step: dict[str, Any]) -> bool:
    """与 ``scripts/e1/test_e1_closed_loop._is_usable_step`` 对齐：非空且非答案行。"""
    t = str(step.get("step_text", "")).strip()
    if not t:
        return False
    if t.startswith("####"):
        return False
    return True


def load_usable_step_counts_from_segmented(path: str | Path) -> dict[str, int]:
    """``sample_id -> usable_step_count``（按 parsed_steps 顺序过滤）。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"segmented JSONL 不存在: {p.resolve()}")
    out: dict[str, int] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        sid = str(row.get("sample_id", ""))
        if not sid:
            continue
        parsed = row.get("parsed_steps") or []
        n = sum(1 for s in parsed if isinstance(s, dict) and is_usable_step_dict(s))
        out[sid] = n
    return out


def load_segmented_sample_order(path: str | Path) -> list[str]:
    """保持 JSONL 行顺序的 sample_id 列表（去重保留首次出现）。"""
    p = Path(path)
    seen: set[str] = set()
    order: list[str] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        sid = str(row.get("sample_id", ""))
        if sid and sid not in seen:
            seen.add(sid)
            order.append(sid)
    return order


def _row_step_index(r: dict[str, Any]) -> int:
    if "step_index" in r and r.get("step_index") is not None:
        try:
            return int(r["step_index"])
        except (TypeError, ValueError):
            pass
    try:
        return int(r.get("step_id", -1))
    except (TypeError, ValueError):
        return -1


def _flip_strong_v1(r: dict[str, Any]) -> bool:
    return bool(r.get("cptp_flip_strong_v1", r.get("cptp_strong_v1", False)))


def _norm_pos_for_row(r: dict[str, Any], total_steps_by_sample: dict[str, int]) -> float | None:
    sid = str(r.get("sample_id", ""))
    si = _row_step_index(r)
    ts = total_steps_by_sample.get(sid)
    if ts is None or ts <= 0 or si < 0:
        return None
    return normalized_step_position(si, int(ts))


def _position_bin_name(norm: float) -> str:
    """early: [0,0.33), middle: [0.33,0.66), late: [0.66,1.0]。"""
    if norm < 0.33:
        return "early"
    if norm < 0.66:
        return "middle"
    return "late"


def compute_coverage_summary(
    bifurcation_rows: list[dict[str, Any]],
    usable_counts: dict[str, int],
    step_selection: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    全轨迹覆盖度：usable 总数、tested 占比、逐样本对比。
    当 ``strategy == all`` 时给出是否逐样本 tested==usable。
    """
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bifurcation_rows:
        sid = str(r.get("sample_id", ""))
        if sid:
            by_sample[sid].append(r)

    tested_per_sample: dict[str, int] = {sid: len(rs) for sid, rs in by_sample.items()}
    total_usable = int(sum(usable_counts.values()))
    n_tested = len(bifurcation_rows)
    ratio = (n_tested / total_usable) if total_usable > 0 else None

    strategy = None
    if step_selection and isinstance(step_selection, dict):
        strategy = step_selection.get("strategy") or (
            step_selection.get("strategies_observed", [None])[0]
            if step_selection.get("strategies_observed")
            else None
        )

    all_sids = sorted(set(usable_counts.keys()) | set(tested_per_sample.keys()))
    per_sample: list[dict[str, Any]] = []
    for sid in all_sids:
        u = int(usable_counts.get(sid, 0))
        t = int(tested_per_sample.get(sid, 0))
        pr: float | None
        if u > 0:
            pr = t / u
        else:
            pr = None
        per_sample.append(
            {
                "sample_id": sid,
                "usable_step_count": u,
                "tested_step_count": t,
                "tested_step_coverage_ratio": pr,
            }
        )

    per_sample_full_match = {
        sid: (tested_per_sample.get(sid, 0) == usable_counts.get(sid, -1))
        for sid in all_sids
    }

    usable_positive = [sid for sid in all_sids if usable_counts.get(sid, 0) > 0]
    all_match = bool(usable_positive) and all(
        per_sample_full_match.get(sid, False) for sid in usable_positive
    )

    full_trajectory_claim: dict[str, Any]
    if strategy == "all":
        full_trajectory_claim = {
            "strategy_is_all": True,
            "every_sample_tested_equals_usable": bool(all_match),
            "aggregate_tested_equals_aggregate_usable": bool(n_tested == total_usable and total_usable > 0),
            "note": "When all flags are true, tested steps equal all usable steps per sample and in aggregate.",
        }
    else:
        full_trajectory_claim = {
            "strategy_is_all": False,
            "every_sample_tested_equals_usable": None,
            "aggregate_tested_equals_aggregate_usable": None,
            "note": "Interpret as full-trajectory coverage only when step_selection.strategy is 'all'.",
        }

    return {
        "total_usable_steps_all_samples": total_usable,
        "tested_step_records": n_tested,
        "tested_step_coverage_ratio": ratio,
        "step_selection_strategy_observed": strategy,
        "per_sample": sorted(per_sample, key=lambda x: str(x["sample_id"])),
        "per_sample_tested_equals_usable": per_sample_full_match,
        "full_trajectory_coverage": full_trajectory_claim,
    }


def compute_position_bins_summary(
    bifurcation_rows: list[dict[str, Any]],
    total_steps_by_sample: dict[str, int],
) -> dict[str, Any]:
    """按归一化位置三分桶：early / middle / late。"""
    bins_order = ("early", "middle", "late")
    tested_in_bin: dict[str, int] = {b: 0 for b in bins_order}
    weak_in_bin: dict[str, int] = {b: 0 for b in bins_order}
    flip_in_bin: dict[str, int] = {b: 0 for b in bins_order}
    skipped_no_norm = 0

    for r in bifurcation_rows:
        norm = _norm_pos_for_row(r, total_steps_by_sample)
        if norm is None:
            skipped_no_norm += 1
            continue
        bname = _position_bin_name(float(norm))
        tested_in_bin[bname] += 1
        if int(r.get("bifurcation_label", 0)) == 1:
            weak_in_bin[bname] += 1
        if _flip_strong_v1(r):
            flip_in_bin[bname] += 1

    bin_rows: list[dict[str, Any]] = []
    for b in bins_order:
        t = tested_in_bin[b]
        w = weak_in_bin[b]
        f = flip_in_bin[b]
        bin_rows.append(
            {
                "bin": b,
                "norm_range": "[0, 0.33)" if b == "early" else ("[0.33, 0.66)" if b == "middle" else "[0.66, 1.0]"),
                "tested_steps_in_bin": t,
                "weak_cptp_steps_in_bin": w,
                "flip_strong_steps_in_bin": f,
                "weak_cptp_rate_in_bin": (w / t) if t > 0 else None,
                "flip_strong_rate_in_bin": (f / t) if t > 0 else None,
            }
        )

    return {
        "normalized_step_position_definition": "step_index / max(total_steps - 1, 1)",
        "bins": bin_rows,
        "skipped_rows_missing_norm_position": skipped_no_norm,
        "rate_denominator_note": "Rates use tested_steps_in_bin as denominator per bin; null if bin has zero tested steps.",
    }


def compute_step_index_exposure_summary(bifurcation_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """按绝对 step_index 聚合：每 index 被测次数与 CPTP 计数。"""
    tested: dict[int, int] = defaultdict(int)
    weak_c: dict[int, int] = defaultdict(int)
    flip_c: dict[int, int] = defaultdict(int)

    for r in bifurcation_rows:
        si = _row_step_index(r)
        if si < 0:
            continue
        tested[si] += 1
        if int(r.get("bifurcation_label", 0)) == 1:
            weak_c[si] += 1
        if _flip_strong_v1(r):
            flip_c[si] += 1

    indices = sorted(tested.keys())
    by_index: list[dict[str, Any]] = []
    for i in indices:
        t = tested[i]
        w = weak_c[i]
        f = flip_c[i]
        by_index.append(
            {
                "step_index": i,
                "tested_count": t,
                "weak_cptp_count": w,
                "flip_strong_count": f,
                "weak_cptp_rate": (w / t) if t > 0 else None,
                "flip_strong_rate": (f / t) if t > 0 else None,
            }
        )

    return {
        "tested_count_by_step_index": {str(k): tested[k] for k in indices},
        "weak_cptp_count_by_step_index": {str(k): weak_c[k] for k in indices},
        "flip_strong_count_by_step_index": {str(k): flip_c[k] for k in indices},
        "weak_cptp_rate_by_step_index": {str(x["step_index"]): x["weak_cptp_rate"] for x in by_index},
        "flip_strong_rate_by_step_index": {str(x["step_index"]): x["flip_strong_rate"] for x in by_index},
        "by_index": by_index,
        "caveat": (
            "Absolute step_index counts are comparable only across samples with similar segmentation; "
            "longer trajectories inflate late indices. Use normalized position bins for cross-length comparison."
        ),
    }


def compute_per_sample_full_summary_rows(
    bifurcation_rows: list[dict[str, Any]],
    total_steps_by_sample: dict[str, int],
    usable_counts: dict[str, int],
    main_correct_by_sample: dict[str, bool] | None,
    sample_order: list[str],
) -> list[dict[str, Any]]:
    """每样本一行：主轨迹对错、步数、usable、tested、CPTP/flip 计数、first/last CPTP。"""
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bifurcation_rows:
        sid = str(r.get("sample_id", ""))
        if sid:
            by_sample[sid].append(r)

    rows_out: list[dict[str, Any]] = []
    for sid in sample_order:
        rs = by_sample.get(sid, [])
        tested_n = len(rs)
        cptp_n = sum(1 for x in rs if int(x.get("bifurcation_label", 0)) == 1)
        flip_n = sum(1 for x in rs if _flip_strong_v1(x))

        cptp_indices: list[int] = []
        for x in rs:
            if int(x.get("bifurcation_label", 0)) == 1:
                si = _row_step_index(x)
                if si >= 0:
                    cptp_indices.append(si)
        cptp_indices_sorted = sorted(set(cptp_indices))
        first_si = cptp_indices_sorted[0] if cptp_indices_sorted else None
        last_si = cptp_indices_sorted[-1] if cptp_indices_sorted else None

        ts = int(total_steps_by_sample.get(sid, 0))
        first_norm = None
        last_norm = None
        if ts > 0 and first_si is not None:
            first_norm = normalized_step_position(int(first_si), ts)
        if ts > 0 and last_si is not None:
            last_norm = normalized_step_position(int(last_si), ts)

        mc = None
        if main_correct_by_sample is not None:
            mc = main_correct_by_sample.get(sid)

        rows_out.append(
            {
                "sample_id": sid,
                "main_path_correct": mc,
                "total_steps": ts,
                "usable_step_count": int(usable_counts.get(sid, 0)),
                "tested_step_count": tested_n,
                "cptp_count": cptp_n,
                "flip_strong_count": flip_n,
                "first_cptp_step_index": first_si,
                "first_cptp_normalized_position": first_norm,
                "last_cptp_step_index": last_si,
                "last_cptp_normalized_position": last_norm,
            }
        )
    return rows_out


def write_per_sample_coverage_csv(per_sample: list[dict[str, Any]], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not per_sample:
        p.write_text("sample_id,usable_step_count,tested_step_count,tested_step_coverage_ratio\n", encoding="utf-8")
        return
    cols = ["sample_id", "usable_step_count", "tested_step_count", "tested_step_coverage_ratio"]
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in per_sample:
            w.writerow({k: row.get(k) for k in cols})


def write_per_sample_full_summary_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "sample_id",
        "main_path_correct",
        "total_steps",
        "usable_step_count",
        "tested_step_count",
        "cptp_count",
        "flip_strong_count",
        "first_cptp_step_index",
        "first_cptp_normalized_position",
        "last_cptp_step_index",
        "last_cptp_normalized_position",
    ]
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in cols})


def _json_cell(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, (list, dict)):
        return json.dumps(x, ensure_ascii=False)
    return str(x)


def write_case_shortlists(
    bifurcation_rows: list[dict[str, Any]],
    per_sample_rows: list[dict[str, Any]],
    out_dir: str | Path,
) -> dict[str, Path]:
    """导出人工审查 shortlist CSV。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    wi = [r for r in bifurcation_rows if bool(r.get("correct_to_wrong_exists", False))]
    wi.sort(key=lambda r: (str(r.get("sample_id", "")), _row_step_index(r)))
    cols_wi = [
        "sample_id",
        "step_index",
        "original_step_text",
        "candidate_answers",
        "original_path_answer",
        "original_path_correct",
        "answer_flip_severity",
        "bifurcation_label",
        "cptp_flip_strong_v1",
    ]
    p1 = out / "cases_wrong_inducing_top.csv"
    with p1.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols_wi, extrasaction="ignore")
        w.writeheader()
        for r in wi:
            w.writerow(
                {
                    "sample_id": r.get("sample_id", ""),
                    "step_index": _row_step_index(r),
                    "original_step_text": r.get("original_step_text", ""),
                    "candidate_answers": _json_cell(r.get("candidate_answers")),
                    "original_path_answer": r.get("original_path_answer", ""),
                    "original_path_correct": r.get("original_path_correct", ""),
                    "answer_flip_severity": r.get("answer_flip_severity", ""),
                    "bifurcation_label": r.get("bifurcation_label", ""),
                    "cptp_flip_strong_v1": r.get("cptp_flip_strong_v1", r.get("cptp_strong_v1", "")),
                }
            )
    written["wrong_inducing"] = p1

    by_sample_w: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bifurcation_rows:
        if int(r.get("bifurcation_label", 0)) != 1:
            continue
        sid = str(r.get("sample_id", ""))
        if sid:
            by_sample_w[sid].append(r)

    earliest: list[dict[str, Any]] = []
    for sid, rs in sorted(by_sample_w.items(), key=lambda x: x[0]):
        rs_sorted = sorted(rs, key=lambda x: _row_step_index(x))
        earliest.append(rs_sorted[0])

    cols_e = cols_wi + ["mark_earliest_cptp_step"]
    p2 = out / "cases_earliest_cptp.csv"
    with p2.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols_e, extrasaction="ignore")
        w.writeheader()
        for r in earliest:
            w.writerow(
                {
                    "sample_id": r.get("sample_id", ""),
                    "step_index": _row_step_index(r),
                    "original_step_text": r.get("original_step_text", ""),
                    "candidate_answers": _json_cell(r.get("candidate_answers")),
                    "original_path_answer": r.get("original_path_answer", ""),
                    "original_path_correct": r.get("original_path_correct", ""),
                    "answer_flip_severity": r.get("answer_flip_severity", ""),
                    "bifurcation_label": r.get("bifurcation_label", ""),
                    "cptp_flip_strong_v1": r.get("cptp_flip_strong_v1", r.get("cptp_strong_v1", "")),
                    "mark_earliest_cptp_step": True,
                }
            )
    written["earliest_cptp"] = p2

    multi = [r for r in per_sample_rows if int(r.get("cptp_count") or 0) >= 2]
    cols_m = [
        "sample_id",
        "main_path_correct",
        "total_steps",
        "usable_step_count",
        "tested_step_count",
        "cptp_count",
        "flip_strong_count",
        "first_cptp_step_index",
        "first_cptp_normalized_position",
    ]
    p3 = out / "cases_multi_cptp_samples.csv"
    with p3.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols_m, extrasaction="ignore")
        w.writeheader()
        for r in multi:
            w.writerow({k: r.get(k) for k in cols_m})
    written["multi_cptp"] = p3

    return written
