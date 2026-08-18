"""
根据同一步上多条 candidate rollout 的 ``final_answer_normalized`` 判定是否发生答案分叉（CPTP 第一版）。

与 E2 ``boundary_label`` 的口径差异见仓库 ``docs/e1_e2_label_protocol.md``。

规则
----
- 收集该步所有候选的最终规范化答案；
- **全部相同**（去重后个数 ≤ 1）→ ``bifurcation_label = 0``；
- **存在两种及以上不同答案** → ``bifurcation_label = 1``。

空串参与去重；候选答案与 gold 会按主轨迹行的 ``dataset_name`` 调用 ``normalize_answer_for_dataset``（GSM8K 数值 / MATH-500 字符串口径）。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from shared.answer_normalizer import answers_equal, normalize_answer_for_dataset
from shared.perturbation.candidate_step_generator import build_assistant_prefix_before_step


def distinct_normalized_answers(answers: list[str]) -> tuple[int, list[str]]:
    """
    返回 ``(num_distinct, sorted_distinct_list)``，按字典序排序便于 JSON 稳定。
    """
    cleaned = [str(a).strip() for a in answers]
    distinct = sorted(set(cleaned))
    return len(distinct), distinct


def bifurcation_label_from_distinct_count(num_distinct: int) -> int:
    """第一版：0 = 无分叉，1 = 存在 ≥2 种不同答案。"""
    return 0 if num_distinct <= 1 else 1


def build_label_row_from_rollout_dict(
    rollout: dict[str, Any],
    *,
    main_trajectory_row: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    由单条 rollout 文件 JSON（``collect_rollouts_for_step`` 写出形态）构造标注行。

    ``main_trajectory_row`` 为该 ``sample_id`` 在主轨迹 JSONL 中的对象，用于
    ``original_path_answer`` / ``gold_answer`` / ``original_path_correct``。
    """
    sample_id = str(rollout.get("sample_id", ""))
    step_id = int(rollout.get("step_id", -1))
    step_index = int(rollout.get("step_index", -1))
    parsed = rollout.get("parsed_steps") or []

    if 0 <= step_index < len(parsed):
        original_step_text = str(parsed[step_index].get("step_text", ""))
    else:
        original_step_text = ""

    assistant_prefix_before_step = ""
    prefix_fingerprint_sha256_16 = ""
    if parsed:
        assistant_prefix_before_step = build_assistant_prefix_before_step(parsed, step_index)
        prefix_fingerprint_sha256_16 = hashlib.sha256(
            assistant_prefix_before_step.encode("utf-8")
        ).hexdigest()[:16]

    cands = rollout.get("candidate_rollouts") or []
    candidate_step_texts = [str(c.get("candidate_text", "")) for c in cands]
    raw_answers = [str(c.get("final_answer_normalized", "")).strip() for c in cands]
    dn = None
    if main_trajectory_row and isinstance(main_trajectory_row.get("dataset_name"), str):
        dn = str(main_trajectory_row.get("dataset_name")).strip() or None
    # 与训练侧一致：对候选答案再做一次规范化（GSM8K 数值等价类 / MATH-500 字符串口径）
    candidate_answers = [normalize_answer_for_dataset(a, dn) if a else "" for a in raw_answers]
    candidate_correctness_list = [bool(c.get("is_correct_against_gold", False)) for c in cands]

    num_distinct, distinct_set = distinct_normalized_answers(candidate_answers)
    bif = bifurcation_label_from_distinct_count(num_distinct)

    gold = ""
    original_path_answer = ""
    original_path_correct = False

    if main_trajectory_row:
        gold = str(
            main_trajectory_row.get("gold_answer")
            or main_trajectory_row.get("gold_answer_normalized")
            or ""
        ).strip()
        original_path_answer = str(
            main_trajectory_row.get("final_answer_normalized")
            or main_trajectory_row.get("final_answer_raw")
            or ""
        ).strip()
        gn = normalize_answer_for_dataset(gold, dn)
        pn = normalize_answer_for_dataset(original_path_answer, dn)
        original_path_correct = answers_equal(pn, gn)

    # ---------------------------------------------------------------------
    # 命运翻转指标（step-level 派生字段）
    # ---------------------------------------------------------------------
    op_ans = normalize_answer_for_dataset(original_path_answer, dn) if original_path_answer else ""
    deviation_from_original_path = any(
        (a.strip() != "" and a != op_ans) for a in candidate_answers
    ) if op_ans else False

    correct_to_wrong_exists = False
    wrong_to_correct_exists = False
    if original_path_correct:
        correct_to_wrong_exists = any((not x) for x in candidate_correctness_list)
    else:
        wrong_to_correct_exists = any(bool(x) for x in candidate_correctness_list)

    if correct_to_wrong_exists and wrong_to_correct_exists:
        answer_flip_severity = "both_directions_possible"
    elif correct_to_wrong_exists:
        answer_flip_severity = "correct_to_wrong"
    elif wrong_to_correct_exists:
        answer_flip_severity = "wrong_to_correct"
    else:
        answer_flip_severity = "no_flip"

    # flip-strong v1 定义（冻结）：weak + deviation + 至少存在一个方向的 flip
    # 注意：这不是 docs/e1_protocol.md 中的「协议 strong」概念；仅用于 flip 指标聚合。
    cptp_flip_strong_v1 = (
        bool(int(bif) == 1)
        and bool(deviation_from_original_path)
        and bool(correct_to_wrong_exists or wrong_to_correct_exists)
    )

    # ---------------------------------------------------------------------
    # step 选择策略元信息（来自闭环驱动脚本；用于报告标注与可复现）
    # ---------------------------------------------------------------------
    step_selection_strategy = rollout.get("step_selection_strategy")
    step_selection_params = rollout.get("step_selection_params")

    return {
        "sample_id": sample_id,
        "step_id": step_id,
        "step_index": step_index,
        "assistant_prefix_before_step": assistant_prefix_before_step,
        "prefix_fingerprint_sha256_16": prefix_fingerprint_sha256_16,
        "original_step_text": original_step_text,
        "candidate_step_texts": candidate_step_texts,
        "candidate_answers": candidate_answers,
        "candidate_correctness_list": candidate_correctness_list,
        "num_distinct_answers": num_distinct,
        "distinct_answer_set": distinct_set,
        "bifurcation_label": bif,
        "original_path_answer": normalize_answer_for_dataset(original_path_answer, dn) if original_path_answer else "",
        "gold_answer": normalize_answer_for_dataset(gold, dn) if gold else "",
        "original_path_correct": original_path_correct,
        "deviation_from_original_path": deviation_from_original_path,
        "correct_to_wrong_exists": correct_to_wrong_exists,
        "wrong_to_correct_exists": wrong_to_correct_exists,
        "answer_flip_severity": answer_flip_severity,
        # 新字段：更明确的命名（推荐使用）
        "cptp_flip_strong_v1": cptp_flip_strong_v1,
        # 兼容旧字段：保留一轮（deprecated）
        "cptp_strong_v1": cptp_flip_strong_v1,
        "cptp_strong_v1_deprecated": True,
        "step_selection_strategy": step_selection_strategy,
        "step_selection_params": step_selection_params,
    }


def load_main_trajectory_index(path: str | Path) -> dict[str, dict[str, Any]]:
    """按 ``sample_id`` 索引主轨迹 JSONL 的每一行。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"主轨迹文件不存在: {p.resolve()}")
    out: dict[str, dict[str, Any]] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        sid = str(row.get("sample_id", ""))
        if sid:
            out[sid] = row
    return out


def iter_rollout_json_files(rollouts_dir: str | Path) -> list[Path]:
    """递归列出 ``step_*.json``，按路径排序。"""
    root = Path(rollouts_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"不是目录: {root.resolve()}")
    files = sorted(root.rglob("step_*.json"))
    return [f for f in files if f.is_file()]


def build_all_labels(
    rollouts_dir: str | Path,
    main_trajectory_jsonl: str | Path,
) -> list[dict[str, Any]]:
    """遍历 rollouts 下所有 step JSON，生成标注行列表。"""
    idx = load_main_trajectory_index(main_trajectory_jsonl)
    rows: list[dict[str, Any]] = []
    for fp in iter_rollout_json_files(rollouts_dir):
        rollout = json.loads(fp.read_text(encoding="utf-8"))
        sid = str(rollout.get("sample_id", ""))
        main_row = idx.get(sid)
        rows.append(build_label_row_from_rollout_dict(rollout, main_trajectory_row=main_row))
    return rows
