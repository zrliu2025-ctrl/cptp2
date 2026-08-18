"""
E1 主推理轨迹：单模型、greedy、逐步换行 + 末行 ``####`` 答案格式。
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from shared.data.schema import FIELD_GOLD_ANSWER_NORMALIZED, FIELD_QUESTION, FIELD_SAMPLE_ID, GSM8KSample
from shared.answer_extractor import extract_predicted_answer_raw
from shared.answer_normalizer import answers_equal, normalize_answer_for_dataset

if TYPE_CHECKING:
    from shared.model.model_service import ModelService


def build_main_trajectory_prompt(question: str) -> str:
    """
    构造主轨迹 user prompt：要求 step-by-step、每步换行、末行 ``####`` 数值。
    """
    q = (question or "").strip()
    return (
        "请用逐步推理解决下列数学题。必须遵守：\n"
        "1. 分步推理，每一步单独占一行（行首可用「步骤1」「Step 1」等形式）。\n"
        "2. 得到最终数值结论后，在最后一行仅输出一行，格式与 GSM8K 一致：#### <数值答案>\n"
        "（该行只写 #### 与答案，不要其它文字。）\n\n"
        f"题目：\n{q}\n"
    )


def generate_main_trajectory_record(
    sample: GSM8KSample,
    *,
    prompt: str,
    raw_response: str,
) -> dict[str, Any]:
    """组装 JSONL 一行所需的字段（含抽取与判分）。"""
    gold_raw = sample[FIELD_GOLD_ANSWER_NORMALIZED]
    final_raw = extract_predicted_answer_raw(raw_response)
    dn = sample.get("dataset_name")  # type: ignore[union-attr]
    final_norm = normalize_answer_for_dataset(final_raw, dn if isinstance(dn, str) else None)
    gold_norm = normalize_answer_for_dataset(gold_raw, dn if isinstance(dn, str) else None)

    row: dict[str, Any] = {
        "sample_id": sample[FIELD_SAMPLE_ID],
        "question": sample[FIELD_QUESTION],
        "prompt": prompt,
        "raw_response": raw_response,
        "final_answer_raw": final_raw,
        "final_answer_normalized": final_norm,
        "gold_answer": gold_raw,
        "is_correct": answers_equal(final_norm, gold_norm),
    }
    if isinstance(dn, str) and dn.strip():
        row["dataset_name"] = dn.strip()
    meta = sample.get("sample_metadata")  # type: ignore[union-attr]
    if isinstance(meta, dict) and meta:
        row["sample_metadata"] = meta
    return row


def run_main_trajectory_for_sample(
    sample: GSM8KSample,
    svc: "ModelService",
    *,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """对单条样本：greedy 生成完整回复并返回记录字典。"""
    prompt = build_main_trajectory_prompt(sample[FIELD_QUESTION])
    raw = svc.generate_full_response(prompt, greedy=True, max_tokens=max_tokens)
    return generate_main_trajectory_record(sample, prompt=prompt, raw_response=raw)
