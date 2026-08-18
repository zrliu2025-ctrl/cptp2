"""
GSM8K 数据加载：支持合并 JSON（含 ``split`` 字段）或标准 JSONL，train/test 划分与 pilot 子集。

兼容常见字段：
- 英文：``question``, ``answer``, ``answer_only``
- 中文扩展（如 GSM8K_zh）：``question_zh``, ``answer_zh`` 等

``question`` 列可通过 ``question_key`` 选择使用英文题面或中文题面。

若 JSON 行中已含 ``sample_id``（形如 ``test_00123``），则 **优先使用该字段** 作为样本主键，
以便预切分 JSONL 与 E2 ``probe_dataset_resplit`` 等 ``sample_id`` 对齐；否则仍按行序生成
``{split}_{index:05d}``。

仓库随附中文版合并文件：与本模块同目录下的 ``GSM8K_zh.json``（见 ``default_gsm8k_zh_path()``）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal, TypeAlias

from shared.answer_normalizer import normalize_ceval_dev_answer
from shared.data.schema import (
    FIELD_GOLD_ANSWER_NORMALIZED,
    FIELD_GOLD_ANSWER_RAW,
    FIELD_QUESTION,
    FIELD_SAMPLE_ID,
    FIELD_SPLIT,
    GSM8KSample,
)

SplitName: TypeAlias = Literal["train", "test"]
QuestionKey: TypeAlias = Literal["question", "question_zh"]

# 随附数据集文件名（位于 ``src/data/``）
_BUNDLED_GSM8K_ZH = "GSM8K_zh.json"


def default_gsm8k_zh_path() -> Path:
    """返回仓库内随附的 ``GSM8K_zh.json`` 绝对路径（与 ``gsm8k_loader.py`` 同目录）。"""
    return Path(__file__).resolve().parent / _BUNDLED_GSM8K_ZH

# 中文数据里偶见「答案是：5」类表述（作为 #### 缺失时的兜底）
_ZH_ANSWER_TAIL_PATTERN = re.compile(r"答案是[：:]\s*([^\n。]+?)(?:[。\n]|$)")


def _extract_final_after_hashes(text: str) -> str | None:
    """取文本中最后一次独立成行的 ``####`` 后的内容（GSM8K 标准格式）。"""
    if not text or not text.strip():
        return None
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("####"):
            return s[4:].strip()
    return None


def _extract_zh_answer_tail(text: str) -> str | None:
    m = _ZH_ANSWER_TAIL_PATTERN.search(text)
    if m:
        return m.group(1).strip()
    return None


def normalize_gold_answer(
    raw_en: str,
    *,
    answer_only: str | None = None,
    raw_zh: str | None = None,
) -> str:
    """
    得到规范化数值/最终答案字符串。

    优先级：
    1. ``answer_only``（若存在且非空）
    2. 英文 ``answer`` 中最后一次 ``####`` 之后的内容
    3. 中文 ``answer_zh`` 中的 ``####`` 片段
    4. 中文 ``答案是：`` 类尾句
    """
    if answer_only is not None and str(answer_only).strip() != "":
        return str(answer_only).strip()

    for block in (raw_en, raw_zh or ""):
        got = _extract_final_after_hashes(block)
        if got:
            return got

    if raw_zh:
        zh_tail = _extract_zh_answer_tail(raw_zh)
        if zh_tail:
            return zh_tail

    return ""


def build_gold_answer_raw(record: dict[str, Any]) -> str:
    """
    原始解答文本：优先完整英文链，其次中文链（与 ``question_key`` 独立，便于保留命题原貌）。
    """
    ans = record.get("answer")
    if isinstance(ans, str) and ans.strip():
        return ans
    ans_zh = record.get("answer_zh")
    if isinstance(ans_zh, str) and ans_zh.strip():
        return ans_zh
    return ""


def _read_all_records(path: Path) -> list[dict[str, Any]]:
    """根据文件形态读取为记录列表：JSON 数组或 JSONL。"""
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    if raw_text.startswith("["):
        data = json.loads(raw_text)
        if not isinstance(data, list):
            raise ValueError(f"JSON 根类型应为数组: {path}")
        return [x for x in data if isinstance(x, dict)]

    out: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: 第 {line_no} 行 JSONL 解析失败") from e
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _filter_by_split(records: list[dict[str, Any]], split: SplitName) -> list[dict[str, Any]]:
    """
    若记录含 ``split`` 字段则按值过滤；否则认为整文件即该 split（适用于官方 train.jsonl / test.jsonl）。
    """
    if not records:
        return []
    if all("split" not in r for r in records):
        return records
    return [r for r in records if r.get("split") == split]


def _get_question_text(record: dict[str, Any], question_key: QuestionKey) -> str:
    q = record.get(question_key)
    if isinstance(q, str) and q.strip():
        return q.strip()
    # 回退：避免中文键为空时无题面
    fallback = "question_zh" if question_key == "question" else "question"
    q2 = record.get(fallback)
    if isinstance(q2, str) and q2.strip():
        return q2.strip()
    return ""


def parse_gold_fields_for_dataset(
    dataset_name: str,
    record: dict[str, Any],
    *,
    question_key: QuestionKey = "question",
) -> tuple[str, str, str]:
    """
    按 ``dataset_name`` 从**原始数据行**解析 ``(question, gold_answer_raw, gold_answer_normalized)``。

    - ``gsm8k``：沿用 ``####`` / ``answer_only`` / 中文尾句等既有逻辑
    - ``math500``：``problem`` / ``solution`` / ``answer``（短标答）
    - ``ceval_dev``：``question``（已含选项）+ 作答说明；``answer`` 为选项字母
    """
    dn = (dataset_name or "gsm8k").strip().lower()
    if dn == "math500":
        q_text = str(record.get("problem", "")).strip()
        sol = str(record.get("solution", "") or "").strip()
        ans = str(record.get("answer", "") or "").strip()
        raw_full = sol if sol else ans
        gnorm = re.sub(r"\s+", " ", ans) if ans else ""
        return q_text, raw_full, gnorm

    if dn == "ceval_dev":
        q_base = str(record.get("question", "") or "").strip()
        suffix = (
            "\n\n作答要求：请先在前面给出简要推理过程（每一步单独一行）；"
            "最后一行必须且仅能写成：#### <选项字母>（大写），例如 #### A 或 #### B，该行不要其它文字。"
        )
        q_text = (q_base + suffix) if q_base else ""
        ans = str(record.get("answer", "") or "").strip()
        expl = record.get("explaination")
        if isinstance(expl, str) and expl.strip():
            raw_full = expl.strip()
        elif ans:
            raw_full = f"标答选项：{ans}"
        else:
            raw_full = ""
        gnorm = normalize_ceval_dev_answer(ans)
        return q_text, raw_full, gnorm

    q_text = _get_question_text(record, question_key)
    raw_full = build_gold_answer_raw(record)
    ans_only = record.get("answer_only")
    ao = str(ans_only).strip() if ans_only is not None else None
    raw_zh = record.get("answer_zh") if isinstance(record.get("answer_zh"), str) else None
    norm = normalize_gold_answer(
        record.get("answer") or "",
        answer_only=ao if ao else None,
        raw_zh=raw_zh,
    )
    return q_text, raw_full, norm


def read_dataset_records(path: str | Path) -> list[dict[str, Any]]:
    """读取 ``.json`` 数组或 ``.jsonl`` 为记录列表（与 ``load_gsm8k`` / MATH-500 共用）。"""
    return _read_all_records(Path(path))


def filter_records_by_split(records: list[dict[str, Any]], split: SplitName) -> list[dict[str, Any]]:
    """按 ``split`` 过滤；无 ``split`` 字段时保留全文件。"""
    return _filter_by_split(records, split)


def record_to_sample(
    record: dict[str, Any],
    *,
    split: SplitName,
    index_in_split: int,
    question_key: QuestionKey = "question",
) -> GSM8KSample:
    """
    将原始字典转为统一 schema。

    默认 ``sample_id`` 为 ``{split}_{index_in_split:05d}``（split 内行序）。
    若 ``record`` 含合法 ``sample_id`` / ``FIELD_SAMPLE_ID``（与 ``split`` 前缀一致），则沿用之。
    """
    q_text, raw_full, norm = parse_gold_fields_for_dataset("gsm8k", record, question_key=question_key)

    raw_sid = record.get(FIELD_SAMPLE_ID) or record.get("sample_id")
    if isinstance(raw_sid, str) and raw_sid.strip():
        m = re.fullmatch(r"(?i)(train|test)_0*(\d+)", raw_sid.strip())
        if m and m.group(1).lower() == split:
            sid = f"{split}_{int(m.group(2)):05d}"
        else:
            sid = f"{split}_{index_in_split:05d}"
    else:
        sid = f"{split}_{index_in_split:05d}"
    return {
        FIELD_SAMPLE_ID: sid,
        FIELD_SPLIT: split,
        FIELD_QUESTION: q_text,
        FIELD_GOLD_ANSWER_RAW: raw_full,
        FIELD_GOLD_ANSWER_NORMALIZED: norm,
    }


def load_gsm8k(
    path: str | Path,
    *,
    split: SplitName,
    pilot_n: int | None = None,
    pilot_from_end: bool = False,
    question_key: QuestionKey = "question",
) -> list[GSM8KSample]:
    """
    从单个 GSM8K 文件加载指定 split，并可截取前 / 后 ``pilot_n`` 条作为 pilot。

    Parameters
    ----------
    path:
        ``.json``（数组）或 ``.jsonl``（每行一个对象）。
    split:
        ``train`` 或 ``test``。若记录无 ``split`` 字段，则整文件视为该 split。
    pilot_n:
        若为整数，只保留过滤后的前 N 条（``pilot_from_end=False``）或后 N 条（``True``）；
        ``None`` 表示全量。
    pilot_from_end:
        为 ``True`` 时取该 split 的**末尾** ``pilot_n`` 条；``sample_id`` 使用在完整 split 列表中的全局下标，避免与「前 N 条」id 冲突。
    question_key:
        ``question`` 使用英文题干；``question_zh`` 使用中文题干（空则回退另一种）。
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"数据文件不存在: {p.resolve()}")

    records = _read_all_records(p)
    filtered = _filter_by_split(records, split)
    n_all = len(filtered)
    base = 0
    if pilot_n is not None:
        if pilot_n < 0:
            raise ValueError("pilot_n 必须 >= 0")
        k = min(pilot_n, n_all)
        if k == 0:
            filtered = []
        elif pilot_from_end:
            filtered = filtered[-k:]
            base = n_all - k
        else:
            filtered = filtered[:k]

    return [
        record_to_sample(r, split=split, index_in_split=base + i, question_key=question_key)
        for i, r in enumerate(filtered)
    ]


def write_jsonl(samples: list[GSM8KSample], path: str | Path) -> None:
    """将样本列表写入 JSONL（UTF-8，每行一个 JSON 对象）。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
