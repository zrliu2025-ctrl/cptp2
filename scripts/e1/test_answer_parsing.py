#!/usr/bin/env python3
"""
手工构造字符串，回归测试：
- answer_extractor.extract_predicted_answer_raw
- answer_normalizer.normalize_numeric_answer / answers_equal

示例：
PYTHONPATH=src python scripts/e1/test_answer_parsing.py

目的：减少因答案提取/规范化导致的“假分叉”。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from shared.answer_extractor import extract_predicted_answer_raw  # noqa: E402
from shared.answer_normalizer import answers_equal, normalize_numeric_answer  # noqa: E402


def _case(name: str, response: str, expected_raw: str, expected_norm: str) -> None:
    raw = extract_predicted_answer_raw(response)
    norm = normalize_numeric_answer(raw)
    if raw != expected_raw or norm != expected_norm:
        raise AssertionError(
            "\n".join(
                [
                    f"[FAIL] {name}",
                    f"expected_raw={expected_raw!r}",
                    f"actual_raw  ={raw!r}",
                    f"expected_norm={expected_norm!r}",
                    f"actual_norm  ={norm!r}",
                    "response:",
                    response,
                ]
            )
        )


def main() -> int:
    # 1) 有 #### 42：必须优先取最后一次 #### 行后的内容（不从最后一句取数）
    _case(
        "has_hashes_simple",
        "步骤1：...\n步骤2：...\n#### 42\n",
        "42",
        "42",
    )

    # 1b) 有多个 ####：取最后一次
    _case(
        "has_hashes_multiple_take_last",
        "...\n#### 41\n（修正）\n#### 42\n",
        "42",
        "42",
    )

    # 2) 没有 ####，但最后一句有数字：取最后一句最后一个数字
    _case(
        "no_hashes_last_sentence_number",
        "推理省略。最终答案是 42。",
        "42",
        "42",
    )

    # 3) 带小数、负数、逗号数字
    _case(
        "decimal",
        "...\n最终得到 3.14159。",
        "3.14159",
        "3.14159",
    )
    _case(
        "negative",
        "...\n所以结果为 -12.5",
        "-12.5",
        "-12.5",
    )
    _case(
        "comma_number",
        "...\n答案：1,234,567",
        "1,234,567",
        "1234567",
    )

    # 4) 有多个数字，只最后一个才是答案：抽取最后一个匹配
    _case(
        "multiple_numbers_last_is_answer",
        "中间出现 10 和 20，但最后答案是 30。",
        "30",
        "30",
    )

    # 补充：最后一句无数，但最后一行有数（fallback）
    _case(
        "fallback_last_nonempty_line",
        "最后一句：因此可得。\n最终： 99",
        "99",
        "99",
    )

    # 补充：#### 后带单位/杂质，normalize 应能抠出数字
    raw = extract_predicted_answer_raw("...\n#### $1,200\n")
    if normalize_numeric_answer(raw) != "1200":
        raise AssertionError(f"[FAIL] hashes_with_currency: raw={raw!r} norm={normalize_numeric_answer(raw)!r}")

    # answers_equal：数值近似
    if not answers_equal(normalize_numeric_answer("1/2"), normalize_numeric_answer("0.5")):
        raise AssertionError("[FAIL] answers_equal_fraction_decimal")

    print("[OK] answer parsing tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

