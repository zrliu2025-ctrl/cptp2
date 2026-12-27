#!/usr/bin/env python3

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
    _case(
        "has_hashes_simple",
        "步骤1：...\n步骤2：...\n#### 42\n",
        "42",
        "42",
    )

    _case(
        "has_hashes_multiple_take_last",
        "...\n#### 41\n（修正）\n#### 42\n",
        "42",
        "42",
    )

    _case(
        "no_hashes_last_sentence_number",
        "推理省略。最终答案是 42。",
        "42",
        "42",
    )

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

    _case(
        "multiple_numbers_last_is_answer",
        "中间出现 10 和 20，但最后答案是 30。",
        "30",
        "30",
    )

    _case(
        "fallback_last_nonempty_line",
        "最后一句：因此可得。\n最终： 99",
        "99",
        "99",
    )

    raw = extract_predicted_answer_raw("...\n#### $1,200\n")
    if normalize_numeric_answer(raw) != "1200":
        raise AssertionError(f"[FAIL] hashes_with_currency: raw={raw!r} norm={normalize_numeric_answer(raw)!r}")

    if not answers_equal(normalize_numeric_answer("1/2"), normalize_numeric_answer("0.5")):
        raise AssertionError("[FAIL] answers_equal_fraction_decimal")

    print("[OK] answer parsing tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
