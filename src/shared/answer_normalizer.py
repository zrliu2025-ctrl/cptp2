"""
将答案字符串规范化为可比较的数值形式（GSM8K 常用场景）。

- 去首尾空白、常见货币符号与包裹符
- 去掉千分位逗号
- 简单分数 ``a/b`` 转为浮点字符串再规整
- 判等：先字符串相等，再尝试 ``float`` 近似相等
"""

from __future__ import annotations

import re

_LEAD_CUR = re.compile(r"^[\s$¥€]+")
_TRAIL_CUR = re.compile(r"[\s$¥€]+$")
# 与 answer_extractor 一致，用于从带单位片段中再抠数
_NUMBER_PATTERN = re.compile(
    r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?|\d+\s*/\s*\d+"
)


def normalize_ceval_dev_answer(s: str) -> str:
    """
    C-Eval / 单项选择题标答：抽取并规范为大写单字母（如 ``A``–``D``），便于与 ``#### A`` 抽取结果对齐。

    若无法识别字母，则退回 strip + 压缩空白后的大写首字符（若有）。
    """
    if s is None:
        return ""
    t = str(s).strip()
    if not t:
        return ""
    t = re.sub(r"\s+", " ", t)
    t = t.rstrip("。．.!！?？）)\"'")
    t = t.strip()
    m = re.match(r"^([A-Za-z])", t)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-Za-z])\b", t)
    if m2:
        return m2.group(1).upper()
    return t[:1].upper() if t else ""


def _normalize_math500_answer(s: str) -> str:
    """
    MATH-500 等符号/LaTeX 标答：不做数值抽取，仅去空白并压缩空白，避免误抠子串。
    判等仍走 ``answers_equal``（先字符串再尝试 float）。
    """
    if s is None:
        return ""
    t = str(s).strip()
    if not t:
        return ""
    t = re.sub(r"\s+", " ", t)
    return t


def normalize_answer_for_dataset(s: str, dataset_name: str | None) -> str:
    """
    按数据集选择规范化口径（主轨迹 / rollout / E2 lookahead 与 gold 对齐）。

    - ``math500``：``_normalize_math500_answer``
    - ``ceval_dev``：``normalize_ceval_dev_answer``（选择题字母）
    - 其它（含 ``None`` / GSM8K）：``normalize_numeric_answer``
    """
    if dataset_name == "math500":
        return _normalize_math500_answer(s)
    if dataset_name == "ceval_dev":
        return normalize_ceval_dev_answer(s)
    return normalize_numeric_answer(s)


def normalize_numeric_answer(s: str) -> str:
    """
    规范化用户/模型给出的答案片段，得到用于比较的标量字符串。

    空输入返回空串。
    """
    if s is None:
        return ""
    t = str(s).strip()
    if not t:
        return ""

    t = _LEAD_CUR.sub("", t)
    t = _TRAIL_CUR.sub("", t).strip()
    t = t.replace(",", "")

    # 去掉包裹括号、LaTeX 常见外壳（轻量）
    if (t.startswith("(") and t.endswith(")")) or (t.startswith("（") and t.endswith("）")):
        t = t[1:-1].strip()

    frac_m = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", t)
    if frac_m:
        try:
            a, b = float(frac_m.group(1)), float(frac_m.group(2))
            if b != 0:
                return _format_float_str(a / b)
        except ValueError:
            pass

    # 纯数字或已是小数形式
    try:
        return _format_float_str(float(t))
    except ValueError:
        m = _NUMBER_PATTERN.search(t)
        if m:
            sub = m.group(0).replace(" ", "")
            try:
                return _format_float_str(float(sub))
            except ValueError:
                frac_m = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", sub)
                if frac_m:
                    try:
                        a, b = float(frac_m.group(1)), float(frac_m.group(2))
                        if b != 0:
                            return _format_float_str(a / b)
                    except ValueError:
                        pass
        return t.strip()


def _format_float_str(x: float) -> str:
    """整数不保留 .0，否则用最短十进制表示。"""
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    s = format(x, ".12g")
    return s


def answers_equal(pred_normalized: str, gold_normalized: str) -> bool:
    """比较规范化后的预测与标答是否一致（字符串或数值近似）。"""
    p = (pred_normalized or "").strip()
    g = (gold_normalized or "").strip()
    if not p or not g:
        return False
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) < 1e-6
    except ValueError:
        return False
