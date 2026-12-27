from __future__ import annotations

import re

_LEAD_CUR = re.compile(r"^[\s$¥€]+")
_TRAIL_CUR = re.compile(r"[\s$¥€]+$")
_NUMBER_PATTERN = re.compile(
    r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?|\d+\s*/\s*\d+"
)


def normalize_ceval_dev_answer(s: str) -> str:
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
    if s is None:
        return ""
    t = str(s).strip()
    if not t:
        return ""
    t = re.sub(r"\s+", " ", t)
    return t


def normalize_answer_for_dataset(s: str, dataset_name: str | None) -> str:
    if dataset_name == "math500":
        return _normalize_math500_answer(s)
    if dataset_name == "ceval_dev":
        return normalize_ceval_dev_answer(s)
    return normalize_numeric_answer(s)


def normalize_numeric_answer(s: str) -> str:
    if s is None:
        return ""
    t = str(s).strip()
    if not t:
        return ""

    t = _LEAD_CUR.sub("", t)
    t = _TRAIL_CUR.sub("", t).strip()
    t = t.replace(",", "")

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
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    s = format(x, ".12g")
    return s


def answers_equal(pred_normalized: str, gold_normalized: str) -> bool:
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
