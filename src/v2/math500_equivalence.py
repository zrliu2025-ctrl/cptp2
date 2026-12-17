"""Deterministic MATH-500 answer canonicalization without test-result tuning.

This follows the normalization style used by common MATH benchmark graders:
remove presentation-only LaTeX, normalize fractions/square roots, strip simple
units, and compare canonical strings or exact rational values.
"""
from __future__ import annotations

import re
from fractions import Fraction


def _fix_sqrt(s: str) -> str:
    return re.sub(r"\\sqrt(?!\{)([^\\])", r"\\sqrt{\1}", s)


def _fix_frac(s: str) -> str:
    # \frac12 -> \frac{1}{2}; deliberately only handles single-token operands.
    return re.sub(r"\\frac\s*([^\s\{])\s*([^\s\{])", r"\\frac{\1}{\2}", s)


def _unwrap_text(s: str) -> str:
    # Preserve textual answers while removing their presentation wrapper.
    while True:
        t = re.sub(r"\\(?:text|mathrm|operatorname)\{([^{}]*)\}", r"\1", s)
        if t == s:
            return s
        s = t


def canonical_math500_answer(value: str | None) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1]
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\!", "").replace("\\,", "").replace("~", "")
    s = s.replace("−", "-").replace("–", "-")
    # Benchmark convention: ignore a pure trailing unit attached to a numeric/
    # symbolic value, while preserving genuinely textual answers such as
    # ``\text{Evelyn}``.
    s = re.sub(r"(?<=[0-9}])\s*\\(?:text|mathrm)\{[^{}]*\}$", "", s)
    s = _unwrap_text(s)
    s = _fix_sqrt(_fix_frac(s))
    s = re.sub(r"\^\{?\\circ\}?", "", s)
    s = re.sub(r"\s+", "", s)
    s = s.replace(",", "")
    # Harmless trailing punctuation from model answers.
    s = s.rstrip(".。")
    # Normalize redundant outer braces, but retain tuple parentheses.
    while len(s) >= 2 and s[0] == "{" and s[-1] == "}":
        s = s[1:-1]
    return s.lower()


def _as_fraction(s: str) -> Fraction | None:
    t = s
    m = re.fullmatch(r"([+-]?\d+)/([+-]?\d+)", t)
    if m:
        try:
            return Fraction(int(m.group(1)), int(m.group(2)))
        except ZeroDivisionError:
            return None
    m = re.fullmatch(r"\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}", t)
    if m:
        try:
            return Fraction(int(m.group(1)), int(m.group(2)))
        except ZeroDivisionError:
            return None
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", t):
        try:
            return Fraction(t)
        except ValueError:
            return None
    return None


def math500_answers_equal(prediction: str | None, gold: str | None) -> bool:
    p = canonical_math500_answer(prediction)
    g = canonical_math500_answer(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    pf, gf = _as_fraction(p), _as_fraction(g)
    return pf is not None and gf is not None and pf == gf
