from __future__ import annotations

import re

_SENTENCE_END_SPLIT = re.compile(r"(?<=[.!?。！？;；])\s+")

_NUMBER_PATTERN = re.compile(
    r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?|\d+\s*/\s*\d+"
)


def _extract_after_hashes(text: str) -> str | None:
    if not text or not text.strip():
        return None
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("####"):
            frag = s[4:].strip()
            return frag if frag else None
    return None


def _last_sentence(text: str) -> str:
    t = text.strip()
    if not t:
        return ""
    parts = _SENTENCE_END_SPLIT.split(t)
    parts = [p.strip() for p in parts if p.strip()]
    if parts:
        return parts[-1]
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    return lines[-1] if lines else t


def _last_number_in_segment(segment: str) -> str | None:
    if not segment:
        return None
    matches = list(_NUMBER_PATTERN.finditer(segment))
    if not matches:
        return None
    raw = matches[-1].group(0)
    return raw.replace(" ", "")


def extract_predicted_answer_raw(response: str) -> str:
    if not response or not str(response).strip():
        return ""

    h = _extract_after_hashes(response)
    if h is not None:
        return h.strip()

    sent = _last_sentence(response)
    n = _last_number_in_segment(sent)
    if n is not None:
        return n

    lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
    if lines:
        n2 = _last_number_in_segment(lines[-1])
        if n2 is not None:
            return n2

    return ""
