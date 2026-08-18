"""
将主推理轨迹 ``raw_response`` 切分为 reasoning steps（后续扰动单位）。

规则概要
--------
1. 按换行切分，strip，丢弃空行。
2. 丢弃明显无意义的极短/套话行（如 “Let me think”）。
3. 若**整行** ``approx_token_count`` 超过 ``max_tokens_per_step``，仅按**固定字窗**切分
   （保证 ``"".join(chunks) == 原行``，不误切小数 ``1.2``、不丢标点）。
4. 每个 step 带 ``line_idx``（对应丢弃空行/噪声后的行号）。超长行可对应多个 step，同 ``line_idx``。
5. ``steps_to_prefix(steps, k)``：同 ``line_idx`` 的 ``step_text`` 先 ``""`` 拼接，再按行号顺序用 ``\\n`` 连接，
   与 ``raw`` 非空行拼接结果**一致**（在取满若干 step 时，对「最后一行未完整包含」按已含 step 截断）。
"""

from __future__ import annotations

import re
from typing import Any, Literal, TypedDict

SegmentMode = Literal["newline", "newline_plus_sentence_split"]

# 无意义短句（整行匹配，已 strip）
_NOISE_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^let me think\.?!?$", re.I),
    re.compile(r"^let me think about (this|it)\.?!?$", re.I),
    re.compile(r"^thinking:?$", re.I),
    re.compile(r"^okay\.?!?$", re.I),
    re.compile(r"^ok\.?!?$", re.I),
    re.compile(r"^sure\.?!?$", re.I),
    re.compile(r"^hmm+\.?!?$", re.I),
    re.compile(r"^嗯+[，,。.!！…]*$"),
    re.compile(r"^哦+[，,。.!！…]*$"),
    re.compile(r"^好的[，,。.!！…]*$"),
    re.compile(r"^让我想想[。.！\!…]*$"),
    re.compile(r"^我来想想[。.！\!…]*$"),
    re.compile(r"^\.{2,}$"),  # ...
    re.compile(r"^-{3,}$"),  # ---
)


class ReasoningStep(TypedDict):
    step_id: int
    step_text: str
    token_count: int
    line_idx: int


def approx_token_count(text: str) -> int:
    """
    粗估 token 数（无 tiktoken 依赖）：

    - CJK 统一码块内字符各计 1
    - 其余非空片段按空白切分为「词」计数

    用于判断是否超过 ``max_tokens_per_step``，略偏大或偏小均可接受。
    """
    s = text.strip()
    if not s:
        return 0
    n_cjk = 0
    for c in s:
        o = ord(c)
        if (
            0x4E00 <= o <= 0x9FFF
            or 0x3400 <= o <= 0x4DBF
            or 0x3040 <= o <= 0x30FF
            or 0xAC00 <= o <= 0xD7AF
        ):
            n_cjk += 1
    de_cjk = re.sub(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]+", " ", s)
    n_words = len([w for w in de_cjk.split() if w])
    return max(1, n_cjk + n_words)


def _is_noise_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if len(s) <= 2 and not any(ch.isdigit() for ch in s) and s not in ("否", "是"):
        if re.fullmatch(r"[\W_]+", s):
            return True
    for pat in _NOISE_LINE_PATTERNS:
        if pat.match(s):
            return True
    return False


# 句末切分；小数 ``1.2`` 需先掩码，避免误切
_DECIMAL_TOKEN = re.compile(r"\d+\.\d+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s+")


def _mask_decimals(s: str) -> tuple[str, list[str]]:
    tokens: list[str] = []

    def repl(m: re.Match[str]) -> str:
        tokens.append(m.group(0))
        return f"__DEC_{len(tokens) - 1}__"

    return _DECIMAL_TOKEN.sub(repl, s), tokens


def _unmask(s: str, tokens: list[str]) -> str:
    out = s
    for i, t in enumerate(tokens):
        out = out.replace(f"__DEC_{i}__", t)
    return out


def _split_long_line_sentence_then_char(line: str, max_tokens: int) -> list[str]:
    """超长行：先按句号类切分，子段仍超长再字窗切分；同原行 ``line_idx`` 内用 ``""`` 拼接可还原。"""
    if approx_token_count(line) <= max_tokens:
        return [line]
    masked, dec_tokens = _mask_decimals(line)
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(masked) if p.strip()]
    parts = [_unmask(p, dec_tokens) for p in parts]
    if len(parts) <= 1:
        return _char_chunks(line, max_tokens)
    out: list[str] = []
    for p in parts:
        out.extend(_char_chunks(p, max_tokens))
    return out if out else [line]


def _char_chunks(line: str, max_tokens: int) -> list[str]:
    """超长单行按字窗切分；保证 ``"".join(chunks) == line``（无 strip 破坏边界）。"""
    if approx_token_count(line) <= max_tokens:
        return [line]
    max_chars = max(24, max_tokens * 2)
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        out.append(line[i : i + max_chars])
        i += max_chars
    return out if out else [line]


def segment_raw_response(
    raw_response: str,
    *,
    max_tokens_per_step: int = 50,
    mode: SegmentMode = "newline",
) -> list[ReasoningStep]:
    """
    将模型完整 ``raw_response`` 切分为有序 steps。

    - ``newline``：按行 + 超长行字窗切分（默认）。
    - ``newline_plus_sentence_split``：超长行先按句号类再切，再字窗；用于 pilot 粒度敏感性。
    """
    if not raw_response or not str(raw_response).strip():
        return []

    lines: list[str] = []
    for ln in raw_response.splitlines():
        t = ln.strip()
        if not t:
            continue
        if _is_noise_line(t):
            continue
        lines.append(t)

    steps: list[ReasoningStep] = []
    step_id = 0
    for line_idx, line in enumerate(lines):
        if mode == "newline_plus_sentence_split":
            chunks = _split_long_line_sentence_then_char(line, max_tokens_per_step)
        else:
            chunks = _char_chunks(line, max_tokens_per_step)
        for chunk in chunks:
            tc = approx_token_count(chunk)
            steps.append(
                {
                    "step_id": step_id,
                    "step_text": chunk,
                    "token_count": tc,
                    "line_idx": line_idx,
                }
            )
            step_id += 1
    return steps


def steps_to_prefix(steps: list[ReasoningStep] | list[dict[str, Any]], k: int | None = None) -> str:
    """
    用前 ``k`` 个 step 重建 prefix：同 ``line_idx`` 的 ``step_text`` 先 ``""`` 拼接，
    再按 ``line_idx`` 递增用 ``\\n`` 连接。

    兼容旧数据（无 ``line_idx``）：退化为每步一个 ``\\n``（旧行为）。
    """
    if k is None:
        k = len(steps)
    k = max(0, min(k, len(steps)))
    if k == 0:
        return ""
    sub = steps[:k]
    if not sub:
        return ""
    if "line_idx" not in sub[0]:
        return "\n".join(s["step_text"] for s in sub)

    lines_parts: list[str] = []
    buf: list[str] = []
    cur = int(sub[0]["line_idx"])  # type: ignore[index]
    for s in sub:
        li = int(s.get("line_idx", cur))  # type: ignore[arg-type]
        if li != cur:
            lines_parts.append("".join(buf))
            buf = []
            cur = li
        buf.append(str(s["step_text"]))
    lines_parts.append("".join(buf))
    return "\n".join(lines_parts)


def add_parsed_steps_to_record(
    record: dict[str, Any],
    *,
    max_tokens_per_step: int = 50,
    mode: SegmentMode = "newline",
) -> dict[str, Any]:
    """复制一行主轨迹记录并写入 ``parsed_steps``。"""
    out = dict(record)
    raw = out.get("raw_response")
    out["parsed_steps"] = segment_raw_response(
        raw if isinstance(raw, str) else "",
        max_tokens_per_step=max_tokens_per_step,
        mode=mode,
    )
    out["segment_mode"] = mode
    return out
