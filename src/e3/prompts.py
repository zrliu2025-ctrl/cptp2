"""
E3 协作与续写 prompt 模板（与实验说明一致，集中维护）。
"""

from __future__ import annotations


def collaborator_user_prompt(
    *,
    question: str,
    reasoning_prefix: str,
    current_step: str,
) -> str:
    """发给协作模型（更强）的 user 内容。"""
    return (
        "You are a stronger reasoning assistant helping another model continue solving a math word problem.\n\n"
        f"Problem:\n{question}\n\n"
        f"Current reasoning prefix:\n{reasoning_prefix}\n\n"
        f"Current step under inspection:\n{current_step}\n\n"
        "Please do the following briefly and clearly:\n\n"
        "1. Judge whether the current reasoning is potentially risky or likely to go wrong.\n"
        "2. If risky, point out the main issue.\n"
        "3. Provide a better next-step suggestion that can help continue the solution correctly.\n\n"
        "Keep the response short and actionable."
    )


def main_continue_user_prompt(
    *,
    question: str,
    reasoning_prefix: str,
    assistant_feedback: str,
) -> str:
    """主模型在收到协作建议后的续写 user 内容。"""
    return (
        "You are solving the following problem step by step.\n\n"
        f"Problem:\n{question}\n\n"
        f"Reasoning so far:\n{reasoning_prefix}\n\n"
        f"External advice from a stronger assistant:\n{assistant_feedback}\n\n"
        "Please continue the reasoning from here and finish the solution. "
        "Keep the reasoning coherent. Your final non-empty line MUST be exactly "
        "`#### <answer>` (for example, `#### 42`). Do not use labels such as "
        "'Final answer' instead of this marker."
    )


def conservative_verifier_prompt(
    *,
    question: str,
    solo_response: str,
    revised_response: str,
) -> str:
    """Ask the stronger model to gate a proposed correction conservatively."""
    return (
        "You are a conservative verifier for a math reasoning system.\n\n"
        f"Problem:\n{question}\n\n"
        f"Frozen solo solution:\n{solo_response}\n\n"
        f"Proposed revised solution:\n{revised_response}\n\n"
        "Choose the revised solution only when you can identify a concrete error in the "
        "solo solution and independently verify that the revised numerical answer is correct. "
        "When uncertain, preserve the solo solution. Formatting differences are not errors.\n\n"
        "Return exactly one line: `KEEP_SOLO` or `ACCEPT_REVISED`. Do not add explanation."
    )
