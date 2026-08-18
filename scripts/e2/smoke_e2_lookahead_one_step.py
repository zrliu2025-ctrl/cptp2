#!/usr/bin/env python3
"""
单条 segmented 样本、单步 E2 lookahead 冒烟：人工可读打印 + 过程合理性检查。

打印字段（每分支）：sample_id, step_index, prefix_text, original_step_text,
candidate_text, final_answer_normalized, is_correct（另附 rollout_text 长度/预览）。

示例：
  PYTHONPATH=src python scripts/e2/smoke_e2_lookahead_one_step.py \\
    --segmented-jsonl outputs/closed_loop_smoke/20260401T074649Z/segmented_trajectories.jsonl \\
    --line 0 --step-index 2 --top-k 3 --model-id 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e2.lookahead_sampler import E2LookaheadSampler, E2LookaheadSamplerConfig  # noqa: E402
from shared.model.model_service import ModelService  # noqa: E402
from shared.perturbation.candidate_step_generator import build_assistant_prefix_before_step  # noqa: E402


def _truncate(s: str, max_chars: int) -> str:
    s = s or ""
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + f"...（共 {len(s)} 字符，已截断）"


def main() -> int:
    p = argparse.ArgumentParser(description="E2 lookahead 单样本单步冒烟（打印 + 合理性检查）")
    p.add_argument(
        "--segmented-jsonl",
        type=Path,
        default=_ROOT / "outputs/closed_loop_smoke/20260401T074649Z/segmented_trajectories.jsonl",
        help="segmented_trajectory JSONL 路径",
    )
    p.add_argument("--line", type=int, default=0, help="读取第几行（0-based）")
    p.add_argument("--step-index", type=int, default=2, help="当前步下标")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--model-id", type=int, default=1)
    p.add_argument("--rollout-max-tokens", type=int, default=1024)
    p.add_argument("--max-text-chars", type=int, default=600, help="prefix/candidate/rollout 打印最大字符数")
    args = p.parse_args()

    lines = args.segmented_jsonl.read_text(encoding="utf-8").splitlines()
    if args.line < 0 or args.line >= len(lines):
        print(f"错误: line 越界（共 {len(lines)} 行）", file=sys.stderr)
        return 1
    row = json.loads(lines[args.line])

    parsed = row.get("parsed_steps")
    if not isinstance(parsed, list) or not parsed:
        print("错误: parsed_steps 缺失或为空", file=sys.stderr)
        return 1
    si = args.step_index
    if si < 0 or si >= len(parsed):
        print(f"错误: step_index={si} 与 len(parsed_steps)={len(parsed)} 不匹配", file=sys.stderr)
        return 1

    expected_prefix = build_assistant_prefix_before_step(parsed, si)

    model = ModelService(config_path=_ROOT / "src/shared/model/models.json", model_id=args.model_id)
    sampler = E2LookaheadSampler(model)
    cfg = E2LookaheadSamplerConfig(
        top_k=args.top_k,
        rollout_to_final=True,
        rollout_max_tokens=args.rollout_max_tokens,
    )

    print("\n========== E2 lookahead 单步人工打印 ==========\n")
    try:
        out = sampler.sample_step_candidates_and_rollouts(row, si, cfg)
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1

    mc = args.max_text_chars
    sample_id = out[0].sample_id if out else str(row.get("sample_id", ""))
    step_index = out[0].step_index if out else si

    print("【样本级】")
    print(f"  sample_id:        {sample_id}")
    print(f"  step_index:       {step_index}")
    print(f"  返回分支数:      {len(out)}（期望与 top_k={args.top_k} 一致）")
    if out:
        print(f"  prefix_text:\n{_truncate(out[0].prefix_text, mc)}")
        print(f"  original_step_text:\n{_truncate(out[0].original_step_text, mc)}")
    print()

    for i, r in enumerate(out):
        print(f"【分支 {i}】")
        print(f"  sample_id:                 {r.sample_id}")
        print(f"  step_index:                {r.step_index}")
        print(f"  prefix_text:\n{_truncate(r.prefix_text, mc)}")
        print(f"  original_step_text:\n{_truncate(r.original_step_text, mc)}")
        print(f"  candidate_text:\n{_truncate(r.candidate_text, mc)}")
        print(f"  rollout_text:              len={len(r.rollout_text or '')}")
        print(f"    preview:\n{_truncate(r.rollout_text, mc)}")
        print(f"  final_answer_normalized:   {r.final_answer_normalized!r}")
        print(f"  is_correct:                {r.is_correct}")
        print()

    # --- 硬校验（prefix / 答案）---
    for i, r in enumerate(out):
        if r.prefix_text != expected_prefix:
            print(f"错误: 分支 {i} prefix 与 E1 build_assistant_prefix_before_step 不一致", file=sys.stderr)
            return 1
        if not (r.final_answer_normalized or "").strip():
            print(f"错误: 分支 {i} final_answer_normalized 为空", file=sys.stderr)
            return 1

    # --- 过程合理性（非统计指标）---
    print("========== 过程合理性（现象）==========\n")
    cands = [((r.candidate_text or "").strip()) for r in out]
    unique_c = len(set(cands))
    print(f"  candidate 去重后条数: {unique_c} / {len(out)}")
    if len(out) >= 2 and unique_c <= 1:
        print("  ⚠ 警告: 多条分支的 candidate_text 可能全同或全空，需对照 candidate_step_generator 输出", file=sys.stderr)

    empty_roll = sum(1 for r in out if not (r.rollout_text or "").strip())
    print(f"  rollout_text 为空的分支数: {empty_roll} / {len(out)}")
    if empty_roll == len(out) and len(out) > 0:
        print("  ⚠ 警告: rollout 全空，检查 rollout_generator.continue_from_prefix 与模型是否续写", file=sys.stderr)

    none_ans = sum(1 for r in out if not (r.final_answer_normalized or "").strip())
    print(f"  normalized answer 为空的分支数: {none_ans} / {len(out)}")
    if none_ans > 0:
        print("  ⚠ 警告: 存在空答案，检查 answer_extractor 与当前模型 #### / 数值格式", file=sys.stderr)

    # --- 通过标准 ---
    print("\n========== 通过标准 ==========\n")
    ok_count = 2 <= len(out) <= args.top_k
    print(f"  单步有效分支数 ∈ [2, top_k]: {len(out)} → {'OK' if ok_count else 'FAIL'}（期望 2~3 条时设 top_k=3）")
    ok_ans = all((r.final_answer_normalized or "").strip() for r in out)
    print(f"  每分支有最终答案（normalized 非空）: {'OK' if ok_ans else 'FAIL'}")
    ok_corr = all(isinstance(r.is_correct, bool) for r in out)
    print(f"  每分支有 is_correct（bool）: {'OK' if ok_corr else 'FAIL'}")

    print("\n========== 优先自查（E1 衔接）==========\n")
    print("  • candidate_step_generator: 需要 question、original_prompt（= prompt）、")
    print("    parsed_steps、current_step_index、ModelService；与主轨迹同一 user prompt。")
    print("  • rollout_generator: build_assistant_prefix_through_candidate 将主轨迹第 i 步")
    print("    替换为 candidate_text 后再 continue_from_prefix；若此处错则答案会偏。")
    print("  • answer_extractor: 依赖 #### 行或末句数值；若模型不写 ####，仍可能从末句抠数。")

    if not ok_count or not ok_ans or not ok_corr:
        print("\n整体: FAIL", file=sys.stderr)
        return 1
    if unique_c <= 1 and len(out) >= 2:
        print("\n整体: PASS（有 candidate 全同警告）")
        return 0
    if empty_roll > 0:
        print("\n整体: PASS（有 rollout 为空警告）")
        return 0
    print("\n整体: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
