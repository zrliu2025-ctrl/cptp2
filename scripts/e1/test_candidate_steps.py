#!/usr/bin/env python3
"""
对 segmented JSONL 中一条样本、指定 step 索引，调用 step 级候选生成并打印 JSON。

示例：
  PYTHONPATH=src python scripts/e1/test_candidate_steps.py \\
    --jsonl outputs/segmented_trajectories/main_test.jsonl --step-index 2 --model-id 3

  PYTHONPATH=src python scripts/e1/test_candidate_steps.py --skip-remote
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

from shared.model.model_service import ModelService  # noqa: E402
from shared.perturbation.candidate_step_generator import generate_candidate_steps_at_index  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="测试 step 级扰动候选生成")
    p.add_argument(
        "--jsonl",
        type=Path,
        default=_ROOT / "outputs" / "segmented_trajectories" / "main_test.jsonl",
        help="含 parsed_steps 的 segmented JSONL",
    )
    p.add_argument("--line-index", type=int, default=0, help="读取第几行样本（0-based）")
    p.add_argument("--step-index", type=int, default=2, help="当前扰动步下标（0-based）")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument(
        "--max-step-tokens",
        type=int,
        default=None,
        help="续写 max_tokens；默认按当前步 token_count 自动估计",
    )
    p.add_argument("--model-id", type=int, default=3)
    p.add_argument("--models-json", type=Path, default=None)
    p.add_argument(
        "--stop-newline",
        action="store_true",
        help="在首个换行处截断（易与思维链换行冲突，默认关闭）",
    )
    p.add_argument(
        "--no-strip-thinking",
        action="store_true",
        help="不剥离 ``</think>`` 前缀",
    )
    p.add_argument(
        "--no-first-line-only",
        action="store_true",
        help="不截成首行，保留模型输出的多行续写",
    )
    p.add_argument("--skip-remote", action="store_true", help="不调用模型，仅校验导入与参数")
    args = p.parse_args()

    if args.skip_remote:
        print("skip-remote: 导入与参数解析正常。", file=sys.stderr)
        return 0

    if not args.jsonl.is_file():
        print(f"文件不存在: {args.jsonl}", file=sys.stderr)
        return 1

    lines = [ln for ln in args.jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.line_index < 0 or args.line_index >= len(lines):
        print(f"line-index 越界（共 {len(lines)} 行）", file=sys.stderr)
        return 1

    row = json.loads(lines[args.line_index])
    parsed = row.get("parsed_steps") or []
    if not parsed:
        print("该行无 parsed_steps", file=sys.stderr)
        return 1

    question = row.get("question", "")
    original_prompt = row.get("prompt", "")
    if not original_prompt:
        print("该行无 prompt 字段", file=sys.stderr)
        return 1

    svc = ModelService(config_path=args.models_json, model_id=args.model_id)
    print(f"[model_id={svc.model_id}] {svc.url}", file=sys.stderr)

    out = generate_candidate_steps_at_index(
        question=question,
        original_prompt=original_prompt,
        parsed_steps=parsed,
        current_step_index=args.step_index,
        model=svc,
        top_k=args.top_k,
        max_step_tokens=args.max_step_tokens,
        stop_on_newline=args.stop_newline,
        strip_thinking=not args.no_strip_thinking,
        first_line_only=not args.no_first_line_only,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
