#!/usr/bin/env python3
"""
从 candidate step 起对每条候选做 greedy 续写，汇总写入 ``outputs/rollouts/{sample_id}/step_XXXX.json``。

两种输入（二选一）：

1. **预生成候选 JSONL**（``--candidates-jsonl``）：每行一条，需含
   ``sample_id``, ``current_step_index`` 或 ``step_index``, ``question``,
   ``prompt`` 或 ``original_prompt``, ``gold_answer`` 或 ``gold_answer_normalized``,
   ``parsed_steps``, ``candidates``（含 ``candidate_id`` / ``candidate_text``）。

2. **Segmented + 在线生成候选**（``--segmented-jsonl`` + ``--inline-candidates``）：
   对每行样本、每个 ``--step-indices`` 先 ``generate_candidate_steps_at_index`` 再 rollout。

示例：
  PYTHONPATH=src python scripts/e1/run_rollout_from_candidates.py \\
    --segmented-jsonl outputs/segmented_trajectories/main_test.jsonl \\
    --inline-candidates --step-indices 2 --model-id 3

  PYTHONPATH=src python scripts/e1/run_rollout_from_candidates.py \\
    --candidates-jsonl path/to/candidates.jsonl --model-id 3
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
from shared.perturbation.rollout_generator import collect_rollouts_for_step  # noqa: E402


def _gold(row: dict) -> str:
    g = row.get("gold_answer_normalized") or row.get("gold_answer")
    return str(g).strip() if g is not None else ""


def _prompt(row: dict) -> str:
    return str(row.get("original_prompt") or row.get("prompt") or "").strip()


def _parse_step_indices(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


def _write_record(out_dir: Path, record: dict) -> Path:
    sid = record["sample_id"]
    step_id = int(record["step_id"])
    d = out_dir / sid
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"step_{step_id:04d}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> int:
    p = argparse.ArgumentParser(description="从 candidate step greedy 续写到最终答案")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--candidates-jsonl",
        type=Path,
        help="每行含 candidates + parsed_steps 等字段",
    )
    g.add_argument(
        "--segmented-jsonl",
        type=Path,
        help="含 parsed_steps 的 segmented；需配合 --inline-candidates",
    )
    p.add_argument(
        "--inline-candidates",
        action="store_true",
        help="与 --segmented-jsonl 合用：先在线生成候选再 rollout",
    )
    p.add_argument(
        "--step-indices",
        type=str,
        default="2",
        help="逗号分隔，如 2 或 1,2,3（仅 inline 模式）",
    )
    p.add_argument("--top-k", type=int, default=3, help="inline 生成候选数")
    p.add_argument("--model-id", type=int, default=3)
    p.add_argument("--models-json", type=Path, default=None)
    p.add_argument("--max-tokens", type=int, default=2048, help="续写 max_tokens")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=_ROOT / "outputs" / "rollouts",
        help="输出根目录：{out_dir}/{sample_id}/step_XXXX.json",
    )
    args = p.parse_args()

    if args.segmented_jsonl and not args.inline_candidates:
        print("使用 --segmented-jsonl 时必须加 --inline-candidates", file=sys.stderr)
        return 1

    svc = ModelService(config_path=args.models_json, model_id=args.model_id)
    print(f"[model_id={svc.model_id}] {svc.url}", file=sys.stderr)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    n_written = 0

    if args.candidates_jsonl:
        if not args.candidates_jsonl.is_file():
            print(f"文件不存在: {args.candidates_jsonl}", file=sys.stderr)
            return 1
        for line_no, line in enumerate(args.candidates_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"第 {line_no} 行 JSON 错误: {e}", file=sys.stderr)
                return 1
            sample_id = str(row.get("sample_id", ""))
            step_index = int(row.get("current_step_index", row.get("step_index", -1)))
            if step_index < 0:
                print(f"第 {line_no} 行缺少 current_step_index / step_index", file=sys.stderr)
                return 1
            parsed = row.get("parsed_steps") or []
            cands = row.get("candidates") or []
            if not parsed or not cands:
                print(f"第 {line_no} 行缺少 parsed_steps 或 candidates", file=sys.stderr)
                return 1
            gold = _gold(row)
            pr = _prompt(row)
            if not pr:
                print(f"第 {line_no} 行缺少 prompt / original_prompt", file=sys.stderr)
                return 1
            q = str(row.get("question", ""))
            rec = collect_rollouts_for_step(
                sample_id=sample_id,
                step_index=step_index,
                question=q,
                original_prompt=pr,
                gold_answer_normalized=gold,
                parsed_steps=parsed,
                candidates=cands,
                model=svc,
                max_tokens=args.max_tokens,
                step_selection_strategy="from_candidates_jsonl",
                step_selection_params=None,
                usable_step_indices=None,
                selected_step_indices=[step_index],
            )
            path = _write_record(out_dir, rec)
            print(path, file=sys.stderr)
            n_written += 1

    else:
        assert args.segmented_jsonl is not None
        if not args.segmented_jsonl.is_file():
            print(f"文件不存在: {args.segmented_jsonl}", file=sys.stderr)
            return 1
        step_indices = _parse_step_indices(args.step_indices)
        if not step_indices:
            print("step-indices 为空", file=sys.stderr)
            return 1

        for line_no, line in enumerate(args.segmented_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"第 {line_no} 行 JSON 错误: {e}", file=sys.stderr)
                return 1
            sample_id = str(row.get("sample_id", ""))
            parsed = row.get("parsed_steps") or []
            gold = _gold(row)
            pr = _prompt(row)
            q = str(row.get("question", ""))
            if not pr or not parsed:
                print(f"第 {line_no} 行缺少 prompt 或 parsed_steps", file=sys.stderr)
                return 1

            for step_index in step_indices:
                if step_index < 0 or step_index >= len(parsed):
                    print(
                        f"样本 {sample_id}: step_index {step_index} 越界（共 {len(parsed)} 步）",
                        file=sys.stderr,
                    )
                    return 1
                cand_out = generate_candidate_steps_at_index(
                    question=q,
                    original_prompt=pr,
                    parsed_steps=parsed,
                    current_step_index=step_index,
                    model=svc,
                    top_k=args.top_k,
                )
                cands = cand_out.get("candidates") or []
                if not cands:
                    print(f"样本 {sample_id} step {step_index}: 无候选", file=sys.stderr)
                    continue
                rec = collect_rollouts_for_step(
                    sample_id=sample_id,
                    step_index=step_index,
                    question=q,
                    original_prompt=pr,
                    gold_answer_normalized=gold,
                    parsed_steps=parsed,
                    candidates=cands,
                    model=svc,
                    max_tokens=args.max_tokens,
                    step_selection_strategy="explicit_indices",
                    step_selection_params={"step_indices": step_indices, "top_k": args.top_k},
                    usable_step_indices=None,
                    selected_step_indices=step_indices,
                )
                path = _write_record(out_dir, rec)
                print(path, file=sys.stderr)
                n_written += 1

    print(f"共写出 {n_written} 个文件。", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
