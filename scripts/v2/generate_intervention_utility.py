#!/usr/bin/env python3
"""Generate resumable intervention-utility labels without changing E2 labels."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from e3.collaborator import DecodeConfig, run_trigger_once_then_continue
from e3.strategies import TriggerSelection
from shared.data.gsm8k_loader import load_gsm8k
from shared.model.model_service import ModelService


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def select_steps(rows: list[dict], max_steps: int, seed: int) -> list[int]:
    """Fate positive, boundary-only, then deterministic position-stratified negatives."""
    by_i = {int(x["step_index"]): x for x in rows}
    chosen: list[int] = []
    groups = [
        [i for i, x in by_i.items() if int(x.get("fate_critical_label") or 0) == 1],
        [i for i, x in by_i.items() if int(x.get("boundary_label") or 0) == 1 and int(x.get("fate_critical_label") or 0) != 1],
    ]
    for group in groups:
        if group and len(chosen) < max_steps:
            chosen.append(min(group))
    negatives = sorted(i for i, x in by_i.items() if int(x.get("boundary_label") or 0) == 0)
    if negatives:
        rng = random.Random(seed)
        targets = [negatives[len(negatives)//2], rng.choice(negatives)]
        for i in targets:
            if i not in chosen and len(chosen) < max_steps:
                chosen.append(i)
    for i in sorted(by_i):
        if i not in chosen and len(chosen) < max_steps:
            chosen.append(i)
    return sorted(chosen)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--trajectories", type=Path, required=True)
    p.add_argument("--boundary-labels", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--main-model", type=int, default=3)
    p.add_argument("--collaborator-model", type=int, default=6)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--max-steps-per-sample", type=int, default=3)
    p.add_argument("--wait-seconds", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / "utility_trials.jsonl"
    failure_path = args.out_dir / "api_failures.jsonl"
    aggregate_path = args.out_dir / "utility_labels.jsonl"

    dataset_rows = read_jsonl(args.dataset)
    role_by_id = {str(x["sample_id"]): str(x.get("v2_role", "train")) for x in dataset_rows}
    samples = {str(x["sample_id"]): x for x in load_gsm8k(args.dataset, split="train", question_key="question")}
    trajectories = {str(x["sample_id"]): x for x in read_jsonl(args.trajectories)}
    labels_by_id: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(args.boundary_labels):
        labels_by_id[str(row["sample_id"])].append(row)
    if set(trajectories) != set(samples) or set(labels_by_id) != set(samples):
        raise ValueError("dataset/trajectory/boundary sample mismatch")

    completed = {(str(x["sample_id"]), int(x["step_index"]), int(x["repeat_index"])) for x in read_jsonl(raw_path)}
    main_svc, collab_svc = ModelService(model_id=args.main_model), ModelService(model_id=args.collaborator_model)
    cfg = DecodeConfig(temperature=0.0, max_tokens_collab=384, max_tokens_continue=1536)
    selected: dict[str, list[int]] = {}
    for sid in sorted(samples):
        selected[sid] = select_steps(labels_by_id[sid], args.max_steps_per_sample, args.seed + sum(map(ord, sid)))
        base, sample = trajectories[sid], samples[sid]
        by_step = {int(x["step_index"]): x for x in labels_by_id[sid]}
        for step in selected[sid]:
            for rep in range(args.repetitions):
                if (sid, step, rep) in completed:
                    continue
                while True:
                    trace = run_trigger_once_then_continue(
                        sample, main_svc, collab_svc, cfg, segment_mode="newline", max_tokens_per_step=50,
                        trigger=TriggerSelection(step, selected[sid], "b2_utility_trial"),
                        solo_raw_precomputed=str(base["raw_response"]), parsed_steps_precomputed=base["parsed_steps"],
                    )
                    if trace.api_error:
                        append(failure_path, {"sample_id": sid, "step_index": step, "repeat_index": rep, "error": trace.api_error})
                        time.sleep(args.wait_seconds)
                        continue
                    from e3.metrics import is_correct
                    _, final_correct = is_correct(trace.final_raw_response, sample)
                    solo_correct = bool(base["is_correct"])
                    label = by_step[step]
                    append(raw_path, {
                        "sample_id": sid, "step_index": step, "repeat_index": rep,
                        "split": role_by_id[sid],
                        "solo_correct": solo_correct, "final_correct": bool(final_correct),
                        "utility": int(bool(final_correct)) - int(solo_correct),
                        "w2r": bool(not solo_correct and final_correct), "r2w": bool(solo_correct and not final_correct),
                        "boundary_label": int(label.get("boundary_label") or 0),
                        "fate_critical_label": int(label.get("fate_critical_label") or 0),
                        "question": label.get("question", sample["question"]), "prefix_text": label.get("prefix_text", ""),
                        "original_step_text": label.get("original_step_text", ""), "num_steps": label.get("num_steps", len(base["parsed_steps"])),
                        "exit_reason": trace.exit_reason,
                        "main_tokens": trace.main_extra_prompt_tokens + trace.main_extra_completion_tokens,
                        "collaborator_tokens": sum(x.collab_prompt_tokens + x.collab_output_tokens for x in trace.collab_records),
                    })
                    break

    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in read_jsonl(raw_path):
        grouped[(str(row["sample_id"]), int(row["step_index"]))].append(row)
    with aggregate_path.open("w", encoding="utf-8") as f:
        for key in sorted(grouped):
            rows = grouped[key]; base = dict(rows[0]); n = len(rows)
            base.update({
                "n_trials": n, "p_w2r": sum(bool(x["w2r"]) for x in rows) / n,
                "p_r2w": sum(bool(x["r2w"]) for x in rows) / n,
                "expected_net_gain": sum(int(x["utility"]) for x in rows) / n,
                "utility_positive": int(sum(int(x["utility"]) for x in rows) > 0),
                "damage_positive": int(any(bool(x["r2w"]) for x in rows)),
            })
            for k in ("repeat_index", "final_correct", "utility", "w2r", "r2w", "exit_reason"):
                base.pop(k, None)
            f.write(json.dumps(base, ensure_ascii=False) + "\n")
    manifest = {"schema_version": "cptp-v2-b2-utility-v1", "samples": len(samples), "steps": len(grouped), "repetitions": args.repetitions, "max_steps_per_sample": args.max_steps_per_sample, "main_model": args.main_model, "collaborator_model": args.collaborator_model, "api_failure_records": len(read_jsonl(failure_path))}
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
