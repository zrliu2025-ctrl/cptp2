#!/usr/bin/env python3
"""Prepare a resumable, frozen Solo cache for a final evaluation split.

This stage intentionally performs no E2 labeling, Probe fitting, threshold
selection, or strategy evaluation.  It only snapshots the supplied dataset,
generates one Solo response per sample, segments reasoning steps, excludes
final-answer steps, and records reproducibility fingerprints.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from shared.answer_extractor import extract_predicted_answer_raw
from shared.data.math500_loader import load_math500
from shared.model.model_service import ModelService
from shared.segmentation.step_segmenter import add_parsed_steps_to_record
from v2.math500_equivalence import canonical_math500_answer, math500_answers_equal


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def trajectory_fingerprint(row: dict) -> str:
    payload = {
        "sample_id": row["sample_id"],
        "question": row["question"],
        "parsed_steps": row["parsed_steps"],
        "segment_mode": row.get("segment_mode"),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def math_prompt(question: str) -> str:
    return (
        "Solve the following mathematics problem step by step. Put each reasoning step on a separate line. "
        "The final non-empty line must be exactly `#### <answer>`. Preserve exact symbolic forms such as "
        "fractions, radicals, tuples, sets, variables, and LaTeX when appropriate; do not replace them with "
        "decimal approximations.\n\nProblem:\n" + question.strip() + "\n"
    )


def run_math_trajectory(sample: dict, service: ModelService, max_tokens: int) -> dict:
    prompt = math_prompt(str(sample["question"]))
    raw = service.generate_full_response(prompt, greedy=True, max_tokens=max_tokens)
    pred_raw = extract_predicted_answer_raw(raw)
    gold = str(sample["gold_answer_normalized"])
    return {
        "sample_id": sample["sample_id"], "question": sample["question"], "prompt": prompt,
        "raw_response": raw, "final_answer_raw": pred_raw,
        "final_answer_normalized": canonical_math500_answer(pred_raw), "gold_answer": gold,
        "is_correct": math500_answers_equal(pred_raw, gold), "dataset_name": "math500",
        "sample_metadata": sample.get("sample_metadata", {}),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--role", default="final_test")
    parser.add_argument("--dataset-split", choices=("train", "test"), default="test")
    parser.add_argument("--model-id", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-tokens-per-step", type=int, default=50)
    parser.add_argument("--wait-seconds", type=int, default=300)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    run = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    if run.exists() and not args.resume:
        raise FileExistsError(run)
    run.mkdir(parents=True, exist_ok=args.resume)
    failure_path = run / "api_or_stage_failures.jsonl"
    failure_path.touch(exist_ok=args.resume)
    dataset_out = run / "evaluation_dataset.jsonl"
    source_rows = load_math500(args.dataset, split=args.dataset_split, pilot_n=None)
    expected_ids = [str(row["sample_id"]) for row in source_rows]

    if not dataset_out.exists():
        with dataset_out.open("x", encoding="utf-8") as handle:
            for row in source_rows:
                handle.write(json.dumps(dict(row, v2_role=args.role), ensure_ascii=False) + "\n")
    dataset_rows = read_jsonl(dataset_out)
    if [str(row["sample_id"]) for row in dataset_rows] != expected_ids:
        raise ValueError("evaluation dataset sample order mismatch")

    manifest_path = run / "run_manifest.json"
    manifest = {
        "schema_version": "cptp-v2-final-solo-v1",
        "started_at_utc": now(),
        "ended_at_utc": None,
        "status": "running",
        "source_dataset": str(args.dataset.resolve()),
        "source_dataset_sha256": sha256(args.dataset),
        "evaluation_dataset": str(dataset_out.resolve()),
        "role": args.role,
        "dataset_split": args.dataset_split,
        "dataset_name": "math500",
        "n_samples": len(dataset_rows),
        "model_id": args.model_id,
        "max_tokens": args.max_tokens,
        "segmentation": {"mode": "newline", "max_tokens_per_step": args.max_tokens_per_step},
        "phases": {},
    }
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("source_dataset_sha256") != manifest["source_dataset_sha256"] or old.get("model_id") != args.model_id:
            raise ValueError("resume configuration mismatch")
        manifest = old
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    samples = dataset_rows
    loaded_ids = [str(sample["sample_id"]) for sample in samples]
    if loaded_ids != expected_ids:
        raise ValueError("loader sample set/order differs from the evaluation snapshot")
    main_path = run / "solo" / "main_trajectories.jsonl"
    completed_rows = read_jsonl(main_path)
    completed_ids = [str(row["sample_id"]) for row in completed_rows]
    if completed_ids != expected_ids[: len(completed_ids)] or len(completed_ids) != len(set(completed_ids)):
        raise ValueError("existing Solo cache is duplicated or out of order")
    service = ModelService(model_id=args.model_id)
    for sample in samples[len(completed_ids) :]:
        sid = str(sample["sample_id"])
        while True:
            try:
                append_jsonl(main_path, run_math_trajectory(sample, service, args.max_tokens))
                break
            except Exception as exc:
                append_jsonl(failure_path, {
                    "time": now(), "phase": "solo", "sample_id": sid,
                    "error": f"{type(exc).__name__}: {exc}", "retry_after_seconds": args.wait_seconds,
                })
                time.sleep(args.wait_seconds)
    manifest["phases"]["solo"] = "completed"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    segmented_path = run / "solo" / "segmented_trajectories.jsonl"
    if not segmented_path.exists():
        with segmented_path.open("x", encoding="utf-8") as handle:
            for row in read_jsonl(main_path):
                segmented = add_parsed_steps_to_record(row, max_tokens_per_step=args.max_tokens_per_step, mode="newline")
                handle.write(json.dumps(segmented, ensure_ascii=False) + "\n")

    eligible_path = run / "solo" / "eligible_trajectories.jsonl"
    fps: list[str] = []
    if not eligible_path.exists():
        with eligible_path.open("x", encoding="utf-8") as handle:
            for row in read_jsonl(segmented_path):
                clean = dict(row)
                clean["parsed_steps"] = [
                    step for step in row.get("parsed_steps", [])
                    if str(step.get("step_text", "")).strip() and "####" not in str(step.get("step_text", ""))
                ]
                if not clean["parsed_steps"]:
                    raise ValueError(f"no eligible reasoning step: {clean.get('sample_id')}")
                clean["num_original_steps"] = len(row.get("parsed_steps", []))
                clean["num_eligible_steps"] = len(clean["parsed_steps"])
                clean["trajectory_fingerprint"] = trajectory_fingerprint(clean)
                fps.append(clean["trajectory_fingerprint"])
                handle.write(json.dumps(clean, ensure_ascii=False) + "\n")
    else:
        eligible_rows = read_jsonl(eligible_path)
        if [str(row["sample_id"]) for row in eligible_rows] != expected_ids:
            raise ValueError("eligible trajectory order mismatch")
        fps = [str(row["trajectory_fingerprint"]) for row in eligible_rows]

    eligible_manifest = {
        "schema_version": "cptp-v2-eligible-trajectories-v1",
        "n_samples": len(fps),
        "all_answer_steps_excluded": all(
            "####" not in str(step.get("step_text", ""))
            for row in read_jsonl(eligible_path) for step in row["parsed_steps"]
        ),
        "sample_ids_sha256": hashlib.sha256("\n".join(expected_ids).encode()).hexdigest(),
        "trajectory_fingerprints_sha256": hashlib.sha256("\n".join(fps).encode()).hexdigest(),
    }
    (run / "solo" / "eligible_manifest.json").write_text(
        json.dumps(eligible_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest["phases"]["eligible_steps"] = "completed"
    manifest["solo_fingerprint"] = eligible_manifest["trajectory_fingerprints_sha256"]
    manifest["status"] = "completed"
    manifest["ended_at_utc"] = now()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
