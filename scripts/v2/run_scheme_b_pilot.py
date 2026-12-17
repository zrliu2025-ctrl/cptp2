#!/usr/bin/env python3
"""Resumable Scheme-B pilot: frozen Solo -> eligible steps -> labels -> independent Probe."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e1.generation.main_trajectory import run_main_trajectory_for_sample
from shared.data.gsm8k_loader import load_gsm8k
from shared.model.model_service import ModelService
from shared.segmentation.step_segmenter import add_parsed_steps_to_record


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def wait_after_failure(log: Path, phase: str, exc: BaseException, seconds: int) -> None:
    append_jsonl(log, {"time": now(), "phase": phase, "error": f"{type(exc).__name__}: {exc}", "retry_after_seconds": seconds})
    time.sleep(seconds)


def run_command_until_success(command: list[str], env: dict[str, str], log: Path, wait_seconds: int) -> None:
    while True:
        result = subprocess.run(command, cwd=_ROOT, env=env)
        if result.returncode == 0:
            return
        wait_after_failure(log, command[1] if len(command) > 1 else command[0], RuntimeError(f"exit_code={result.returncode}"), wait_seconds)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--train-n", type=int, default=160)
    parser.add_argument("--validation-n", type=int, default=40)
    parser.add_argument("--model-id", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--wait-seconds", type=int, default=300)
    args = parser.parse_args()
    run = args.run_dir if args.run_dir.is_absolute() else _ROOT / args.run_dir
    run.mkdir(parents=True, exist_ok=False)
    log = run / "api_or_stage_failures.jsonl"; log.touch(exist_ok=False)
    manifest = {
        "schema_version": "cptp-v2-scheme-b-pilot-v1", "started_at_utc": now(), "ended_at_utc": None,
        "status": "running", "run_dir": str(run.resolve()), "model_id": args.model_id,
        "top_k_label_rollouts": args.top_k, "train_n": args.train_n, "validation_n": args.validation_n,
        "feature_source": "question_prefix_step_text_only_no_label_rollout_statistics", "phases": {},
    }
    manifest_path = run / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    train_raw = read_jsonl(args.data_root / "gsm8k_train.jsonl")[: args.train_n]
    val_raw = read_jsonl(args.data_root / "gsm8k_validation.jsonl")[: args.validation_n]
    pilot = [dict(x, v2_role="train") for x in train_raw] + [dict(x, v2_role="validation") for x in val_raw]
    pilot_path = run / "pilot_dataset.jsonl"
    with pilot_path.open("x", encoding="utf-8") as handle:
        for row in pilot: handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest["phases"]["data"] = "completed"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    samples = load_gsm8k(pilot_path, split="train", pilot_n=None, question_key="question")
    role_by_id = {str(row["sample_id"]): str(row["v2_role"]) for row in pilot}
    main_path = run / "solo" / "main_trajectories.jsonl"
    completed = {str(x["sample_id"]) for x in read_jsonl(main_path)}
    service = ModelService(model_id=args.model_id)
    for sample in samples:
        sid = str(sample["sample_id"])
        if sid in completed:
            continue
        while True:
            try:
                row = run_main_trajectory_for_sample(sample, service, max_tokens=2048)
                append_jsonl(main_path, row)
                break
            except Exception as exc:
                wait_after_failure(log, f"solo:{sid}", exc, args.wait_seconds)
    manifest["phases"]["solo"] = "completed"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    segmented_path = run / "solo" / "segmented_trajectories.jsonl"
    with segmented_path.open("x", encoding="utf-8") as handle:
        for row in read_jsonl(main_path):
            handle.write(json.dumps(add_parsed_steps_to_record(row, max_tokens_per_step=50, mode="newline"), ensure_ascii=False) + "\n")
    eligible_path = run / "solo" / "eligible_trajectories.jsonl"
    eligible_manifest = run / "solo" / "eligible_manifest.json"
    env = dict(os.environ); env["PYTHONPATH"] = str(_SRC)
    run_command_until_success([
        str(_ROOT / ".venv/bin/python"), "scripts/v2/prepare_eligible_trajectories.py",
        "--input", str(segmented_path), "--output", str(eligible_path), "--manifest", str(eligible_manifest),
    ], env, log, args.wait_seconds)
    manifest["phases"]["eligible_steps"] = "completed"

    labels_path = run / "e2" / "boundary_labels.jsonl"
    config = {
        "experiment": {"id": "E2_V2", "name": "scheme_b_pilot", "seed": 0},
        "paths": {"data_dir": "data", "outputs_dir": "outputs", "results_dir": "results", "logs_dir": "logs"},
        "labeling": {
            "segmented_jsonl": str(eligible_path.resolve()), "out_jsonl": str(labels_path.resolve()),
            "max_samples": len(samples), "max_steps_per_sample": None, "top_k": args.top_k,
            "model_id": args.model_id, "rollout_max_tokens": 2048, "rollout_greedy": False,
            "rollout_temperature": 1.0, "filter_fallback_when_empty": True, "filter_fallback_cap": None,
        },
    }
    config_path = run / "e2" / "labeling_config.json"; config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    run_command_until_success([
        str(_ROOT / ".venv/bin/python"), "scripts/e2/run_e2_boundary_labeling.py", "--config", str(config_path),
        "--resume", "--top-k", str(args.top_k), "--max-chat-retries", "2",
    ], env, log, args.wait_seconds)
    manifest["phases"]["labels"] = "completed"

    resplit_path = run / "e2" / "probe_resplit.jsonl"
    labels = read_jsonl(labels_path)
    with resplit_path.open("x", encoding="utf-8") as handle:
        for row in labels:
            sid = str(row["sample_id"])
            role = role_by_id[sid]
            handle.write(json.dumps({"sample_id": sid, "step_index": row["step_index"], "split": "train" if role == "train" else "test"}) + "\n")
    probe_dir = run / "e2" / "independent_probe"
    run_command_until_success([
        str(_ROOT / ".venv/bin/python"), "scripts/v2/train_independent_probe.py", "--labels", str(labels_path),
        "--resplit", str(resplit_path), "--out-dir", str(probe_dir), "--task", "fate_critical_label", "--exclude-final-answer",
    ], env, log, args.wait_seconds)
    manifest["phases"]["independent_probe"] = "completed"
    manifest["status"] = "completed"; manifest["ended_at_utc"] = now()
    manifest["solo_fingerprint"] = json.loads(eligible_manifest.read_text(encoding="utf-8"))["trajectory_fingerprints_sha256"]
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
