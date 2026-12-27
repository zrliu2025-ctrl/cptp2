#!/usr/bin/env python3
"""Run budget-constrained E3 collaboration strategies on MATH-500."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev

import joblib
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e3.collaborator import (
    DecodeConfig,
    run_full_collaborative,
    run_guarded_trigger_once_then_continue,
    run_trigger_once_then_continue,
)
from e3.metrics import flip_type_for
from e3.strategies import TriggerSelection
from shared.answer_extractor import extract_predicted_answer_raw
from shared.model.model_service import ModelService
from v2.features import feature_vector
from v2.math500_equivalence import canonical_math500_answer, math500_answers_equal


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def strict_marker(text: str) -> bool:
    if "####" not in text:
        return False
    return bool(text.rsplit("####", 1)[1].strip())


def char_entropy(text: str) -> float:
    counts = Counter(text or ""); n = sum(counts.values())
    return -sum((v / n) * math.log(v / n) for v in counts.values()) if n else 0.0


def step_feature_row(base: dict, index: int) -> dict:
    steps = base["parsed_steps"]
    return {
        "question": base["question"], "prefix_text": "\n".join(str(x["step_text"]) for x in steps[:index]),
        "original_step_text": str(steps[index]["step_text"]), "step_index": index, "num_steps": len(steps),
    }


def summarize(strategy: str, rows: list[dict], seed: int | None = None) -> dict:
    n = len(rows); solo = sum(x["solo_correct"] for x in rows); final = sum(x["final_correct"] for x in rows)
    w2r = sum(x["flip_type"] == "wrong_to_right" for x in rows); r2w = sum(x["flip_type"] == "right_to_wrong" for x in rows)
    calls = sum(x["actual_collaboration_count"] for x in rows)
    triggered = sum(x["triggered"] for x in rows)
    normal = sum(x["exit_reason"] == "answer_detected" for x in rows)
    limit = sum(x["exit_reason"] in ("max_steps", "max_tokens") for x in rows)
    marker = sum(x["parseable_final_answer"] for x in rows)
    aligned = [x for x in rows if x["triggered"] and x.get("label_at_trigger_available")]
    return {
        "strategy": strategy, "seed": seed, "num_samples": n, "accuracy": final / n,
        "solo_accuracy": solo / n, "accuracy_delta": (final - solo) / n,
        "w2r": w2r, "r2w": r2w, "net": w2r - r2w,
        "repair_rate": w2r / (n - solo) if n > solo else None, "damage_rate": r2w / solo if solo else None,
        "triggered_samples": triggered, "trigger_rate": triggered / n, "actual_collaboration_count": calls,
        "parseable_rate": marker / n, "normal_end_rate": normal / n, "limit_exit_rate": limit / n,
        "boundary_hit_rate": sum(x.get("boundary_label_at_trigger") == 1 for x in aligned) / len(aligned) if aligned else None,
        "fate_hit_rate": sum(x.get("fate_critical_label_at_trigger") == 1 for x in aligned) / len(aligned) if aligned else None,
        "main_tokens": sum(x["main_prompt_tokens"] + x["main_completion_tokens"] for x in rows),
        "collaborator_tokens": sum(x["collaborator_prompt_tokens"] + x["collaborator_completion_tokens"] for x in rows),
        "api_errors": sum(bool(x.get("api_error")) for x in rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--utility-probe", type=Path)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--role", default="validation")
    parser.add_argument("--dataset-split", choices=("train", "test"), default="train")
    parser.add_argument("--budget-rate", type=float, default=0.10)
    parser.add_argument("--random-seeds", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19")
    parser.add_argument("--main-model", type=int, default=3)
    parser.add_argument("--collaborator-model", type=int, default=6)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)

    raw_dataset = read_jsonl(args.dataset)
    wanted_ids = {str(x["sample_id"]) for x in raw_dataset if str(x.get("v2_role")) == args.role}
    samples = {str(x["sample_id"]): x for x in raw_dataset if str(x["sample_id"]) in wanted_ids}
    trajectories = {str(x["sample_id"]): x for x in read_jsonl(args.trajectories) if str(x["sample_id"]) in wanted_ids}
    ids = [str(x["sample_id"]) for x in raw_dataset if str(x.get("v2_role")) == args.role]
    if set(ids) != set(samples) or set(ids) != set(trajectories):
        raise ValueError("dataset/trajectory sample mismatch")
    labels = read_jsonl(args.labels) if args.labels else []
    label_map = {(str(x["sample_id"]), int(x["step_index"])): x for x in labels}
    probe_obj = joblib.load(args.probe); pipeline = probe_obj["pipeline"]
    main_svc, collab_svc = ModelService(model_id=args.main_model), ModelService(model_id=args.collaborator_model)
    decode = DecodeConfig(temperature=0.0, max_tokens_main=2048, max_tokens_collab=512, max_tokens_continue=1536, max_full_steps=32, max_full_total_tokens=4096)
    budget_n = max(1, math.ceil(len(ids) * args.budget_rate))

    utility_obj = joblib.load(args.utility_probe) if args.utility_probe else None
    risk = {}; entropy = {}; utility = {}
    for sid in ids:
        base = trajectories[sid]; scores = []
        for i in range(len(base["parsed_steps"])):
            probability = pipeline.predict_proba(np.asarray(feature_vector(step_feature_row(base, i)), dtype=float).reshape(1, -1))
            classes = list(pipeline.named_steps["clf"].classes_); scores.append(float(probability[0, classes.index(1)]))
        risk[sid] = (max(scores), int(np.argmax(scores)))
        if utility_obj:
            gain_model, damage_model = utility_obj["gain_pipeline"], utility_obj["damage_pipeline"]
            lam = float(utility_obj.get("lambda_damage", 1.0)); utility_scores = []
            for i in range(len(base["parsed_steps"])):
                x = np.asarray(feature_vector(step_feature_row(base, i)), dtype=float).reshape(1, -1)
                pg = float(gain_model.predict_proba(x)[0, list(gain_model.named_steps["clf"].classes_).index(1)])
                pd = float(damage_model.predict_proba(x)[0, list(damage_model.named_steps["clf"].classes_).index(1)])
                utility_scores.append(scores[i] * (pg - lam * pd))
            utility[sid] = (max(utility_scores), int(np.argmax(utility_scores)))
        ent = [char_entropy(str(x["step_text"])) for x in base["parsed_steps"]]
        entropy[sid] = (max(ent), int(np.argmax(ent)))
    risk_selected = set(sorted(ids, key=lambda x: (-risk[x][0], x))[:budget_n])
    entropy_selected = set(sorted(ids, key=lambda x: (-entropy[x][0], x))[:budget_n])
    utility_selected = set(sorted(ids, key=lambda x: (-utility[x][0], x))[:budget_n]) if utility else set()

    seeds = [int(x) for x in args.random_seeds.split(",") if x.strip()]
    variants = [("solo", None, set(), {})]
    variants += [("risk_budget", None, risk_selected, {sid: risk[sid][1] for sid in risk_selected})]
    if utility:
        variants += [("utility_aware_budget", None, utility_selected, {sid: utility[sid][1] for sid in utility_selected})]
    variants += [("risk_guarded_budget", None, risk_selected, {sid: risk[sid][1] for sid in risk_selected})]
    variants += [("entropy_budget", None, entropy_selected, {sid: entropy[sid][1] for sid in entropy_selected})]
    fixed_selected = set(random.Random(0).sample(ids, budget_n))
    variants += [("fixed_first_budget", None, fixed_selected, {sid: 0 for sid in fixed_selected})]
    variants += [("fixed_middle_budget", None, fixed_selected, {sid: len(trajectories[sid]["parsed_steps"]) // 2 for sid in fixed_selected})]
    oracle_steps = {}
    for sid in ids:
        positives = [i for i in range(len(trajectories[sid]["parsed_steps"])) if int((label_map.get((sid, i)) or {}).get("fate_critical_label", 0) or 0) == 1]
        if not positives:
            positives = [i for i in range(len(trajectories[sid]["parsed_steps"])) if int((label_map.get((sid, i)) or {}).get("boundary_label", 0) or 0) == 1]
        if positives: oracle_steps[sid] = min(positives)
    if labels: variants += [("label_oracle", None, set(oracle_steps), oracle_steps)]
    variants += [("full_collab", None, set(ids), {})]
    for seed in seeds:
        rng = random.Random(seed); selected = set(rng.sample(ids, budget_n)); steps = {sid: rng.randrange(len(trajectories[sid]["parsed_steps"])) for sid in selected}
        variants.append(("random_budget", seed, selected, steps))

    summaries = []
    for strategy, seed, selected, selected_steps in variants:
        dirname = f"{strategy}/seed_{seed}" if seed is not None else strategy
        out = args.out_dir / dirname; out.mkdir(parents=True, exist_ok=False)
        result_rows = []
        for sid in ids:
            base, sample = trajectories[sid], samples[sid]
            if strategy == "solo" or sid not in selected:
                final_raw, trace = str(base["raw_response"]), None
            elif strategy == "full_collab":
                trace = run_full_collaborative(sample, main_svc, collab_svc, decode, segment_mode="newline", max_tokens_per_step=50, solo_raw_precomputed=str(base["raw_response"]), parsed_steps_precomputed=base["parsed_steps"])
                final_raw = trace.final_raw_response
            else:
                step = selected_steps[sid]
                score = utility[sid][0] if strategy == "utility_aware_budget" else (risk[sid][0] if strategy.startswith("risk_") else None)
                trigger = TriggerSelection(step, list(range(len(base["parsed_steps"]))), strategy, score)
                run_once = run_guarded_trigger_once_then_continue if strategy == "risk_guarded_budget" else run_trigger_once_then_continue
                trace = run_once(sample, main_svc, collab_svc, decode, segment_mode="newline", max_tokens_per_step=50, trigger=trigger, solo_raw_precomputed=str(base["raw_response"]), parsed_steps_precomputed=base["parsed_steps"])
                final_raw = trace.final_raw_response
            marker = strict_marker(final_raw)
            fallback_pred = extract_predicted_answer_raw(final_raw)
            fallback_correct = math500_answers_equal(fallback_pred, str(sample["gold_answer_normalized"]))
            correct = bool(marker and fallback_correct)
            solo_correct = bool(base["is_correct"]); step = selected_steps.get(sid)
            label = label_map.get((sid, step)) if step is not None else None
            records = trace.collab_records if trace else []
            result_rows.append({
                "sample_id": sid, "strategy": strategy, "seed": seed, "solo_correct": solo_correct,
                "final_correct": correct, "final_pred": fallback_pred if marker else "", "fallback_pred": fallback_pred,
                "flip_type": flip_type_for(solo_correct, correct), "triggered": bool(records), "selected_step": step,
                "risk_score": risk[sid][0], "actual_collaboration_count": len(records),
                "exit_reason": trace.exit_reason if trace else "frozen_solo", "parseable_final_answer": marker,
                "boundary_label_at_trigger": int(label["boundary_label"]) if label else None,
                "fate_critical_label_at_trigger": int(label["fate_critical_label"]) if label else None,
                "label_at_trigger_available": label is not None,
                "main_prompt_tokens": trace.main_extra_prompt_tokens if trace else 0,
                "main_completion_tokens": trace.main_extra_completion_tokens if trace else 0,
                "collaborator_prompt_tokens": sum(x.collab_prompt_tokens for x in records),
                "collaborator_completion_tokens": sum(x.collab_output_tokens for x in records),
                "api_error": trace.api_error if trace else None, "final_raw_response": final_raw,
            })
        with (out / "per_sample.jsonl").open("x", encoding="utf-8") as handle:
            for row in result_rows: handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary = summarize(strategy, result_rows, seed); summaries.append(summary)
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = list(summaries[0])
    with (args.out_dir / "overall_comparison.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(summaries)
    random_acc = [x["accuracy"] for x in summaries if x["strategy"] == "random_budget"]
    manifest = {
        "schema_version": "cptp-v2-budgeted-e3-math500-v1", "dataset": str(args.dataset.resolve()),
        "dataset_name": "math500", "dataset_split": args.dataset_split, "role": args.role,
        "trajectory_fingerprint_set_sha256": hashlib.sha256("\n".join(trajectories[sid]["trajectory_fingerprint"] for sid in ids).encode()).hexdigest(),
        "n_samples": len(ids), "budget_rate": args.budget_rate, "budget_n": budget_n,
        "random_seeds": seeds, "random_accuracy_mean": mean(random_acc), "random_accuracy_std": pstdev(random_acc),
        "risk_selected_sample_ids": sorted(risk_selected), "all_api_errors": sum(x["api_errors"] for x in summaries),
        "utility_selected_sample_ids": sorted(utility_selected),
    }
    (args.out_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
