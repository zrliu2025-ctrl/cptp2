"""Reproducible E3 triggered-collaboration experiment runner."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Sequence

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e1.generation.main_trajectory import build_main_trajectory_prompt  # noqa: E402
from e2.probe_model import load_sklearn_probe  # noqa: E402
from shared.data.e1_dataset import load_e1_samples  # noqa: E402
from shared.model.model_service import ModelService  # noqa: E402
from shared.segmentation.step_segmenter import segment_raw_response  # noqa: E402

from e3.alignment import E2AlignmentIndex, artifacts_from_manifest  # noqa: E402
from e3.cache import SoloCache, assert_strategy_uses_cache, load_solo_cache, sha256_json, write_solo_cache  # noqa: E402
from e3.collaborator import DecodeConfig, run_full_collaborative, run_trigger_once_then_continue  # noqa: E402
from e3.discovery import load_test_sample_ids_from_resplit, parse_model_ref  # noqa: E402
from e3.metrics import flip_type_for, is_correct  # noqa: E402
from e3.strategies import (  # noqa: E402
    StrategyName, TriggerSelection, select_fixed_first_once, select_fixed_middle_once, select_heuristic_entropy_once,
    select_offline_e2_risk_once, select_oracle_middle_fallback_once, select_oracle_once,
    select_random_once,
)


def _utc(compact: bool = False) -> str:
    now = dt.datetime.now(dt.timezone.utc)
    return now.strftime("%Y%m%dT%H%M%SZ" if compact else "%Y-%m-%dT%H:%M:%SZ")


def _load_config(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        obj = yaml.safe_load(text)
    else:
        obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("E3 config root must be an object")
    return obj


def create_new_run_dir(base: Path, timestamp: str | None = None) -> Path:
    run = base / (timestamp or _utc(compact=True))
    run.mkdir(parents=True, exist_ok=False)
    return run


def _resolve(project_root: Path, value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else project_root / p


def _git_commit(project_root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project_root, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _decode(cfg: dict[str, Any]) -> DecodeConfig:
    return DecodeConfig(
        temperature=float(cfg.get("temperature", 0.0)),
        top_p=float(cfg["top_p"]) if cfg.get("top_p") is not None else None,
        max_tokens_main=int(cfg.get("max_tokens_main", 2048)),
        max_tokens_collab=int(cfg.get("max_tokens_collab", 512)),
        max_tokens_continue=int(cfg.get("max_tokens_continue", 1536)),
        greedy_main=bool(cfg.get("greedy_main", True)),
        max_full_steps=int(cfg.get("full_collab_max_steps", 32)),
        max_full_total_tokens=int(cfg.get("full_collab_max_total_tokens", 4096)),
        max_empty_generations=int(cfg.get("full_collab_max_empty_generations", 1)),
    )


def _sample_ids_hash(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _select_samples(cfg: dict[str, Any], artifacts: Any, project_root: Path) -> list[dict[str, Any]]:
    dataset_name = str(cfg.get("dataset_name", "gsm8k")).lower()
    split = str(cfg.get("data_split", "test")).lower()
    dataset_path = _resolve(project_root, str(cfg["dataset_path"]))
    all_rows = list(load_e1_samples(dataset_name, dataset_path, split=split, pilot_n=None, question_key=str(cfg.get("question_key", "question"))))
    wanted = load_test_sample_ids_from_resplit(artifacts.probe_resplit_path)
    by_id = {str(x["sample_id"]): dict(x) for x in all_rows}
    missing = [sid for sid in wanted if sid not in by_id]
    if missing:
        raise ValueError(f"dataset misses {len(missing)} E2 test sample_id(s): {missing[:10]}")
    selected = [by_id[sid] for sid in wanted]
    limit = cfg.get("max_samples")
    return selected if limit is None else selected[: int(limit)]


def _generate_solo_cache(
    cache_dir: Path, samples: list[dict[str, Any]], *, cfg: dict[str, Any], main: ModelService, decode: DecodeConfig,
    api_log: Path,
) -> SoloCache:
    seg_mode = str(cfg.get("step_segmentation_mode", "newline"))
    max_step = int(cfg.get("max_tokens_per_step", 50))
    rows: list[dict[str, Any]] = []
    for sample in samples:
        prompt = build_main_trajectory_prompt(str(sample["question"]))
        started = _utc()
        raw, error = "", None
        try:
            text, _meta = main.complete_chat(
                [{"role": "user", "content": prompt}],
                temperature=0.0 if decode.greedy_main else decode.temperature,
                max_tokens=decode.max_tokens_main, top_p=decode.top_p,
            )
            raw = text
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            with api_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": _utc(), "phase": "solo_cache", "sample_id": sample["sample_id"], "error": error}, ensure_ascii=False) + "\n")
        pred, correct = is_correct(raw, sample) if raw else ("", False)
        steps = segment_raw_response(raw, max_tokens_per_step=max_step, mode=seg_mode)
        rows.append({
            "sample_id": sample["sample_id"], "dataset_name": cfg.get("dataset_name", "gsm8k"),
            "split": cfg.get("data_split", "test"), "question": sample["question"],
            "gold_answer_normalized": sample["gold_answer_normalized"], "prompt": prompt,
            "raw_response": raw, "pred_normalized": pred, "correct": correct,
            "parsed_steps": steps, "segmentation": {"mode": seg_mode, "max_tokens_per_step": max_step},
            "model": {"name": cfg.get("main_model_name"), "id": main.model_id, "backend_model": main.model, "url": main.url},
            "decode": {"temperature": decode.temperature, "top_p": decode.top_p, "greedy": decode.greedy_main, "max_tokens": decode.max_tokens_main},
            "generated_at_utc": started, "api_error": error,
        })
    return write_solo_cache(cache_dir, rows, metadata={"created_at_utc": _utc(), "purpose": "frozen shared E3 Solo baseline"})


def _selection(
    strategy: str, row: dict[str, Any], alignments: list[Any], rng: random.Random,
    pipeline: Any, feature_names: tuple[str, ...], oracle_target: str, risk_threshold: float,
) -> TriggerSelection:
    steps = list(row["parsed_steps"])
    texts = [str(x.get("step_text", "")) for x in steps]
    if strategy == "solo":
        return TriggerSelection(None, list(range(len(steps))), "solo_no_collaboration")
    if strategy == "random_once":
        return select_random_once(len(steps), rng)
    if strategy == "fixed_middle_once":
        return select_fixed_middle_once(len(steps))
    if strategy == "fixed_first_once":
        return select_fixed_first_once(len(steps))
    if strategy == "heuristic_entropy_once":
        return select_heuristic_entropy_once(texts)
    if strategy in ("offline_e2_risk_once", "probe_top1_once"):
        return select_offline_e2_risk_once(
            alignments, pipeline=pipeline, feature_names=feature_names,
            risk_threshold=risk_threshold,
        )
    if strategy in ("oracle_once", "oracle_boundary_once"):
        return select_oracle_once(alignments, oracle_target)
    if strategy == "oracle_middle_fallback_once":
        return select_oracle_middle_fallback_once(alignments, oracle_target)
    if strategy == "full_collab":
        return TriggerSelection(None, list(range(len(steps))), "full_collaboration_state_machine")
    raise ValueError(f"unknown E3 strategy: {strategy}")


def _mcnemar_exact(w2r: int, r2w: int) -> float:
    n = w2r + r2w
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(w2r, r2w) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _oracle_category(alignments: Sequence[Any], oracle_target: str) -> str:
    def positive(a: Any) -> bool:
        row = a.boundary_row or {}
        boundary = int(row.get("boundary_label", 0) or 0) == 1
        fate = int(row.get("fate_critical_label", 0) or 0) == 1
        if oracle_target == "boundary":
            return boundary
        if oracle_target == "fate_critical":
            return fate
        return fate or boundary
    positive_any = any(positive(a) for a in alignments)
    positive_aligned = any(a.aligned and positive(a) for a in alignments)
    all_aligned = bool(alignments) and all(a.aligned for a in alignments)
    if positive_aligned:
        return "positive_aligned"
    if positive_any:
        return "positive_unaligned"
    if all_aligned:
        return "no_positive_aligned"
    return "no_positive_with_alignment_failure"


def summarize_rows(strategy: str, rows: Sequence[dict[str, Any]], *, oracle_target: str) -> dict[str, Any]:
    n = len(rows)
    final_correct = sum(bool(r["final_correct"]) for r in rows)
    solo_correct = sum(bool(r["solo_correct"]) for r in rows)
    w2r = sum(r["flip_type"] == "wrong_to_right" for r in rows)
    r2w = sum(r["flip_type"] == "right_to_wrong" for r in rows)
    solo_wrong = n - solo_correct
    triggered_solo_right = sum(bool(r["triggered"]) and bool(r["solo_correct"]) for r in rows)
    alignment_applicable = strategy not in ("solo", "full_collab")
    aligned_trigger = [r for r in rows if r["triggered"] and r["trigger_alignment_success"]] if alignment_applicable else []
    boundary_hits = sum(r.get("boundary_label_at_trigger") == 1 for r in aligned_trigger)
    fate_hits = sum(r.get("fate_critical_label_at_trigger") == 1 for r in aligned_trigger)
    label_pair_counts = {
        "both_positive": sum(r.get("boundary_label_at_trigger") == 1 and r.get("fate_critical_label_at_trigger") == 1 for r in aligned_trigger),
        "boundary_only": sum(r.get("boundary_label_at_trigger") == 1 and r.get("fate_critical_label_at_trigger") == 0 for r in aligned_trigger),
        "fate_only": sum(r.get("boundary_label_at_trigger") == 0 and r.get("fate_critical_label_at_trigger") == 1 for r in aligned_trigger),
        "neither": sum(r.get("boundary_label_at_trigger") == 0 and r.get("fate_critical_label_at_trigger") == 0 for r in aligned_trigger),
    }
    no_positive = sum(r.get("oracle_positive_available") is False for r in rows)
    mismatch = sum(not bool(r.get("all_steps_aligned")) for r in rows)
    actual_collaborations = sum(int(r.get("actual_collaboration_count", 0) or 0) for r in rows)
    actual_collab_samples = sum(int(r.get("actual_collaboration_count", 0) or 0) > 0 for r in rows)
    triggered = [r for r in rows if r["triggered"]]
    trigger_alignment_failures = sum(not bool(r.get("trigger_alignment_success")) for r in triggered) if alignment_applicable else 0
    exits: dict[str, int] = {}
    for r in rows:
        exits[r["exit_reason"]] = exits.get(r["exit_reason"], 0) + 1
    summary = {
        "strategy": strategy, "num_samples": n, "accuracy": final_correct / n if n else None,
        "solo_accuracy": solo_correct / n if n else None, "accuracy_delta": (final_correct - solo_correct) / n if n else None,
        "wrong_to_right_count": w2r, "right_to_wrong_count": r2w, "net_corrections": w2r - r2w,
        "repair_rate": w2r / solo_wrong if solo_wrong else None,
        "damage_rate": r2w / solo_correct if solo_correct else None,
        "damage_rate_among_triggered_solo_correct": r2w / triggered_solo_right if triggered_solo_right else None,
        "mcnemar_exact_pvalue": _mcnemar_exact(w2r, r2w),
        "triggered_samples": len(triggered),
        "actual_collaboration_samples": actual_collab_samples,
        "actual_collaboration_count": actual_collaborations,
        "mean_collaborations_per_sample": actual_collaborations / n if n else None,
        "aligned_trigger_samples": len(aligned_trigger),
        "aligned_trigger_ratio": (len(aligned_trigger) / n if n else None) if alignment_applicable else None,
        "trigger_alignment_rate_among_triggered": (len(aligned_trigger) / len(triggered) if triggered else None) if alignment_applicable else None,
        "trigger_alignment_failure_count": trigger_alignment_failures,
        "boundary_hit_count": boundary_hits,
        "boundary_hit_rate": boundary_hits / len(aligned_trigger) if aligned_trigger else None,
        "fate_critical_hit_count": fate_hits,
        "fate_critical_hit_rate": fate_hits / len(aligned_trigger) if aligned_trigger else None,
        "trigger_label_pair_counts": label_pair_counts,
        "samples_without_positive_label": no_positive,
        "feature_or_label_alignment_failures": mismatch,
        "feature_or_label_alignment_failure_rate": mismatch / n if n else None,
        "oracle_target": oracle_target if strategy.startswith("oracle") else None,
        "exit_reason_counts": exits,
        "normal_end_rate": exits.get("answer_detected", 0) / n if n else None,
        "limit_exit_rate": (exits.get("max_steps", 0) + exits.get("max_tokens", 0)) / n if n else None,
        "api_error_count": exits.get("api_error", 0),
        "parseable_final_answer_rate": sum(bool(r["parseable_final_answer"]) for r in rows) / n if n else None,
        "fallback_extracted_accuracy": sum(bool(r.get("fallback_extracted_correct")) for r in rows) / n if n else None,
    }
    covered = [r for r in rows if r.get("oracle_positive_available") is True]
    uncovered = [r for r in rows if r.get("oracle_positive_available") is False]
    if strategy.startswith("oracle"):
        summary["oracle_covered"] = {"n": len(covered), "accuracy": sum(bool(r["final_correct"]) for r in covered) / len(covered) if covered else None}
        summary["oracle_uncovered"] = {"n": len(uncovered), "accuracy": sum(bool(r["final_correct"]) for r in uncovered) / len(uncovered) if uncovered else None}
        categories: dict[str, dict[str, Any]] = {}
        for name in (
            "positive_aligned", "positive_unaligned", "no_positive_aligned",
            "no_positive_with_alignment_failure",
        ):
            subset = [r for r in rows if r.get("oracle_category") == name]
            categories[name] = {
                "n": len(subset),
                "accuracy": sum(bool(r["final_correct"]) for r in subset) / len(subset) if subset else None,
            }
        summary["oracle_mutually_exclusive_groups"] = categories
        summary["oracle_groups_partition_all_samples"] = sum(x["n"] for x in categories.values()) == n
    return summary


def run_one_strategy(
    *, strategy: str, seed: int, out_dir: Path, cache: SoloCache, samples_by_id: dict[str, dict[str, Any]],
    cfg: dict[str, Any], alignment: E2AlignmentIndex, pipeline: Any, feature_names: tuple[str, ...],
    main: ModelService, collab: ModelService, decode: DecodeConfig, api_log: Path,
    risk_threshold: float = 0.0,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    oracle_target = str(cfg.get("oracle_target", "fate_then_boundary"))
    results: list[dict[str, Any]] = []
    for base in cache.rows:
        sid = str(base["sample_id"])
        sample = samples_by_id[sid]
        aligns = alignment.align_all(base, dataset_name=str(cfg.get("dataset_name", "gsm8k")), segment_mode=str(cfg.get("step_segmentation_mode", "newline")))
        sel = _selection(strategy, base, aligns, rng, pipeline, feature_names, oracle_target, risk_threshold)
        if strategy == "solo":
            trace = None
            final_raw, exit_reason, parseable, api_error, collab_records, main_pt, main_ct = (
                base["raw_response"], "api_error" if base.get("api_error") else "frozen_solo",
                "####" in str(base["raw_response"]), base.get("api_error"), [], 0, 0
            )
        elif strategy == "full_collab":
            trace = run_full_collaborative(
                sample, main, collab, decode, segment_mode=str(cfg.get("step_segmentation_mode", "newline")),
                max_tokens_per_step=int(cfg.get("max_tokens_per_step", 50)),
                solo_raw_precomputed=str(base["raw_response"]), parsed_steps_precomputed=list(base["parsed_steps"]),
            )
            final_raw, exit_reason, parseable, api_error = trace.final_raw_response, trace.exit_reason, trace.parseable_final_answer, trace.api_error
            collab_records, main_pt, main_ct = trace.collab_records, trace.main_extra_prompt_tokens, trace.main_extra_completion_tokens
        else:
            trace = run_trigger_once_then_continue(
                sample, main, collab, decode, segment_mode=str(cfg.get("step_segmentation_mode", "newline")),
                max_tokens_per_step=int(cfg.get("max_tokens_per_step", 50)), trigger=sel,
                solo_raw_precomputed=str(base["raw_response"]), parsed_steps_precomputed=list(base["parsed_steps"]),
            )
            final_raw, exit_reason, parseable, api_error = trace.final_raw_response, trace.exit_reason, trace.parseable_final_answer, trace.api_error
            collab_records, main_pt, main_ct = trace.collab_records, trace.main_extra_prompt_tokens, trace.main_extra_completion_tokens
        if api_error:
            with api_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": _utc(), "phase": strategy, "sample_id": sid, "error": api_error}, ensure_ascii=False) + "\n")
        pred, fallback_correct = is_correct(final_raw, sample)
        # Official E3 accuracy is strict: a model answer without the required
        # GSM8K `####` terminator is unparseable and therefore incorrect.
        correct = bool(parseable and fallback_correct)
        selected_alignment = next((a for a in aligns if a.step_index == sel.selected_step), None)
        label = selected_alignment.boundary_row if selected_alignment and selected_alignment.aligned else None
        row = {
            "sample_id": sid, "strategy": strategy, "random_seed": seed,
            "solo_pred": base["pred_normalized"], "solo_correct": bool(base["correct"]),
            "solo_trajectory_fingerprint": base["trajectory_fingerprint"],
            "final_pred": pred if parseable else "", "fallback_extracted_pred": pred,
            "fallback_extracted_correct": fallback_correct,
            "final_correct": correct, "flip_type": flip_type_for(bool(base["correct"]), correct),
            "strategy_invoked": strategy != "solo",
            "triggered": bool(collab_records),
            "selected_step": sel.selected_step, "selection_reason": sel.selection_reason, "trigger_score": sel.trigger_score,
            "strategy_label": sel.strategy_label, "all_steps_aligned": all(a.aligned for a in aligns),
            "alignment_failure_reasons": sorted({a.reason for a in aligns if not a.aligned}),
            "trigger_alignment_success": bool(selected_alignment and selected_alignment.aligned),
            "trigger_alignment_reason": selected_alignment.reason if selected_alignment else ("no_trigger" if sel.selected_step is None else "step_not_found"),
            "boundary_label_at_trigger": int(label.get("boundary_label")) if label and label.get("boundary_label") is not None else None,
            "fate_critical_label_at_trigger": int(label.get("fate_critical_label")) if label and label.get("fate_critical_label") is not None else None,
            "oracle_positive_available": sel.oracle_positive_available,
            "oracle_category": _oracle_category(aligns, oracle_target) if strategy.startswith("oracle") else None,
            "actual_collaboration_count": len(collab_records), "exit_reason": exit_reason,
            "main_prompt_tokens": main_pt, "main_completion_tokens": main_ct,
            "collaborator_prompt_tokens": sum(x.collab_prompt_tokens for x in collab_records),
            "collaborator_completion_tokens": sum(x.collab_output_tokens for x in collab_records),
            "parseable_final_answer": parseable, "api_error": api_error,
            "final_raw_response": final_raw,
        }
        results.append(row)
    assert_strategy_uses_cache(results, cache)
    with (out_dir / "per_sample.jsonl").open("x", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarize_rows(strategy, results, oracle_target=oracle_target)
    summary.update({"random_seed": seed, "risk_threshold": risk_threshold if strategy == "offline_e2_risk_once" else None,
                    "solo_cache_fingerprint": cache.fingerprint, "status": "completed_with_api_errors" if summary["api_error_count"] else "completed"})
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _write_overall(run_dir: Path, summaries: Sequence[dict[str, Any]]) -> None:
    fields = ["strategy", "random_seed", "risk_threshold", "num_samples", "accuracy", "fallback_extracted_accuracy", "parseable_final_answer_rate", "solo_accuracy", "accuracy_delta", "wrong_to_right_count", "right_to_wrong_count", "net_corrections", "repair_rate", "damage_rate", "triggered_samples", "actual_collaboration_samples", "actual_collaboration_count", "aligned_trigger_ratio", "trigger_alignment_rate_among_triggered", "boundary_hit_rate", "fate_critical_hit_rate", "normal_end_rate", "limit_exit_rate", "api_error_count"]
    with (run_dir / "overall_comparison.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(summaries)
    lines = ["| strategy | seed | threshold | strict accuracy | fallback accuracy | parseable | solo | delta | W2R | R2W | net | actual collab samples |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        fmt = lambda x: "" if x is None else f"{float(x):.4f}"
        lines.append(f"| {s['strategy']} | {s['random_seed']} | {fmt(s.get('risk_threshold'))} | {fmt(s['accuracy'])} | {fmt(s.get('fallback_extracted_accuracy'))} | {fmt(s.get('parseable_final_answer_rate'))} | {fmt(s['solo_accuracy'])} | {fmt(s['accuracy_delta'])} | {s['wrong_to_right_count']} | {s['right_to_wrong_count']} | {s['net_corrections']} | {s.get('actual_collaboration_samples', 0)} |")
    (run_dir / "overall_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _random_aggregate(summaries: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    rows = [s for s in summaries if s["strategy"] == "random_once"]
    if not rows:
        return None
    vals = [float(s["accuracy"]) for s in rows if s.get("accuracy") is not None]
    if not vals:
        return None
    sd = pstdev(vals) if len(vals) > 1 else None
    half = 1.96 * sd / math.sqrt(len(vals)) if sd is not None else None
    return {"n_seeds": len(vals), "seeds": [s["random_seed"] for s in rows], "accuracy_mean": mean(vals), "accuracy_std": sd, "accuracy_min": min(vals), "accuracy_max": max(vals), "accuracy_ci95": [mean(vals) - half, mean(vals) + half] if half is not None else None, "ci95_available": len(vals) > 1}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E3 frozen-Solo triggered collaboration")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--strategies", default="solo,random_once,fixed_middle_once,offline_e2_risk_once,oracle_once,full_collab")
    ap.add_argument("--strategy", default=None)
    ap.add_argument("--random-seeds", default="0")
    ap.add_argument("--risk-thresholds", default=None, help="comma-separated offline E2 risk thresholds")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--solo-cache", type=Path, default=None)
    ap.add_argument("--rebuild-solo-cache", action="store_true")
    ap.add_argument("--max-samples", type=int, default=None, help="override config sample limit (smoke tests)")
    ap.add_argument("--offline-only", action="store_true", help="validate cache/alignment/manifests without model calls")
    args = ap.parse_args(argv)
    cfg_path = args.config if args.config.is_absolute() else _ROOT / args.config
    cfg = _load_config(cfg_path)
    if args.max_samples is not None:
        cfg["max_samples"] = max(0, int(args.max_samples))
    manifest_raw = str((cfg.get("e2_artifacts") or {}).get("pipeline_manifest_path") or "").strip()
    if not manifest_raw:
        raise ValueError("e2_artifacts.pipeline_manifest_path is required; latest-directory discovery is forbidden")
    artifacts = artifacts_from_manifest(_ROOT, _resolve(_ROOT, manifest_raw))
    if artifacts.dataset_name != str(cfg.get("dataset_name", "gsm8k")).lower():
        raise ValueError("E2 manifest dataset does not match E3 config")
    if artifacts.data_split != str(cfg.get("data_split", "test")).lower():
        raise ValueError("E2 manifest split does not match E3 config")
    if artifacts.segment_mode != str(cfg.get("step_segmentation_mode", "newline")):
        raise ValueError("E2 manifest segment mode does not match E3 config")
    run_base = _resolve(_ROOT, str(cfg.get("run_base_dir", "outputs/e3/runs")))
    run_dir = args.run_dir if args.run_dir and args.run_dir.is_absolute() else (_ROOT / args.run_dir if args.run_dir else None)
    run_dir = create_new_run_dir(run_base) if run_dir is None else create_new_run_dir(run_dir.parent, run_dir.name)
    started = _utc()
    (run_dir / "config_snapshot.yaml").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    api_log = run_dir / "api_failures.jsonl"
    api_log.touch(exist_ok=False)
    samples = _select_samples(cfg, artifacts, _ROOT)
    ids = [str(s["sample_id"]) for s in samples]
    models_json = _resolve(_ROOT, str(cfg.get("models_json", "src/shared/model/models.json")))
    main_svc = ModelService(models_json, parse_model_ref(str(cfg.get("main_model_name", "model-4"))))
    collab_svc = ModelService(models_json, parse_model_ref(str(cfg.get("collaborator_model_name", "model-5"))))
    decode = _decode(cfg)
    external_cache = args.solo_cache if args.solo_cache and args.solo_cache.is_absolute() else (_ROOT / args.solo_cache if args.solo_cache else None)
    local_cache = run_dir / "solo_cache"
    if external_cache and not args.rebuild_solo_cache:
        cache = load_solo_cache(external_cache, ids)
        shutil.copytree(external_cache, local_cache)
        cache = load_solo_cache(local_cache, ids)
    else:
        if args.offline_only:
            raise FileNotFoundError("--offline-only requires --solo-cache")
        cache = _generate_solo_cache(local_cache, samples, cfg=cfg, main=main_svc, decode=decode, api_log=api_log)
        if cache.sample_ids != ids:
            raise ValueError("generated Solo cache order mismatch")
    alignment = E2AlignmentIndex(artifacts)
    probe = load_sklearn_probe(artifacts.probe_model_path)
    feature_names = tuple(probe.feature_names)
    strategies = [args.strategy] if args.strategy else [x.strip() for x in args.strategies.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.random_seeds.split(",") if x.strip()]
    threshold_text = args.risk_thresholds or str(cfg.get("offline_e2_risk_thresholds", "0.0,0.01,0.1,0.5,0.9"))
    risk_thresholds = [float(x.strip()) for x in threshold_text.split(",") if x.strip()]
    manifest = {
        "schema_version": "e3-run-v1", "started_at_utc": started, "ended_at_utc": None,
        "git_commit": _git_commit(_ROOT), "run_dir": str(run_dir.resolve()),
        "dataset": {"name": cfg.get("dataset_name"), "path": str(_resolve(_ROOT, cfg["dataset_path"]).resolve()), "split": cfg.get("data_split")},
        "e2": {"pipeline_manifest": str(artifacts.manifest_path), "run_root": str(artifacts.run_root), "probe_resplit": str(artifacts.probe_resplit_path), "boundary_labels": str(artifacts.boundary_labels_path), "probe_model": str(artifacts.probe_model_path)},
        "models": {"main": cfg.get("main_model_name"), "collaborator": cfg.get("collaborator_model_name")},
        "segmentation": {"mode": cfg.get("step_segmentation_mode"), "max_tokens_per_step": cfg.get("max_tokens_per_step")},
        "decode": decode.__dict__, "sample_ids": ids, "sample_ids_hash": _sample_ids_hash(ids),
        "solo_cache_fingerprint": cache.fingerprint, "strategies": {}, "random_seeds": seeds,
        "offline_e2_risk_thresholds": risk_thresholds, "official_accuracy_requires_answer_marker": True,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    summaries: list[dict[str, Any]] = []
    if not args.offline_only:
        sample_index = {str(s["sample_id"]): s for s in samples}
        for strategy in strategies:
            variants = [(seed, None) for seed in (seeds if strategy == "random_once" else [seeds[0] if seeds else 0])]
            if strategy == "offline_e2_risk_once":
                variants = [(seeds[0] if seeds else 0, threshold) for threshold in risk_thresholds]
            for seed, threshold in variants:
                if strategy == "random_once":
                    name = f"{strategy}/seed_{seed}"
                elif strategy == "offline_e2_risk_once":
                    label = format(float(threshold), ".6g").replace("-", "m").replace(".", "p")
                    name = f"{strategy}/threshold_{label}"
                else:
                    name = strategy
                try:
                    summary = run_one_strategy(
                        strategy=strategy, seed=seed, out_dir=run_dir / name, cache=cache, samples_by_id=sample_index,
                        cfg=cfg, alignment=alignment, pipeline=probe.pipeline, feature_names=feature_names,
                        main=main_svc, collab=collab_svc, decode=decode, api_log=api_log,
                        risk_threshold=float(threshold or 0.0),
                    )
                    summaries.append(summary); manifest["strategies"][name] = summary["status"]
                except Exception as exc:
                    manifest["strategies"][name] = f"failed: {type(exc).__name__}: {exc}"
                    with api_log.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"time": _utc(), "phase": name, "error": manifest["strategies"][name]}, ensure_ascii=False) + "\n")
        _write_overall(run_dir, summaries)
    validation = {
        "solo_cache_valid": True, "solo_cache_fingerprint": cache.fingerprint,
        "sample_order_valid": cache.sample_ids == ids, "num_samples": len(ids),
        "e2_manifest_explicit": True, "dataset_match": True, "split_match": True, "segment_mode_match": True,
        "random_once_aggregate": _random_aggregate(summaries),
        "historical_output_root_untouched": str((_ROOT / "outputs/e3/gsm8k_qwen9b_qwen27b").resolve()),
    }
    (run_dir / "validation_report.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["ended_at_utc"] = _utc()
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
