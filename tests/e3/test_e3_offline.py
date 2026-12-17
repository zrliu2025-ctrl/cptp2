from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from e3.alignment import E2AlignmentIndex, E2Artifacts
from e3.cache import assert_strategy_uses_cache, load_solo_cache, write_solo_cache
from e3.collaborator import DecodeConfig, run_full_collaborative
from e3.runner import create_new_run_dir, summarize_rows
from e3.strategies import select_offline_e2_risk_once, select_oracle_once, select_random_once


def solo_row(sid: str, steps: list[str] | None = None) -> dict:
    parsed = [{"step_id": i + 1, "step_text": x, "token_count": 1} for i, x in enumerate(steps or ["s1", "s2"])]
    return {
        "sample_id": sid, "question": "q", "gold_answer_normalized": "1", "prompt": "p",
        "raw_response": "s1\ns2\n#### 1", "pred_normalized": "1", "correct": True,
        "parsed_steps": parsed, "segmentation": {"mode": "newline", "max_tokens_per_step": 50},
        "model": {"id": 4}, "decode": {"temperature": 0.0},
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def alignment_index(root: Path, *, feature=True, positive=False, bad_step=False) -> E2AlignmentIndex:
    root.mkdir(parents=True, exist_ok=True)
    resplit = root / "resplit.jsonl"; boundary = root / "boundary.jsonl"
    model = root / "m"; metrics = root / "metrics.json"
    model.write_text("x"); metrics.write_text("{}")
    features = [] if not feature else [
        {"sample_id": "a", "step_index": i, "num_steps": 2, "split": "test", "step_entropy": float(i), "top1_top2_gap": 1.0 - i}
        for i in range(2)
    ]
    labels = [
        {"sample_id": "a", "step_index": i, "num_steps": 2, "original_step_text": ("bad" if bad_step and i == 0 else f"s{i+1}"),
         "prefix_text": "" if i == 0 else "s1", "boundary_label": int(positive and i == 1), "fate_critical_label": int(positive and i == 1)}
        for i in range(2)
    ]
    write_jsonl(resplit, features); write_jsonl(boundary, labels)
    return E2AlignmentIndex(E2Artifacts(root / "manifest.json", root, root, resplit, boundary, model, metrics, "gsm8k", "test", "newline"))


class DummyPipeline:
    class C:
        classes_ = np.array([0, 1])
    named_steps = {"clf": C()}
    def predict_proba(self, x):
        p = min(0.99, max(0.01, float(x[0, 0]) / 2 + 0.1))
        return np.array([[1 - p, p]])


class FakeService:
    def __init__(self, outputs): self.outputs = list(outputs)
    def complete_chat(self, *args, **kwargs):
        if not self.outputs: raise RuntimeError("no fake output")
        value = self.outputs.pop(0)
        if isinstance(value, Exception): raise value
        return value if isinstance(value, tuple) else (value, {"usage": {"prompt_tokens": 1, "completion_tokens": 1}})


def sample():
    return {"sample_id": "a", "question": "q", "gold_answer_raw": "1", "gold_answer_normalized": "1", "split": "test", "dataset_name": "gsm8k"}


class E3OfflineTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def make_cache(self, ids=("a", "b")):
        return write_solo_cache(self.root / "cache", [solo_row(x) for x in ids], metadata={})

    def test_shared_cache_keeps_identical_solo_fields(self):
        cache = self.make_cache()
        rows = [{"sample_id": r["sample_id"], "solo_pred": r["pred_normalized"], "solo_correct": r["correct"], "solo_trajectory_fingerprint": r["trajectory_fingerprint"]} for r in cache.rows]
        assert_strategy_uses_cache(rows, cache)

    def test_cache_missing_duplicate_and_order_are_rejected(self):
        cache = self.make_cache()
        with self.assertRaisesRegex(ValueError, "order/content"):
            load_solo_cache(cache.cache_dir, ["b", "a"])
        with self.assertRaisesRegex(ValueError, "order/content"):
            load_solo_cache(cache.cache_dir, ["a", "b", "c"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            write_solo_cache(self.root / "dup", [solo_row("a"), solo_row("a")], metadata={})

    def test_missing_probe_features_never_become_zero_features(self):
        idx = alignment_index(self.root / "idx", feature=False)
        aligns = idx.align_all(solo_row("a"), dataset_name="gsm8k", segment_mode="newline")
        sel = select_offline_e2_risk_once(aligns, pipeline=DummyPipeline(), feature_names=("step_entropy", "top1_top2_gap"))
        self.assertIsNone(sel.selected_step)
        self.assertIn("missing_test_feature", sel.alignment_reason)

    def test_offline_risk_threshold_can_decline_low_risk_trigger(self):
        idx = alignment_index(self.root / "threshold")
        aligns = idx.align_all(solo_row("a"), dataset_name="gsm8k", segment_mode="newline")
        sel = select_offline_e2_risk_once(
            aligns, pipeline=DummyPipeline(),
            feature_names=("step_entropy", "top1_top2_gap"), risk_threshold=0.9,
        )
        self.assertIsNone(sel.selected_step)
        self.assertEqual(sel.selection_reason, "risk_below_threshold_no_trigger")
        self.assertGreater(sel.trigger_score, 0.0)

    def test_step_alignment_success_and_failure(self):
        good = alignment_index(self.root / "good")
        self.assertTrue(all(x.aligned for x in good.align_all(solo_row("a"), dataset_name="gsm8k", segment_mode="newline")))
        bad = alignment_index(self.root / "bad", bad_step=True)
        rows = bad.align_all(solo_row("a"), dataset_name="gsm8k", segment_mode="newline")
        self.assertEqual(rows[0].reason, "step_text_mismatch")

    def test_oracle_no_positive_does_not_trigger(self):
        idx = alignment_index(self.root / "idx")
        sel = select_oracle_once(idx.align_all(solo_row("a"), dataset_name="gsm8k", segment_mode="newline"))
        self.assertIsNone(sel.selected_step)
        self.assertFalse(sel.oracle_positive_available)

    def test_random_seeds_and_output_directories_are_isolated(self):
        self.assertNotEqual(select_random_once(8, random.Random(0)).selected_step, select_random_once(8, random.Random(1)).selected_step)
        create_new_run_dir(self.root, "r1")
        with self.assertRaises(FileExistsError): create_new_run_dir(self.root, "r1")
        self.assertNotEqual(create_new_run_dir(self.root, "r2"), self.root / "r1")

    def full(self, outputs, *, steps=4, tokens=100):
        return run_full_collaborative(sample(), FakeService(outputs), FakeService(["advice"] * 10), DecodeConfig(max_full_steps=steps, max_full_total_tokens=tokens), segment_mode="newline", max_tokens_per_step=50, solo_raw_precomputed="solo\n#### 1", parsed_steps_precomputed=[])

    def test_full_collab_stops_immediately_on_answer_marker(self):
        trace = self.full(["work\n#### 1"])
        self.assertEqual(trace.exit_reason, "answer_detected")
        self.assertTrue(trace.parseable_final_answer)
        self.assertEqual(len(trace.collab_records), 1)

    def test_full_collab_safe_terminal_states(self):
        self.assertEqual(self.full(["a", "b", "c"], steps=2).exit_reason, "max_steps")
        self.assertEqual(self.full([("a", {"usage": {"prompt_tokens": 50, "completion_tokens": 50}})], tokens=50).exit_reason, "max_tokens")
        self.assertEqual(self.full([""]).exit_reason, "empty_generation")
        self.assertEqual(self.full([RuntimeError("down")]).exit_reason, "api_error")

    def test_metric_summary_contains_paired_statistics(self):
        rows = [
            {"final_correct": True, "solo_correct": False, "flip_type": "wrong_to_right", "triggered": True, "trigger_alignment_success": True, "boundary_label_at_trigger": 1, "fate_critical_label_at_trigger": 1, "oracle_positive_available": True, "all_steps_aligned": True, "exit_reason": "answer_detected", "parseable_final_answer": True},
            {"final_correct": False, "solo_correct": True, "flip_type": "right_to_wrong", "triggered": True, "trigger_alignment_success": True, "boundary_label_at_trigger": 0, "fate_critical_label_at_trigger": 0, "oracle_positive_available": False, "all_steps_aligned": True, "exit_reason": "max_steps", "parseable_final_answer": False},
        ]
        summary = summarize_rows("oracle_once", rows, oracle_target="fate_then_boundary")
        self.assertEqual(summary["net_corrections"], 0)
        self.assertEqual(summary["samples_without_positive_label"], 1)


if __name__ == "__main__":
    unittest.main()
