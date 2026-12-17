#!/usr/bin/env python3
"""Offline CPU audit script for the Journal on Communications manuscript:
"面向模型互联网的步骤级分叉分析与跨节点预算协作评估"
(Step-Level Bifurcation Analysis and Cross-Node Budget-Constrained Collaborative Evaluation in the AI-Model Network)

Usage:
    PYTHONPATH=src python audit/verify_paper_results.py
"""

from __future__ import annotations

import csv
import importlib.util
import inspect
import json
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from v2.features import FEATURE_NAMES, feature_vector  # noqa: E402


def run_offline_unit_tests() -> tuple[int, int]:
    """Run all tests in tests/v2 (unittest + pytest-style) and tests/e3."""
    passed = 0
    failed = 0

    # 1. unittest discovery for tests/v2 and tests/e3
    suite = unittest.TestSuite()
    for test_dir in (REPO_ROOT / "tests/v2", REPO_ROOT / "tests/e3"):
        loader = unittest.TestLoader()
        suite.addTests(loader.discover(str(test_dir), pattern="test_*.py", top_level_dir=str(test_dir)))
    result = unittest.TestResult()
    suite.run(result)
    passed += result.testsRun - len(result.failures) - len(result.errors)
    failed += len(result.failures) + len(result.errors)
    for test, tb in result.failures + result.errors:
        print(f"  [FAIL] {test}: {tb.splitlines()[-1]}")

    # 2. Standalone pytest-style test_* functions in tests/v2
    for path in sorted((REPO_ROOT / "tests/v2").glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(f"audit_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if name.startswith("test_") and fn.__module__ == mod.__name__:
                sig = inspect.signature(fn)
                if len(sig.parameters) == 0:
                    try:
                        fn()
                        passed += 1
                    except Exception as exc:
                        failed += 1
                        print(f"  [FAIL] {path.name}::{name}: {exc}")

    return passed, failed


def audit_frozen_models() -> None:
    """Verify frozen joblib probes match Table 3 intercepts, 15 features, and Table 6 AUROC."""
    models_dir = REPO_ROOT / "audit/models"
    b_obj = joblib.load(models_dir / "boundary_probe.joblib")
    f_obj = joblib.load(models_dir / "fate_probe.joblib")
    u_obj = joblib.load(models_dir / "utility_probe.joblib")

    assert tuple(b_obj["feature_names"]) == FEATURE_NAMES, "Boundary probe features mismatch"
    assert tuple(f_obj["feature_names"]) == FEATURE_NAMES, "Fate probe features mismatch"
    assert tuple(u_obj["feature_names"]) == FEATURE_NAMES, "Utility probe features mismatch"
    assert len(FEATURE_NAMES) == 15

    intercepts = {
        "B": float(b_obj["pipeline"].steps[-1][1].intercept_[0]),
        "F": float(f_obj["pipeline"].steps[-1][1].intercept_[0]),
        "G": float(u_obj["gain_pipeline"].steps[-1][1].intercept_[0]),
        "D": float(u_obj["damage_pipeline"].steps[-1][1].intercept_[0]),
    }
    expected_intercepts = {"B": -0.7620, "F": -0.6311, "G": -0.4975, "D": -0.8218}
    for k, exp in expected_intercepts.items():
        assert abs(intercepts[k] - exp) < 1e-4, f"Intercept {k} mismatch: {intercepts[k]} vs {exp}"

    assert float(u_obj["lambda_damage"]) == 1.0, "lambda_damage must be 1.0"

    # Smoke-test forward scoring on a synthetic step
    dummy_row = {
        "question": "Janet has 16 eggs and uses 3.",
        "prefix_text": "Step 1: Start with 16 eggs.",
        "original_step_text": "Step 2: 16 - 3 = 13 eggs remain.",
        "step_index": 1,
        "num_steps": 4,
    }
    x = np.asarray([feature_vector(dummy_row)], dtype=float)
    pb = float(u_obj["boundary_pipeline"].predict_proba(x)[0, 1])
    pg = float(u_obj["gain_pipeline"].predict_proba(x)[0, 1])
    pd = float(u_obj["damage_pipeline"].predict_proba(x)[0, 1])
    score = pb * (pg - pd)
    assert np.isfinite(score), "Non-finite Risk-Util score"

    # Verify AUROC and zero sample overlap from saved metrics.json
    b_m = json.loads((models_dir / "boundary_probe_metrics.json").read_text())
    f_m = json.loads((models_dir / "fate_probe_metrics.json").read_text())
    u_m = json.loads((models_dir / "utility_probe_metrics.json").read_text())

    assert b_m["sample_overlap_count"] == 0 and u_m["sample_overlap_count"] == 0
    assert abs(b_m["roc_auc"] - 0.8421) < 5e-4
    assert abs(f_m["roc_auc"] - 0.7182) < 5e-4
    assert abs(u_m["gain"]["roc_auc"] - 0.6255) < 5e-4
    assert abs(u_m["damage"]["roc_auc"] - 0.5207) < 5e-4

    print("[PASS] Check 2 — 15 features, 4 frozen probes (intercepts & AUROC), Risk-Util scoring")
    print(
        f"       Intercepts: B={intercepts['B']:+.4f}, F={intercepts['F']:+.4f}, "
        f"G={intercepts['G']:+.4f}, D={intercepts['D']:+.4f}"
    )
    print(
        f"       Val AUROC:  B={b_m['roc_auc']:.4f}, F={f_m['roc_auc']:.4f}, "
        f"G={u_m['gain']['roc_auc']:.4f}, D={u_m['damage']['roc_auc']:.4f}"
    )


def audit_e2_validation_integrity() -> None:
    """Verify E2 1498-step (4494-trial) & 300-val-step (900-trial) arithmetic integrity."""
    e2 = json.loads((REPO_ROOT / "audit/evidence/e2_validation_300steps_summary.json").read_text())
    tr = e2["splits"]["train"]
    va = e2["splits"]["validation"]

    assert tr["n_problems"] == 400 and tr["n_steps"] == 1198 and tr["n_trials"] == 3594
    assert va["n_problems"] == 100 and va["n_steps"] == 300 and va["n_trials"] == 900
    assert va["w2r"] == 28 and va["r2w"] == 11 and va["net"] == 17
    assert va["utility_positive_steps"] == 14 and va["damage_positive_steps"] == 5
    assert va["r2w"] <= va["damage_positive_steps"] * 3, "R2W exceeds 3 * damage_positive_steps!"
    assert abs(va["mean_net_utility"] - 17 / 900) < 1e-9
    assert tr["w2r"] + va["w2r"] == 131 and tr["r2w"] + va["r2w"] == 68

    print("[PASS] Check 3 — E2 dev/val arithmetic integrity (Table 7 & Table 8 note)")
    print(
        f"       Val 300 steps (900 trials): W2R={va['w2r']}, R2W={va['r2w']} (<= 5*3=15), "
        f"Net=+{va['net']} ({va['mean_net_utility']:+.4f}); Full E2: W2R=131, R2W=68"
    )


def audit_e3_primary_tables() -> None:
    """Verify E3 GSM8K, MATH-500, GlimpRouter, and 300-problem holdout metrics vs Tables 9, 10, 12."""
    ev = REPO_ROOT / "audit/evidence"
    rows = {}
    with open(ev / "paper_synthesis/tables/primary_results.csv", newline="") as f:
        for r in csv.DictReader(f):
            rows[(r["dataset"], r["strategy"])] = r

    # Paper Table 9 & Table 10 exact ground-truth checks
    expected = {
        ("GSM8K", "solo"): (1319, 0.9280, 0, 0, 0),
        ("GSM8K", "risk_budget"): (1319, 0.9363, 16, 5, 164166),
        ("GSM8K", "utility_aware_budget"): (1319, 0.9371, 12, 0, 150399),
        ("GSM8K", "entropy_budget"): (1319, 0.9348, 13, 4, 181781),
        ("GSM8K", "full_collab"): (1319, 0.9242, 56, 61, 1330266),
        ("MATH-500", "solo"): (500, 0.8220, 0, 0, 0),
        ("MATH-500", "risk_budget"): (500, 0.8380, 10, 2, 163152),
        ("MATH-500", "utility_aware_budget"): (500, 0.8340, 10, 4, 167281),
        ("MATH-500", "entropy_budget"): (500, 0.8220, 2, 2, 148852),
        ("MATH-500", "full_collab"): (500, 0.4540, 5, 189, 1139691),
    }
    for key, (n, acc, w2r, r2w, inc) in expected.items():
        r = rows[key]
        assert int(r["n"]) == n
        assert abs(float(r["accuracy"]) - acc) < 5e-4
        assert int(r["w2r"]) == w2r and int(r["r2w"]) == r2w
        assert int(r["incremental_tokens"]) == inc

    # GlimpRouter-Entropy† baseline summaries
    gl_gsm = json.loads((ev / "glimprouter_gsm8k_summary.json").read_text())
    gl_math = json.loads((ev / "glimprouter_math500_summary.json").read_text())
    assert gl_gsm["w2r"] == 19 and gl_gsm["r2w"] == 1 and abs(gl_gsm["accuracy"] - 0.9416) < 5e-4
    assert gl_math["w2r"] == 5 and gl_math["r2w"] == 2 and abs(gl_math["accuracy"] - 0.8280) < 5e-4

    # 300-problem GSM8K holdout split (Table 12)
    h_ru = json.loads((ev / "gsm8k_heldout_summaries/e3_20260831T051000Z__utility_aware_budget__summary.json").read_text())
    assert h_ru["num_samples"] == 300 and h_ru["w2r"] == 2 and h_ru["r2w"] == 1
    assert abs(h_ru["accuracy"] - 0.9333) < 5e-4

    print("[PASS] Check 4 — E3 GSM8K, MATH-500, GlimpRouter & 300-problem holdout (Tables 9, 10, 12)")
    print("       GSM8K Risk-Util:  92.80% -> 93.71% (12 W2R, 0 R2W, 150,399 inc. tokens)")
    print("       MATH  Risk-Util:  82.20% -> 83.40% (10 W2R, 4 R2W, 167,281 inc. tokens)")
    print("       Holdout (n=300):  93.00% -> 93.33% ( 2 W2R, 1 R2W)")


def main() -> int:
    print("=" * 72)
    print("CPTP2 Offline Paper Audit Verification (Zero-GPU)")
    print("=" * 72)
    passed, failed = run_offline_unit_tests()
    assert failed == 0, f"{failed} unit tests failed"
    print(f"[PASS] Check 1 — Offline unit tests ({passed}/{passed} passed across tests/v2 & tests/e3)")

    audit_frozen_models()
    audit_e2_validation_integrity()
    audit_e3_primary_tables()

    print("=" * 72)
    print("ALL AUDIT CHECKS PASSED (100% consistent with manuscript v14)")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
