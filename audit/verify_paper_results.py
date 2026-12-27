#!/usr/bin/env python3
"""Offline verification script for bundled unit tests, frozen probes, and summary tables."""

from __future__ import annotations

import csv
import importlib.util
import inspect
import json
import math
import sys
import unittest
from pathlib import Path
from statistics import mean

import joblib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from v2.features import FEATURE_NAMES, feature_vector  # noqa: E402


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def _holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda idx: p_values[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def run_offline_unit_tests() -> tuple[int, int, int, int]:
    collected = 0
    passed = 0
    skipped = 0
    failed = 0

    suite = unittest.TestSuite()
    for test_dir in (REPO_ROOT / "tests/v2", REPO_ROOT / "tests/e3"):
        loader = unittest.TestLoader()
        suite.addTests(loader.discover(str(test_dir), pattern="test_*.py", top_level_dir=str(test_dir)))
    result = unittest.TestResult()
    suite.run(result)
    n_err = len(result.failures) + len(result.errors)
    n_skip = len(result.skipped)
    collected += result.testsRun
    skipped += n_skip
    failed += n_err
    passed += result.testsRun - n_err - n_skip
    for test, tb in result.failures + result.errors:
        print(f"  [FAIL] {test}: {tb.splitlines()[-1]}")

    for path in sorted((REPO_ROOT / "tests/v2").glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(f"audit_{path.stem}", path)
        _check(spec is not None and spec.loader is not None, f"Failed to load {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if name.startswith("test_") and fn.__module__ == mod.__name__:
                sig = inspect.signature(fn)
                if len(sig.parameters) == 0:
                    collected += 1
                    try:
                        fn()
                        passed += 1
                    except Exception as exc:
                        failed += 1
                        print(f"  [FAIL] {path.name}::{name}: {exc}")

    return collected, passed, skipped, failed


def audit_frozen_models() -> None:
    models_dir = REPO_ROOT / "audit/models"
    b_obj = joblib.load(models_dir / "boundary_probe.joblib")
    f_obj = joblib.load(models_dir / "fate_probe.joblib")
    u_obj = joblib.load(models_dir / "utility_probe.joblib")

    _check(tuple(b_obj["feature_names"]) == FEATURE_NAMES, "Boundary probe features mismatch")
    _check(tuple(f_obj["feature_names"]) == FEATURE_NAMES, "Fate probe features mismatch")
    _check(tuple(u_obj["feature_names"]) == FEATURE_NAMES, "Utility probe features mismatch")
    _check(len(FEATURE_NAMES) == 15, "Expected 15 features")

    intercepts = {
        "B": float(b_obj["pipeline"].steps[-1][1].intercept_[0]),
        "F": float(f_obj["pipeline"].steps[-1][1].intercept_[0]),
        "G": float(u_obj["gain_pipeline"].steps[-1][1].intercept_[0]),
        "D": float(u_obj["damage_pipeline"].steps[-1][1].intercept_[0]),
    }
    expected_intercepts = {"B": "-0.7620", "F": "-0.6311", "G": "-0.4975", "D": "-0.8218"}
    for k, exp in expected_intercepts.items():
        _check(f"{intercepts[k]:.4f}" == exp, f"Intercept {k} mismatch: {intercepts[k]:.4f} vs {exp}")

    _check(float(u_obj["lambda_damage"]) == 1.0, "lambda_damage must be 1.0")

    dummy_row = {
        "question": "Janet has 16 eggs and uses 3.",
        "prefix_text": "Step 1: Start with 16 eggs.",
        "original_step_text": "Step 2: 16 - 3 = 13 eggs remain.",
        "step_index": 1,
        "num_steps": 4,
    }
    x = np.asarray([feature_vector(dummy_row)], dtype=float)
    pb_standalone = float(b_obj["pipeline"].predict_proba(x)[0, 1])
    pb = float(u_obj["boundary_pipeline"].predict_proba(x)[0, 1])
    pg = float(u_obj["gain_pipeline"].predict_proba(x)[0, 1])
    pd = float(u_obj["damage_pipeline"].predict_proba(x)[0, 1])
    _check(abs(pb_standalone - pb) < 1e-12, "Standalone and packaged boundary_pipeline outputs differ")
    score = pb * (pg - pd)
    _check(np.isfinite(score), "Non-finite Risk-Util score")

    b_m = json.loads((models_dir / "boundary_probe_metrics.json").read_text(encoding="utf-8"))
    f_m = json.loads((models_dir / "fate_probe_metrics.json").read_text(encoding="utf-8"))
    u_m = json.loads((models_dir / "utility_probe_metrics.json").read_text(encoding="utf-8"))

    _check(
        b_m["sample_overlap_count"] == 0
        and f_m["sample_overlap_count"] == 0
        and u_m["sample_overlap_count"] == 0,
        "Non-zero sample overlap in probe metrics",
    )
    _check(b_m["n_train_rows"] == 2624 and b_m["n_test_rows"] == 605, "Unexpected B row counts")
    _check(f_m["n_train_rows"] == 2624 and f_m["n_test_rows"] == 605, "Unexpected F row counts")
    _check(u_m["n_train_rows"] == 1198 and u_m["n_test_rows"] == 300, "Unexpected U row counts")

    _check(f"{b_m['roc_auc']:.4f}" == "0.8421" and f"{b_m['average_precision']:.4f}" == "0.6617", "B metrics mismatch")
    _check(f"{f_m['roc_auc']:.4f}" == "0.7182" and f"{f_m['average_precision']:.4f}" == "0.1686", "F metrics mismatch")
    _check(
        f"{u_m['gain']['roc_auc']:.4f}" == "0.6255" and f"{u_m['gain']['average_precision']:.4f}" == "0.0690",
        "G metrics mismatch",
    )
    _check(
        f"{u_m['damage']['roc_auc']:.4f}" == "0.5207" and f"{u_m['damage']['average_precision']:.4f}" == "0.0503",
        "D metrics mismatch",
    )

    print("[PASS] Check 2 — 15 features, 4 frozen probes (intercepts, AUROC/AP, zero overlap)")
    print(
        f"       Intercepts: B={intercepts['B']:+.4f}, F={intercepts['F']:+.4f}, "
        f"G={intercepts['G']:+.4f}, D={intercepts['D']:+.4f}"
    )
    print(
        f"       Val AUROC:  B={b_m['roc_auc']:.4f}, F={f_m['roc_auc']:.4f}, "
        f"G={u_m['gain']['roc_auc']:.4f}, D={u_m['damage']['roc_auc']:.4f}"
    )


def audit_e2_validation_integrity() -> None:
    e2 = json.loads((REPO_ROOT / "audit/evidence/e2_validation_300steps_summary.json").read_text(encoding="utf-8"))
    tr = e2["splits"]["train"]
    va = e2["splits"]["validation"]

    _check(tr["n_problems"] == 400 and tr["n_steps"] == 1198 and tr["n_trials"] == 3594, "E2 train counts mismatch")
    _check(va["n_problems"] == 100 and va["n_steps"] == 300 and va["n_trials"] == 900, "E2 val counts mismatch")
    _check(va["w2r"] == 28 and va["r2w"] == 11 and va["net"] == 17, "E2 val W2R/R2W/Net mismatch")
    _check(va["utility_positive_steps"] == 14 and va["damage_positive_steps"] == 5, "E2 val positive step counts mismatch")
    _check(va["r2w"] <= va["damage_positive_steps"] * 3, "R2W exceeds 3 * damage_positive_steps")
    _check(abs(va["mean_net_utility"] - 17 / 900) < 1e-9, "E2 val mean_net_utility mismatch")
    total_w2r = tr["w2r"] + va["w2r"]
    total_r2w = tr["r2w"] + va["r2w"]
    total_trials = tr["n_trials"] + va["n_trials"]
    _check(total_w2r == 131 and total_r2w == 68 and total_trials == 4494, "Full E2 totals mismatch")
    _check(f"{(total_w2r - total_r2w) / total_trials:+.4f}" == "+0.0140", "Full E2 mean net utility mismatch")

    print("[PASS] Check 3 — E2 dev/val summary arithmetic (1,498 steps / 4,494 trials)")
    print(
        f"       Val 300 steps (900 trials): W2R={va['w2r']}, R2W={va['r2w']} (<= 5*3=15), "
        f"Net=+{va['net']} ({va['mean_net_utility']:+.4f}); Full E2: W2R={total_w2r}, R2W={total_r2w}"
    )


def audit_e3_primary_tables() -> None:
    ev = REPO_ROOT / "audit/evidence"

    main_rows: dict[tuple[str, str, str], dict[str, str]] = {}
    random_by_ds: dict[str, list[dict[str, str]]] = {"GSM8K": [], "MATH-500": []}
    with open(ev / "paper_readiness/tables/main_results.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["strategy"] == "random_budget":
                random_by_ds[r["dataset"]].append(r)
            else:
                main_rows[(r["dataset"], r["strategy"], r["seed"])] = r

    primary_rows: dict[tuple[str, str], dict[str, str]] = {}
    with open(ev / "paper_synthesis/tables/primary_results.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            primary_rows[(r["dataset"], r["strategy"])] = r

    expected = {
        ("GSM8K", "solo"): (1319, "92.80", 0, 0, 0, 0),
        ("GSM8K", "fixed_first_budget"): (1319, "92.49", 0, 4, 132, 108718),
        ("GSM8K", "fixed_middle_budget"): (1319, "92.57", 0, 3, 132, 126023),
        ("GSM8K", "entropy_budget"): (1319, "93.48", 13, 4, 132, 181781),
        ("GSM8K", "risk_budget"): (1319, "93.63", 16, 5, 132, 164166),
        ("GSM8K", "utility_aware_budget"): (1319, "93.71", 12, 0, 132, 150399),
        ("GSM8K", "risk_guarded_budget"): (1319, "93.86", 15, 1, 263, 303990),
        ("GSM8K", "full_collab"): (1319, "92.42", 56, 61, 1774, 1330266),
        ("MATH-500", "solo"): (500, "82.20", 0, 0, 0, 0),
        ("MATH-500", "fixed_first_budget"): (500, "81.80", 1, 3, 50, 72459),
        ("MATH-500", "fixed_middle_budget"): (500, "82.00", 0, 1, 50, 108696),
        ("MATH-500", "entropy_budget"): (500, "82.20", 2, 2, 50, 148852),
        ("MATH-500", "risk_budget"): (500, "83.80", 10, 2, 50, 163152),
        ("MATH-500", "utility_aware_budget"): (500, "83.40", 10, 4, 50, 167281),
        ("MATH-500", "risk_guarded_budget"): (500, "84.40", 11, 0, 67, 222283),
        ("MATH-500", "full_collab"): (500, "45.40", 5, 189, 999, 1139691),
    }
    for (ds, strat), (n, acc_pct, w2r, r2w, calls, inc) in expected.items():
        r = main_rows[(ds, strat, "")]
        _check(int(r["n"]) == n, f"n mismatch for {ds}/{strat}")
        _check(f"{float(r['accuracy']) * 100:.2f}" == acc_pct, f"acc mismatch for {ds}/{strat}")
        _check(int(r["w2r"]) == w2r and int(r["r2w"]) == r2w, f"W2R/R2W mismatch for {ds}/{strat}")
        _check(int(r["collaborator_calls"]) == calls, f"calls mismatch for {ds}/{strat}")
        _check(int(r["incremental_tokens"]) == inc, f"incremental_tokens mismatch for {ds}/{strat}")
        if (ds, strat) in primary_rows:
            p = primary_rows[(ds, strat)]
            _check(int(p["w2r"]) == w2r and int(p["r2w"]) == r2w and int(p["incremental_tokens"]) == inc, f"primary_results mismatch for {ds}/{strat}")

    for ds, exp_acc, exp_w2r, exp_r2w, exp_inc in (
        ("GSM8K", "93.01", 5.2, 2.4, 130247.4),
        ("MATH-500", "82.60", 3.0, 1.0, 109695.2),
    ):
        rs = random_by_ds[ds]
        _check(len(rs) == 10, f"Expected 10 random seeds for {ds}")
        _check(f"{mean(float(x['accuracy']) for x in rs) * 100:.2f}" == exp_acc, f"Random acc mismatch for {ds}")
        _check(abs(mean(int(x["w2r"]) for x in rs) - exp_w2r) < 1e-9, f"Random W2R mismatch for {ds}")
        _check(abs(mean(int(x["r2w"]) for x in rs) - exp_r2w) < 1e-9, f"Random R2W mismatch for {ds}")
        _check(abs(mean(int(x["incremental_tokens"]) for x in rs) - exp_inc) < 1e-6, f"Random inc tokens mismatch for {ds}")

    gl_gsm = json.loads((ev / "glimprouter_gsm8k_summary.json").read_text(encoding="utf-8"))
    gl_math = json.loads((ev / "glimprouter_math500_summary.json").read_text(encoding="utf-8"))
    _check(
        gl_gsm["n"] == 1319
        and gl_gsm["scoring_requests"] == 8068
        and gl_gsm["w2r"] == 19
        and gl_gsm["r2w"] == 1
        and f"{gl_gsm['accuracy'] * 100:.2f}" == "94.16"
        and gl_gsm["collaborator_tokens"] == 75687,
        "GlimpRouter GSM8K summary mismatch",
    )
    _check(
        gl_math["n"] == 500
        and gl_math["scoring_requests"] == 14601
        and gl_math["w2r"] == 5
        and gl_math["r2w"] == 2
        and f"{gl_math['accuracy'] * 100:.2f}" == "82.80"
        and gl_math["collaborator_tokens"] == 44141,
        "GlimpRouter MATH-500 summary mismatch",
    )

    h_ru = json.loads(
        (ev / "gsm8k_heldout_summaries/e3_20260831T051000Z__utility_aware_budget__summary.json").read_text(encoding="utf-8")
    )
    _check(
        h_ru["num_samples"] == 300
        and h_ru["w2r"] == 2
        and h_ru["r2w"] == 1
        and f"{h_ru['accuracy'] * 100:.2f}" == "93.33",
        "Supplementary 300-problem holdout summary mismatch",
    )

    print("[PASS] Check 4 — E3 bundled summaries (10 strategies on GSM8K & MATH-500 + supplementary 300-problem holdout)")
    print("       GSM8K Risk-Util:  92.80% -> 93.71% (12 W2R, 0 R2W, 150,399 inc. tokens)")
    print("       MATH  Risk-Util:  82.20% -> 83.40% (10 W2R, 4 R2W, 167,281 inc. tokens)")
    print("       Supp. holdout (n=300): 93.00% -> 93.33% (2 W2R, 1 R2W)")


def audit_holm16_family() -> None:
    path = REPO_ROOT / "audit/evidence/paper_readiness/tables/paired_tests_holm16.csv"
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    _check(len(rows) == 16, f"Expected 16 tests in Holm family, got {len(rows)}")

    raw_ps = [_exact_mcnemar_two_sided(int(r["W2R"]), int(r["R2W"])) for r in rows]
    adj_ps = _holm_adjust(raw_ps)
    by_key = {}
    for r, p_calc, h_calc in zip(rows, raw_ps, adj_ps):
        p_file = float(r["p"])
        h_file = float(r["holm"])
        _check(math.isclose(p_calc, p_file, rel_tol=1e-12, abs_tol=1e-15), f"McNemar p mismatch on {r}")
        _check(math.isclose(h_calc, h_file, rel_tol=1e-12, abs_tol=1e-15), f"Holm p mismatch on {r}")
        _check((h_calc < 0.05) == (r["reject"] == "True"), f"Reject flag mismatch on {r}")
        by_key[(r["dataset"], r["strategy"])] = (p_calc, h_calc, r["reject"] == "True")

    sig_keys = {k for k, (_, _, rej) in by_key.items() if rej}
    expected_sig = {
        ("gsm8k", "Utility"),
        ("gsm8k", "Risk-Guarded"),
        ("gsm8k", "Glimp"),
        ("math500", "Risk-Guarded"),
        ("math500", "Full"),
    }
    _check(sig_keys == expected_sig, f"Significant set mismatch: {sig_keys} vs {expected_sig}")
    _check(f"{by_key[('gsm8k', 'Utility')][1]:.4f}" == "0.0068", "GSM8K Utility Holm p mismatch")

    print("[PASS] Check 5 — 16-test global Holm family (exact McNemar + Holm recomputed)")
    print(
        f"       GSM8K Risk-Util vs Solo: raw p={by_key[('gsm8k', 'Utility')][0]:.6f}, "
        f"Holm-16 p={by_key[('gsm8k', 'Utility')][1]:.6f} (significant at alpha=0.05)"
    )


def main() -> int:
    print("=" * 72)
    print("CPTP2 Offline Verification (Zero-GPU)")
    print("=" * 72)
    collected, passed, skipped, failed = run_offline_unit_tests()
    _check(failed == 0 and skipped == 0 and passed == collected and collected > 0, f"Unit tests failed: {passed}/{collected}, skipped={skipped}, failed={failed}")
    print(f"[PASS] Check 1 — Offline unit tests (collected={collected}, passed={passed}, skipped={skipped}, failed={failed})")

    audit_frozen_models()
    audit_e2_validation_integrity()
    audit_e3_primary_tables()
    audit_holm16_family()

    print("=" * 72)
    print("VERIFICATION PASSED FOR BUNDLED TESTS, PROBES, AND SUMMARY TABLES")
    print("Scope note: verifies unit tests, frozen probe metadata, E2 summary totals,")
    print("            E3 bundled CSV/JSON summaries, 16-test Holm family, and 300-problem")
    print("            supplementary holdout. Does not parse the Word manuscript or verify")
    print("            external server JSONL logs.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
