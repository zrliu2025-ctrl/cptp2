#!/usr/bin/env python3
"""Offline upper-bound analysis over previously collected intervention trials."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget-rate", type=float, default=0.10)
    args = parser.parse_args()

    rows = read_jsonl(args.trials)
    grouped: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["split"]), str(row["sample_id"]), int(row["step_index"]))].append(row)
    if not grouped or any(len(items) != 3 for items in grouped.values()):
        raise ValueError("each candidate step must contain exactly three trials")

    result = {
        "schema_version": "cptp-v2-intervention-utility-oracle-v1",
        "source": str(args.trials.resolve()),
        "definition": {
            "step_expected_utility": "mean(final_correct - solo_correct) across three frozen trials",
            "sample_oracle": "candidate step with maximum expected utility for that sample",
            "budget_oracle": "top budget-rate samples by their sample-oracle expected utility",
            "warning": "post-hoc development-set upper bound; not an online deployable policy",
        },
        "budget_rate": args.budget_rate,
        "splits": {},
    }
    splits = sorted({key[0] for key in grouped})
    for split in splits:
        sample_steps: dict[str, list[dict]] = defaultdict(list)
        for (row_split, sid, step), trials in grouped.items():
            if row_split != split:
                continue
            sample_steps[sid].append({
                "step_index": step,
                "expected_utility": sum(int(x["utility"]) for x in trials) / len(trials),
                "p_w2r": sum(bool(x["w2r"]) for x in trials) / len(trials),
                "p_r2w": sum(bool(x["r2w"]) for x in trials) / len(trials),
                "any_w2r": any(bool(x["w2r"]) for x in trials),
                "any_r2w": any(bool(x["r2w"]) for x in trials),
                "solo_correct": bool(trials[0]["solo_correct"]),
            })
        best = []
        for sid, steps in sample_steps.items():
            choice = sorted(steps, key=lambda x: (-x["expected_utility"], x["p_r2w"], x["step_index"]))[0]
            best.append(dict(choice, sample_id=sid))
        budget_n = max(1, int(len(best) * args.budget_rate + 0.999999))
        selected = sorted(best, key=lambda x: (-x["expected_utility"], x["p_r2w"], x["sample_id"]))[:budget_n]
        result["splits"][split] = {
            "n_samples": len(best),
            "n_candidate_steps": sum(len(x) for x in sample_steps.values()),
            "budget_n": budget_n,
            "samples_with_any_w2r_trial": sum(any(s["any_w2r"] for s in steps) for steps in sample_steps.values()),
            "samples_with_any_r2w_trial": sum(any(s["any_r2w"] for s in steps) for steps in sample_steps.values()),
            "solo_wrong_samples": sum(not x["solo_correct"] for x in best),
            "solo_correct_samples": sum(x["solo_correct"] for x in best),
            "budget_oracle_expected_w2r": sum(x["p_w2r"] for x in selected),
            "budget_oracle_expected_r2w": sum(x["p_r2w"] for x in selected),
            "budget_oracle_expected_net": sum(x["expected_utility"] for x in selected),
            "budget_oracle_selected": selected,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
