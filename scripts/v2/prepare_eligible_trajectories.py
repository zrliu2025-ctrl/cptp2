#!/usr/bin/env python3
"""Freeze eligible non-answer steps and trajectory fingerprints for V2."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def fingerprint(row: dict) -> str:
    payload = {"sample_id": row["sample_id"], "question": row["question"], "parsed_steps": row["parsed_steps"], "segment_mode": row.get("segment_mode")}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def eligible(step: dict) -> bool:
    text = str(step.get("step_text", "")).strip()
    return bool(text) and "####" not in text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    out, fps = [], []
    for row in rows:
        clean = dict(row)
        clean["parsed_steps"] = [step for step in row.get("parsed_steps", []) if eligible(step)]
        if not clean["parsed_steps"]:
            raise ValueError(f"no eligible reasoning steps: {row.get('sample_id')}")
        clean["num_original_steps"] = len(row.get("parsed_steps", []))
        clean["num_eligible_steps"] = len(clean["parsed_steps"])
        clean["trajectory_fingerprint"] = fingerprint(clean)
        out.append(clean); fps.append(clean["trajectory_fingerprint"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        for row in out: handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "schema_version": "cptp-v2-eligible-trajectories-v1", "source": str(args.input.resolve()),
        "output": str(args.output.resolve()), "n_samples": len(out),
        "all_answer_steps_excluded": all("####" not in str(step.get("step_text", "")) for row in out for step in row["parsed_steps"]),
        "sample_ids_sha256": hashlib.sha256("\n".join(str(x["sample_id"]) for x in out).encode()).hexdigest(),
        "trajectory_fingerprints_sha256": hashlib.sha256("\n".join(fps).encode()).hexdigest(),
    }
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
