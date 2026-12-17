#!/usr/bin/env python3
"""Create immutable Scheme-B data snapshots without touching bundled datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gsm8k", type=Path, required=True)
    parser.add_argument("--math500", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-n", type=int, default=1500)
    parser.add_argument("--validation-n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    raw = json.loads(args.gsm8k.read_text(encoding="utf-8"))
    train_all = [dict(row) for row in raw if row.get("split") == "train"]
    test_all = [dict(row) for row in raw if row.get("split") == "test"]
    if args.train_n + args.validation_n > len(train_all):
        raise ValueError("requested train+validation exceeds GSM8K train")
    indices = list(range(len(train_all)))
    random.Random(args.seed).shuffle(indices)
    train_idx = indices[: args.train_n]
    val_idx = indices[args.train_n : args.train_n + args.validation_n]

    def selected(source: list[dict], chosen: list[int], split: str) -> list[dict]:
        rows = []
        for index in chosen:
            row = dict(source[index])
            row["sample_id"] = f"{split}_{index:05d}"
            row["split"] = split
            rows.append(row)
        return rows

    gsm_train = selected(train_all, train_idx, "train")
    # Validation remains part of the official train pool, with stable train IDs.
    gsm_val = selected(train_all, val_idx, "train")
    gsm_test = selected(test_all, list(range(len(test_all))), "test")
    math_rows = [json.loads(line) for line in args.math500.read_text(encoding="utf-8").splitlines() if line.strip()]
    for index, row in enumerate(math_rows):
        row["sample_id"] = f"test_{index:05d}"
        row["split"] = "test"

    files = {
        "gsm8k_train": ("gsm8k_train.jsonl", gsm_train),
        "gsm8k_validation": ("gsm8k_validation.jsonl", gsm_val),
        "gsm8k_test": ("gsm8k_test.jsonl", gsm_test),
        "math500_test": ("math500_test.jsonl", math_rows),
    }
    manifest = {
        "schema_version": "cptp-v2-data-v1", "seed": args.seed,
        "policy": "GSM8K official train supplies train/validation; official test and MATH-500 are test-only",
        "source": {"gsm8k": str(args.gsm8k.resolve()), "math500": str(args.math500.resolve())},
        "splits": {},
    }
    for name, (filename, rows) in files.items():
        path = args.out_dir / filename
        write_jsonl(path, rows)
        manifest["splits"][name] = {
            "path": str(path.resolve()), "n": len(rows), "sha256": sha256(path),
            "sample_ids_sha256": hashlib.sha256("\n".join(str(x["sample_id"]) for x in rows).encode()).hexdigest(),
        }
    train_ids = {x["sample_id"] for x in gsm_train}
    val_ids = {x["sample_id"] for x in gsm_val}
    test_ids = {x["sample_id"] for x in gsm_test}
    manifest["overlap"] = {
        "train_validation": len(train_ids & val_ids), "train_test": len(train_ids & test_ids),
        "validation_test": len(val_ids & test_ids),
    }
    (args.out_dir / "data_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
