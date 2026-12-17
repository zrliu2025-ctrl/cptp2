#!/usr/bin/env python3
"""Train/evaluate a V2 Probe whose features are independent of label rollouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from v2.features import FEATURE_NAMES, feature_vector


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y)
    value = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if mask.any():
            value += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return value if total else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--resplit", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--task", choices=("boundary_label", "fate_critical_label"), default="fate_critical_label")
    parser.add_argument("--exclude-final-answer", action="store_true", default=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)

    labels = read_jsonl(args.labels)
    split_rows = read_jsonl(args.resplit)
    split_by_id: dict[str, str] = {}
    for row in split_rows:
        sid, split = str(row["sample_id"]), str(row["split"])
        previous = split_by_id.setdefault(sid, split)
        if previous != split:
            raise ValueError(f"sample appears in multiple splits: {sid}")

    dataset = []
    for row in labels:
        sid = str(row["sample_id"])
        if sid not in split_by_id:
            continue
        step_text = str(row.get("original_step_text", ""))
        if args.exclude_final_answer and "####" in step_text:
            continue
        item = dict(row)
        item["split"] = split_by_id[sid]
        item["features"] = dict(zip(FEATURE_NAMES, feature_vector(item)))
        dataset.append(item)

    train = [x for x in dataset if x["split"] == "train"]
    test = [x for x in dataset if x["split"] == "test"]
    if not train or not test:
        raise ValueError("both train and test rows are required")
    train_ids, test_ids = {x["sample_id"] for x in train}, {x["sample_id"] for x in test}
    if train_ids & test_ids:
        raise ValueError("sample leakage between train and test")

    x_train = np.asarray([feature_vector(x) for x in train], dtype=float)
    y_train = np.asarray([int(x[args.task]) for x in train], dtype=int)
    x_test = np.asarray([feature_vector(x) for x in test], dtype=float)
    y_test = np.asarray([int(x[args.task]) for x in test], dtype=int)
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)),
    ])
    pipeline.fit(x_train, y_train)
    probability = pipeline.predict_proba(x_test)[:, list(pipeline.named_steps["clf"].classes_).index(1)]
    prediction = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[0, 1]).ravel()
    metrics = {
        "schema_version": "cptp-v2-independent-probe-v1",
        "task": args.task,
        "feature_source": "question_prefix_step_text_only_no_label_rollout_statistics",
        "feature_names": list(FEATURE_NAMES),
        "excluded_final_answer_steps": bool(args.exclude_final_answer),
        "n_train_rows": len(train), "n_test_rows": len(test),
        "n_train_samples": len(train_ids), "n_test_samples": len(test_ids),
        "sample_overlap_count": len(train_ids & test_ids),
        "train_positive_count": int(y_train.sum()), "test_positive_count": int(y_test.sum()),
        "accuracy": float(accuracy_score(y_test, prediction)),
        "precision": float(precision_score(y_test, prediction, zero_division=0)),
        "recall": float(recall_score(y_test, prediction, zero_division=0)),
        "f1": float(f1_score(y_test, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probability)),
        "average_precision": float(average_precision_score(y_test, probability)),
        "brier": float(brier_score_loss(y_test, probability)),
        "ece_10": float(expected_calibration_error(y_test, probability, 10)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "unique_probability_count": len(set(float(x) for x in probability)),
    }
    joblib.dump({"pipeline": pipeline, "feature_names": FEATURE_NAMES, "task": args.task}, args.out_dir / "probe.joblib")
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    predictions = [{"sample_id": row["sample_id"], "step_index": row["step_index"], "split": "test", "y_true": int(y), "y_prob": float(p), "y_pred": int(q)} for row, y, p, q in zip(test, y_test, probability, prediction)]
    write_jsonl(args.out_dir / "test_predictions.jsonl", predictions)
    write_jsonl(args.out_dir / "feature_dataset.jsonl", dataset)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
