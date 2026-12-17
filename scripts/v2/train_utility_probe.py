#!/usr/bin/env python3
"""Train independent W2R/R2W models and evaluate the fixed B2 net score."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from v2.features import FEATURE_NAMES, feature_vector


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def fit(rows: list[dict], target: str) -> Pipeline:
    x = np.asarray([feature_vector(r) for r in rows], dtype=float)
    y = np.asarray([int(r[target]) for r in rows], dtype=int)
    if len(set(y)) != 2:
        raise ValueError(f"{target} needs both classes, got {sorted(set(y))}")
    model = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0))])
    model.fit(x, y)
    return model


def prob(model: Pipeline, rows: list[dict]) -> np.ndarray:
    x = np.asarray([feature_vector(r) for r in rows], dtype=float)
    classes = list(model.named_steps["clf"].classes_)
    return model.predict_proba(x)[:, classes.index(1)]


def metric(y: np.ndarray, p: np.ndarray) -> dict:
    if len(set(y)) < 2:
        return {"positive_count": int(y.sum()), "prevalence": float(y.mean()), "roc_auc": None, "average_precision": None}
    return {"positive_count": int(y.sum()), "prevalence": float(y.mean()), "roc_auc": float(roc_auc_score(y, p)), "average_precision": float(average_precision_score(y, p))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--utility-labels", type=Path, required=True)
    ap.add_argument("--boundary-probe", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lambda-damage", type=float, default=1.0)
    args = ap.parse_args(); args.out_dir.mkdir(parents=True, exist_ok=False)
    rows = read(args.utility_labels)
    train = [x for x in rows if x["split"] == "train"]
    test = [x for x in rows if x["split"] in ("validation", "test")]
    train_ids, test_ids = {x["sample_id"] for x in train}, {x["sample_id"] for x in test}
    if not train or not test or train_ids & test_ids:
        raise ValueError("utility train/test split missing or leaked")
    gain_model, damage_model = fit(train, "utility_positive"), fit(train, "damage_positive")
    boundary_obj = joblib.load(args.boundary_probe); boundary_model = boundary_obj["pipeline"]
    pg, pd, pb = prob(gain_model, test), prob(damage_model, test), prob(boundary_model, test)
    score = pb * (pg - args.lambda_damage * pd)
    yg = np.asarray([int(x["utility_positive"]) for x in test]); yd = np.asarray([int(x["damage_positive"]) for x in test])
    realized = np.asarray([float(x["expected_net_gain"]) for x in test])
    order = np.argsort(-score); top_n = max(1, int(np.ceil(len(test) * 0.1))); top = order[:top_n]
    metrics = {
        "schema_version": "cptp-v2-b2-utility-probe-v1", "lambda_damage": args.lambda_damage,
        "feature_source": "question_prefix_step_text_only_no_rollout_statistics",
        "n_train_rows": len(train), "n_test_rows": len(test), "n_train_samples": len(train_ids), "n_test_samples": len(test_ids), "sample_overlap_count": 0,
        "gain": metric(yg, pg), "damage": metric(yd, pd),
        "top_10pct_steps": top_n, "top_10pct_realized_net_gain_mean": float(realized[top].mean()),
        "all_realized_net_gain_mean": float(realized.mean()),
    }
    joblib.dump({"gain_pipeline": gain_model, "damage_pipeline": damage_model, "boundary_pipeline": boundary_model, "lambda_damage": args.lambda_damage, "feature_names": FEATURE_NAMES}, args.out_dir / "utility_probe.joblib")
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.out_dir / "test_predictions.jsonl").open("x", encoding="utf-8") as f:
        for r, a, b, c, s in zip(test, pg, pd, pb, score):
            f.write(json.dumps({"sample_id": r["sample_id"], "step_index": r["step_index"], "p_w2r": float(a), "p_r2w": float(b), "p_boundary": float(c), "utility_score": float(s), "expected_net_gain": r["expected_net_gain"]}) + "\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
