"""
E2 Probe：最小 sklearn LogisticRegression baseline（Step 5）。

默认特征与历史一致：``position_ratio`` + 长度估计。
另支持 ``FEATURE_PRESETS`` 下的多组特征消融（含答案分布熵 / top 概率差等）。
任务：``boundary_label`` / ``fate_critical_label``（二分类；标签 ``None`` 的行跳过）。
配置与 ``run_probe_train`` 缺省任务为 ``fate_critical_label``（与 ``configs/e2/e2_probe.json``、一键流水线一致）。

**Train/test 划分**：按 ``sample_id`` 分组（``GroupShuffleSplit``），同一题的全部 step 只出现在 train 或 test，
不对 step 行做 stratify；配置项 ``test_size`` 表示测试集 **题（group）占比**（sklearn 语义），
与测试集 **step 行数** 占比一般不完全相同。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np

from e2.schema import ProbeDatasetRow

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "E2 probe 训练需要 scikit-learn。请执行: pip install scikit-learn"
    ) from e

ProbeTask = Literal["boundary_label", "fate_critical_label"]

FEATURE_NAMES: tuple[str, ...] = ("position_ratio", "step_char_len", "step_token_len_est")

FEATURE_PRESETS: dict[str, tuple[str, ...]] = {
    "length_only": ("step_char_len", "step_token_len_est"),
    "position_plus_length": ("position_ratio", "step_char_len", "step_token_len_est"),
    "entropy_plus_gap": ("step_entropy", "top1_top2_gap"),
    "all_features": (
        "position_ratio",
        "step_char_len",
        "step_token_len_est",
        "step_entropy",
        "top1_top2_gap",
    ),
}

FEATURE_PRESET_ORDER: tuple[str, ...] = (
    "length_only",
    "position_plus_length",
    "entropy_plus_gap",
    "all_features",
)


def resolve_feature_preset(name: str | None) -> tuple[str, ...]:
    """解析预设名；``None`` 时与历史默认一致（position + 两长度）。"""
    if name is None or name == "":
        return FEATURE_PRESETS["position_plus_length"]
    key = str(name).strip()
    if key not in FEATURE_PRESETS:
        raise ValueError(
            f"未知 feature_preset: {key!r}；可选: {sorted(FEATURE_PRESETS.keys())}"
        )
    return FEATURE_PRESETS[key]


def _feature_scalar(r: ProbeDatasetRow, fname: str) -> float:
    if fname == "position_ratio":
        pr = r.position_ratio
        if pr is None or (isinstance(pr, float) and (math.isnan(pr) or math.isinf(pr))):
            return -1.0
        return float(pr)
    v = getattr(r, fname, 0.0)
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return 0.0
        return float(v)
    return 0.0


def row_feature_vector(r: ProbeDatasetRow, feature_names: tuple[str, ...]) -> np.ndarray:
    return np.array([_feature_scalar(r, fn) for fn in feature_names], dtype=np.float64)


def _row_feature_vector(r: ProbeDatasetRow) -> np.ndarray:
    return row_feature_vector(r, FEATURE_NAMES)


def load_probe_dataset_jsonl(path: Path) -> list[ProbeDatasetRow]:
    rows: list[ProbeDatasetRow] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(ProbeDatasetRow.from_dict(json.loads(s)))
    return rows


def build_xy_for_task(
    rows: list[ProbeDatasetRow],
    task: ProbeTask,
    *,
    feature_names: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, int]]]:
    """丢弃 ``task`` 对应标签为 ``None`` 的行。"""
    fnames = resolve_feature_preset(None) if feature_names is None else feature_names
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    meta: list[tuple[str, int]] = []
    for r in rows:
        lab = getattr(r, task, None)
        if lab is None:
            continue
        X_list.append(row_feature_vector(r, fnames))
        y_list.append(int(lab))
        meta.append((r.sample_id, r.step_index))
    if not X_list:
        raise ValueError(f"无有效样本：任务 {task!r} 下所有行标签均为 None 或文件为空")
    X = np.vstack(X_list)
    y = np.asarray(y_list, dtype=np.int64)
    return X, y, meta


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return None


def _safe_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(average_precision_score(y_true, y_score))
    except ValueError:
        return None


@dataclass
class SklearnLogregProbeArtifact:
    """``joblib`` 持久化；推理时 ``artifact.pipeline.predict_proba(X)``。"""

    pipeline: Pipeline
    task: str
    feature_names: tuple[str, ...] = FEATURE_NAMES


def load_sklearn_probe(path: Path | str) -> SklearnLogregProbeArtifact:
    return joblib.load(path)


def write_probe_dataset_resplit_jsonl(
    rows: list[ProbeDatasetRow],
    train_sids: set[str],
    test_sids: set[str],
    out_path: Path,
) -> None:
    """
    按训练阶段的 group split，为每条 probe 行写入 ``split``：``train`` / ``test`` / ``unused``。

    ``unused``：该 ``sample_id`` 在有效训练矩阵中未出现（通常对应当前 task 下标签为 None 被跳过的题）。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            sid = r.sample_id
            if sid in train_sids:
                sp = "train"
            elif sid in test_sids:
                sp = "test"
            else:
                sp = "unused"
            f.write(json.dumps(replace(r, split=sp).to_dict(), ensure_ascii=False) + "\n")


_SPLIT_PREVIEW_N = 32


def _group_train_test_split_probe(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    按 ``sample_id``（``groups`` 与每行一一对应）做 **group-aware** 切分：同一 group 仅出现在 train 或 test。

    使用 ``GroupShuffleSplit``（按 **group 比例** 抽测试组，非按 step 行比例）；不再对 step 行做 stratify。
    """
    n = len(y)
    if n != len(groups):
        raise ValueError("groups 长度必须与 X/y 行数一致")
    labels = np.unique(y)
    if len(labels) < 2:
        raise ValueError(
            "标签只有一个类别，无法做二分类 LogisticRegression；请检查 probe 数据集与 task。"
        )

    unique_groups = np.unique(groups)
    n_groups = int(unique_groups.size)
    if n_groups < 2:
        raise ValueError(
            "按 sample_id 分组切分至少需要 2 个不同 sample_id；当前有效训练行只来自 1 个样本。"
        )

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(X, y, groups))
    train_idx = np.asarray(train_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)

    g_train = set(groups[train_idx].tolist())
    g_test = set(groups[test_idx].tolist())
    overlap = g_train & g_test
    sample_overlap_count = len(overlap)
    if sample_overlap_count != 0:
        raise RuntimeError(
            f"内部错误：train/test sample_id 交集应为空，实际为 {sample_overlap_count}: {overlap!r}"
        )

    if train_idx.size == 0 or test_idx.size == 0:
        raise ValueError(
            "GroupShuffleSplit 得到空的 train 或 test；请调整 test_size 或增大样本/题数。"
        )

    if len(np.unique(y[train_idx])) < 2:
        raise ValueError(
            "按题分组后，训练集 step 标签仅余一个类别，无法拟合 LogisticRegression。"
            "请增大 probe 数据、调整 test_size / random_state，或检查标签分布。"
        )

    return (
        X[train_idx],
        X[test_idx],
        y[train_idx],
        y[test_idx],
        train_idx,
        test_idx,
        random_state,
    )


def train_logreg_probe(
    X: np.ndarray,
    y: np.ndarray,
    meta: list[tuple[str, int]],
    groups: np.ndarray,
    *,
    feature_names: tuple[str, ...],
    test_size: float,
    random_state: int,
    max_iter: int = 200,
) -> tuple[SklearnLogregProbeArtifact, dict[str, Any], list[dict[str, Any]], set[str], set[str]]:
    n_total_rows = int(X.shape[0])
    unique_samples = np.unique(groups)
    n_total_samples = int(unique_samples.size)

    X_train, X_test, y_train, y_test, idx_tr, idx_test, split_rs = _group_train_test_split_probe(
        X,
        y,
        groups,
        test_size=test_size,
        random_state=random_state,
    )

    g_train = set(groups[idx_tr].tolist())
    g_test = set(groups[idx_test].tolist())

    n_train_rows = int(X_train.shape[0])
    n_test_rows = int(X_test.shape[0])
    n_train_samples = len(g_train)
    n_test_samples = len(g_test)

    train_positive_count = int((y_train == 1).sum())
    train_negative_count = int((y_train == 0).sum())
    test_positive_count = int((y_test == 1).sum())
    test_negative_count = int((y_test == 0).sum())
    train_positive_rate = (
        float(train_positive_count) / float(n_train_rows) if n_train_rows else 0.0
    )
    test_positive_rate = float(test_positive_count) / float(n_test_rows) if n_test_rows else 0.0

    train_preview = sorted(g_train)[:_SPLIT_PREVIEW_N]
    test_preview = sorted(g_test)[:_SPLIT_PREVIEW_N]

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=max_iter,
                    class_weight="balanced",
                    random_state=split_rs,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)
    classes = list(pipeline.named_steps["clf"].classes_)
    if 1 in classes:
        pos_col = classes.index(1)
    else:
        pos_col = 1 if proba.shape[1] > 1 else 0
    y_prob = proba[:, pos_col].astype(float)

    metrics: dict[str, Any] = {
        "split_mode": "group_by_sample_id",
        "stratified_train_test_split": False,
        "train_test_split_random_state": int(split_rs),
        "n_total_rows": n_total_rows,
        "n_total_samples": n_total_samples,
        "n_train_rows": n_train_rows,
        "n_test_rows": n_test_rows,
        "n_train_samples": n_train_samples,
        "n_test_samples": n_test_samples,
        "n_train": n_train_rows,
        "n_test": n_test_rows,
        "train_positive_count": train_positive_count,
        "train_negative_count": train_negative_count,
        "test_positive_count": test_positive_count,
        "test_negative_count": test_negative_count,
        "train_pos": train_positive_count,
        "train_neg": train_negative_count,
        "test_pos": test_positive_count,
        "test_neg": test_negative_count,
        "train_positive_rate": train_positive_rate,
        "test_positive_rate": test_positive_rate,
        "train_sample_ids_preview": train_preview,
        "test_sample_ids_preview": test_preview,
        "sample_overlap_count": 0,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": _safe_roc_auc(y_test, y_prob),
        "average_precision": _safe_auprc(y_test, y_prob),
    }

    test_rows: list[dict[str, Any]] = []
    for j in range(len(y_test)):
        i = int(idx_test[j])
        sid, st = meta[i]
        p = float(y_prob[j])
        test_rows.append(
            {
                "sample_id": sid,
                "step_index": st,
                "split": "test",
                "y_true": int(y_test[j]),
                "y_prob": p,
                "y_score": p,
                "y_pred": int(y_pred[j]),
            }
        )

    artifact = SklearnLogregProbeArtifact(pipeline=pipeline, task="", feature_names=feature_names)
    return artifact, metrics, test_rows, g_train, g_test


def run_probe_train(
    cfg: dict[str, Any],
    project_root: Path,
    *,
    task: ProbeTask | None = None,
    probe_dataset_path: Path | None = None,
    out_dir: Path | None = None,
    feature_preset: str | None = None,
    random_state: int | None = None,
) -> dict[str, Any]:
    """
    写出 ``model_filename``、``metrics.json``、``test_predictions.jsonl``、``probe_dataset_resplit.jsonl``。

    Returns:
        ``{"task", "metrics", "paths", "split"}``；``split`` 含 ``train_sample_ids`` / ``test_sample_ids`` 集合。
    """
    pt = cfg.get("probe_train") or {}
    pd = cfg.get("probe_dataset") or {}

    ds = probe_dataset_path
    if ds is None:
        op = pd.get("out_path") or pd.get("out_jsonl")
        if not op:
            raise ValueError("配置 probe_dataset.out_path（或 out_jsonl）未设置")
        ds = project_root / str(op)
    elif not ds.is_absolute():
        ds = project_root / ds

    if not ds.is_file():
        raise FileNotFoundError(f"probe 数据集不存在: {ds.resolve()}")

    task_resolved: ProbeTask = (task or str(pt.get("task") or "fate_critical_label")).strip()  # type: ignore[assignment]
    if task_resolved not in ("boundary_label", "fate_critical_label"):
        raise ValueError(f"未知 task: {task_resolved!r}")

    od = out_dir
    if od is None:
        od = project_root / str(pt.get("out_dir") or "outputs/e2/probe_train")
    elif not od.is_absolute():
        od = project_root / od
    od.mkdir(parents=True, exist_ok=True)

    test_size = float(pt.get("test_size", 0.2))
    exp = cfg.get("experiment") or {}
    rs = (
        int(random_state)
        if random_state is not None
        else int(exp.get("seed", pt.get("random_state", 42)))
    )
    max_iter = int(pt.get("max_iter", 200))
    model_name = str(pt.get("model_filename") or "probe_logreg.joblib")

    preset_raw = feature_preset if feature_preset is not None else pt.get("feature_preset")
    preset_name = preset_raw if isinstance(preset_raw, str) else None
    fnames = resolve_feature_preset(preset_name)

    rows = load_probe_dataset_jsonl(ds)
    X, y, meta = build_xy_for_task(rows, task_resolved, feature_names=fnames)
    groups = np.array([m[0] for m in meta], dtype=object)

    artifact, metrics, test_rows, train_sids, test_sids = train_logreg_probe(
        X,
        y,
        meta,
        groups,
        feature_names=fnames,
        test_size=test_size,
        random_state=rs,
        max_iter=max_iter,
    )
    artifact = SklearnLogregProbeArtifact(
        pipeline=artifact.pipeline,
        task=task_resolved,
        feature_names=fnames,
    )

    model_path = od / model_name
    metrics_path = od / "metrics.json"
    pred_path = od / "test_predictions.jsonl"
    resplit_path = od / "probe_dataset_resplit.jsonl"

    joblib.dump(artifact, model_path)

    write_probe_dataset_resplit_jsonl(rows, train_sids, test_sids, resplit_path)

    preset_key = next((k for k, v in FEATURE_PRESETS.items() if v == fnames), None)
    out_metrics = {
        "task": task_resolved,
        "feature_preset": preset_key,
        "feature_names": list(fnames),
        "probe_dataset": str(ds.resolve()),
        "test_size": test_size,
        "random_state": rs,
        **metrics,
    }
    metrics_path.write_text(json.dumps(out_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    with pred_path.open("w", encoding="utf-8") as f:
        for row in test_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "task": task_resolved,
        "metrics": out_metrics,
        "paths": {
            "model": model_path,
            "metrics": metrics_path,
            "test_predictions": pred_path,
            "probe_dataset_resplit": resplit_path,
        },
        "split": {
            "train_sample_ids": train_sids,
            "test_sample_ids": test_sids,
        },
    }


@dataclass
class ProbeModelConfig:
    """遗留占位；LogReg 训练请用 ``run_probe_train``。"""

    batch_size: int = 32
    max_epochs: int = 10
    learning_rate: float = 1e-4
