"""
自动发现最近一次 GSM8K 流水线的 E2 产物路径（probe / boundary / resplit）。

避免写死绝对路径：扫描 ``outputs/pipeline_runs/*/pipeline_manifest.json``，按 manifest 修改时间取最新，
且 ``dataset_name`` 为 ``gsm8k``（或 argv 中含 ``gsm8k``）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class E2ArtifactPaths:
    """与 ``pipeline_manifest.json`` 字段对齐的最小集合。"""

    run_root: Path
    e2_probe_train_dir: Path
    e2_probe_dataset: Path
    e2_boundary_labels: Path
    probe_model_path: Path
    probe_resplit_path: Path
    metrics_path: Path


def _iter_pipeline_manifests(project_root: Path) -> Iterator[Path]:
    base = project_root / "outputs" / "pipeline_runs"
    if not base.is_dir():
        return
    for sub in base.iterdir():
        if not sub.is_dir():
            continue
        if sub.name == "result":
            for sub2 in sub.iterdir():
                if not sub2.is_dir():
                    continue
                p2 = sub2 / "pipeline_manifest.json"
                if p2.is_file():
                    yield p2
            continue
        p = sub / "pipeline_manifest.json"
        if p.is_file():
            yield p


def _manifest_is_gsm8k(data: dict[str, Any]) -> bool:
    args = data.get("args") or {}
    if isinstance(args, dict) and str(args.get("dataset_name", "")).lower() == "gsm8k":
        return True
    argv = data.get("argv")
    if isinstance(argv, list):
        return any(isinstance(x, str) and x.lower() == "gsm8k" for x in argv)
    return False


def discover_latest_gsm8k_e2(project_root: Path) -> E2ArtifactPaths | None:
    """返回 mtime 最新的 GSM8K 流水线 E2 路径；若无则 ``None``。"""
    best: tuple[float, E2ArtifactPaths] | None = None
    for mf in _iter_pipeline_manifests(project_root):
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not _manifest_is_gsm8k(data):
            continue
        run_root = Path(str(data.get("run_root") or mf.parent))
        pt = data.get("e2_probe_train_dir")
        pd = data.get("e2_probe_dataset")
        bl = data.get("e2_boundary_labels")
        if not all(isinstance(x, str) and x for x in (pt, pd, bl)):
            continue
        probe_train = Path(pt)
        if not probe_train.is_absolute():
            probe_train = project_root / probe_train
        probe_ds = Path(pd)
        if not probe_ds.is_absolute():
            probe_ds = project_root / probe_ds
        boundary = Path(bl)
        if not boundary.is_absolute():
            boundary = project_root / boundary

        metrics_path = probe_train / "metrics.json"
        model_path = probe_train / "probe_logreg.joblib"
        if metrics_path.is_file():
            try:
                m = json.loads(metrics_path.read_text(encoding="utf-8"))
                mf_name = m.get("model_filename") if isinstance(m, dict) else None
                if isinstance(mf_name, str) and mf_name.strip():
                    cand = probe_train / mf_name.strip()
                    if cand.is_file():
                        model_path = cand
            except (OSError, json.JSONDecodeError):
                pass
        resplit = probe_train / "probe_dataset_resplit.jsonl"
        if not model_path.is_file() or not resplit.is_file():
            continue
        paths = E2ArtifactPaths(
            run_root=run_root,
            e2_probe_train_dir=probe_train,
            e2_probe_dataset=probe_ds,
            e2_boundary_labels=boundary,
            probe_model_path=model_path,
            probe_resplit_path=resplit,
            metrics_path=metrics_path,
        )
        mtime = mf.stat().st_mtime
        if best is None or mtime > best[0]:
            best = (mtime, paths)
    return best[1] if best else None


def load_test_sample_ids_from_resplit(resplit_jsonl: Path) -> list[str]:
    """自 ``probe_dataset_resplit.jsonl`` 读取 ``split==test`` 的 ``sample_id``（文件顺序去重）。"""
    if not resplit_jsonl.is_file():
        raise FileNotFoundError(f"probe resplit 不存在: {resplit_jsonl}")
    seen: set[str] = set()
    out: list[str] = []
    with resplit_jsonl.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"JSONL 解析失败: {resplit_jsonl}") from e
            if not isinstance(row, dict):
                continue
            if str(row.get("split", "")).lower() != "test":
                continue
            sid = str(row.get("sample_id", "")).strip()
            if not sid or sid in seen:
                continue
            seen.add(sid)
            out.append(sid)
    return out


def load_test_ids_from_path(path: Path) -> list[str]:
    """
    支持：
    - 每行一个 id 的文本/jsonl
    - JSON 数组 [..]
    - JSON 对象 ``{"test_sample_ids": [...]}`` 或 ``{"sample_ids": [...]}``
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        data = json.loads(raw)
        if isinstance(data, list):
            return [str(x).strip() for x in data if str(x).strip()]
    if raw.startswith("{"):
        data = json.loads(raw)
        if isinstance(data, dict):
            for k in ("test_sample_ids", "sample_ids", "ids"):
                v = data.get(k)
                if isinstance(v, list):
                    return [str(x).strip() for x in v if str(x).strip()]
    out: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            out.append(s)
        else:
            if isinstance(obj, str):
                out.append(obj.strip())
            elif isinstance(obj, dict) and obj.get("sample_id"):
                out.append(str(obj["sample_id"]).strip())
    return [x for x in out if x]


def parse_model_ref(name: str) -> int:
    """
    ``model-4`` / ``model 4`` / ``model_4`` / ``4`` → 整数模型编号（与 ``models.json`` 键一致）。

    允许 ``model`` 与数字之间为空格、连字符或下划线（YAML 里易写成 ``model 4``）。
    """
    s = (name or "").strip()
    # model-4 / model 4 / model_4 / model4
    m = re.fullmatch(r"model\s*[-_]?\s*(\d+)", s, flags=re.I)
    if m:
        return int(m.group(1))
    if re.fullmatch(r"\d+", s):
        return int(s)
    raise ValueError(f"无法解析模型引用: {name!r}，请使用 model-<id>、model <id> 或整数")
