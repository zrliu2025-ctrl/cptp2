"""Strict alignment of frozen E3 Solo trajectories with one explicit E2 pipeline run."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


def _resolve_manifest_path(project_root: Path, value: str) -> Path:
    p = Path(value)
    if p.is_file():
        return p.resolve()
    if not p.is_absolute():
        q = (project_root / p).resolve()
        if q.is_file():
            return q
    # Old manifests contain absolute paths from the same repository on another host.
    marker = "/outputs/"
    if marker in value:
        q = project_root / "outputs" / value.split(marker, 1)[1]
        if q.is_file() or q.parent.exists():
            return q.resolve()
    return p if p.is_absolute() else (project_root / p).resolve()


@dataclass(frozen=True)
class E2Artifacts:
    manifest_path: Path
    run_root: Path
    probe_train_dir: Path
    probe_resplit_path: Path
    boundary_labels_path: Path
    probe_model_path: Path
    probe_metrics_path: Path
    dataset_name: str
    data_split: str
    segment_mode: str


def artifacts_from_manifest(project_root: Path, manifest_path: Path) -> E2Artifacts:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"explicit E2 pipeline manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    args = data.get("args") or {}
    run_root = _resolve_manifest_path(project_root, str(data.get("run_root") or manifest_path.parent))
    probe_train = _resolve_manifest_path(project_root, str(data["e2_probe_train_dir"]))
    boundary = _resolve_manifest_path(project_root, str(data["e2_boundary_labels"]))
    resplit = probe_train / "probe_dataset_resplit.jsonl"
    model = probe_train / "probe_logreg.joblib"
    metrics = probe_train / "metrics.json"
    for p in (resplit, boundary, model, metrics):
        if not p.is_file():
            raise FileNotFoundError(f"E2 artifact declared by manifest is missing: {p}")
    return E2Artifacts(
        manifest_path=manifest_path.resolve(), run_root=run_root, probe_train_dir=probe_train,
        probe_resplit_path=resplit, boundary_labels_path=boundary,
        probe_model_path=model, probe_metrics_path=metrics,
        dataset_name=str(args.get("dataset_name", "")).lower(),
        data_split=str(args.get("split", "" )).lower(),
        segment_mode=str(args.get("segment_mode", "")),
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"non-object JSONL row at {path}:{lineno}")
            rows.append(obj)
    return rows


def _norm_text(text: Any) -> str:
    return "\n".join(str(text or "").replace("\r\n", "\n").splitlines()).strip()


def _prefix(steps: Sequence[dict[str, Any]], step_index: int) -> str:
    return "\n".join(_norm_text(s.get("step_text")) for s in steps[:step_index]).strip()


def prefix_hash(text: str) -> str:
    return hashlib.sha256(_norm_text(text).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class StepAlignment:
    sample_id: str
    step_index: int
    aligned: bool
    reason: str
    feature_row: dict[str, Any] | None
    boundary_row: dict[str, Any] | None


class E2AlignmentIndex:
    def __init__(self, artifacts: E2Artifacts):
        self.artifacts = artifacts
        resplit = [r for r in _read_jsonl(artifacts.probe_resplit_path) if str(r.get("split", "")).lower() == "test"]
        boundary = _read_jsonl(artifacts.boundary_labels_path)
        self.features = self._unique_index(resplit, "probe resplit")
        self.labels = self._unique_index(boundary, "boundary labels")

    @staticmethod
    def _unique_index(rows: Sequence[dict[str, Any]], name: str) -> dict[tuple[str, int], dict[str, Any]]:
        out: dict[tuple[str, int], dict[str, Any]] = {}
        for r in rows:
            key = (str(r.get("sample_id", "")), int(r.get("step_index", -1)))
            if key in out:
                raise ValueError(f"duplicate {name} key: {key}")
            out[key] = r
        return out

    def align_step(self, solo_row: dict[str, Any], step_index: int, *, dataset_name: str, segment_mode: str) -> StepAlignment:
        sid = str(solo_row["sample_id"])
        key = (sid, int(step_index))
        if dataset_name.lower() != self.artifacts.dataset_name:
            return StepAlignment(sid, step_index, False, "dataset_mismatch", None, None)
        if segment_mode != self.artifacts.segment_mode:
            return StepAlignment(sid, step_index, False, "segment_mode_mismatch", None, None)
        feature = self.features.get(key)
        label = self.labels.get(key)
        if feature is None:
            return StepAlignment(sid, step_index, False, "missing_test_feature", None, label)
        if label is None:
            return StepAlignment(sid, step_index, False, "missing_boundary_label", feature, None)
        steps = list(solo_row.get("parsed_steps") or [])
        if int(feature.get("num_steps", -1)) != len(steps) or int(label.get("num_steps", -1)) != len(steps):
            return StepAlignment(sid, step_index, False, "num_steps_mismatch", feature, label)
        if step_index < 0 or step_index >= len(steps):
            return StepAlignment(sid, step_index, False, "step_out_of_range", feature, label)
        step_text = _norm_text(steps[step_index].get("step_text"))
        if _norm_text(label.get("original_step_text")) != step_text:
            return StepAlignment(sid, step_index, False, "step_text_mismatch", feature, label)
        expected_prefix = _prefix(steps, step_index)
        if _norm_text(label.get("prefix_text")) != expected_prefix:
            return StepAlignment(sid, step_index, False, "prefix_mismatch", feature, label)
        return StepAlignment(sid, step_index, True, "aligned", feature, label)

    def align_all(self, solo_row: dict[str, Any], *, dataset_name: str, segment_mode: str) -> list[StepAlignment]:
        return [
            self.align_step(solo_row, i, dataset_name=dataset_name, segment_mode=segment_mode)
            for i in range(len(solo_row.get("parsed_steps") or []))
        ]

    def sample_has_positive(self, sample_id: str, oracle_target: str) -> bool:
        for (sid, _), row in self.labels.items():
            if sid != sample_id:
                continue
            b = int(row.get("boundary_label", 0) or 0)
            f = int(row.get("fate_critical_label", 0) or 0)
            if (oracle_target == "fate_critical" and f == 1) or (oracle_target == "boundary" and b == 1) or (oracle_target == "fate_then_boundary" and (f == 1 or b == 1)):
                return True
        return False
