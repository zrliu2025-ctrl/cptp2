"""Frozen Solo baseline cache for E3 experiments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(value: Any) -> str:
    return hashlib.sha256(_stable_json(value).encode("utf-8")).hexdigest()


def prefix_fingerprint(parsed_steps: Sequence[dict[str, Any]], step_index: int) -> str:
    prefix = "\n".join(str(s.get("step_text", "")).strip() for s in parsed_steps[:step_index]).strip()
    return hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:16]


def trajectory_fingerprint(row: dict[str, Any]) -> str:
    payload = {
        "sample_id": row.get("sample_id"),
        "prompt": row.get("prompt"),
        "raw_response": row.get("raw_response"),
        "parsed_steps": row.get("parsed_steps"),
        "segmentation": row.get("segmentation"),
        "model": row.get("model"),
        "decode": row.get("decode"),
    }
    return sha256_json(payload)


@dataclass(frozen=True)
class SoloCache:
    cache_dir: Path
    rows: tuple[dict[str, Any], ...]
    manifest: dict[str, Any]

    @property
    def fingerprint(self) -> str:
        return str(self.manifest["cache_fingerprint"])

    @property
    def sample_ids(self) -> list[str]:
        return [str(r["sample_id"]) for r in self.rows]

    def by_id(self) -> dict[str, dict[str, Any]]:
        return {str(r["sample_id"]): r for r in self.rows}


def validate_solo_rows(rows: Sequence[dict[str, Any]], expected_sample_ids: Sequence[str] | None = None) -> None:
    ids = [str(r.get("sample_id", "")).strip() for r in rows]
    if any(not sid for sid in ids):
        raise ValueError("solo cache contains an empty sample_id")
    duplicates = sorted({sid for sid in ids if ids.count(sid) > 1})
    if duplicates:
        raise ValueError(f"solo cache contains duplicate sample_id(s): {duplicates}")
    if expected_sample_ids is not None:
        expected = [str(x) for x in expected_sample_ids]
        if ids != expected:
            missing = [x for x in expected if x not in set(ids)]
            extra = [x for x in ids if x not in set(expected)]
            raise ValueError(
                "solo cache sample order/content mismatch: "
                f"expected={expected[:5]} actual={ids[:5]} missing={missing[:5]} extra={extra[:5]}"
            )
    for row in rows:
        required = (
            "question", "gold_answer_normalized", "raw_response", "pred_normalized",
            "correct", "parsed_steps", "segmentation", "prompt", "model", "decode",
        )
        absent = [k for k in required if k not in row]
        if absent:
            raise ValueError(f"solo cache row {row.get('sample_id')!r} missing fields: {absent}")
        actual = trajectory_fingerprint(row)
        stored = str(row.get("trajectory_fingerprint", ""))
        if stored != actual:
            raise ValueError(f"solo cache trajectory fingerprint mismatch: {row['sample_id']}")


def compute_cache_fingerprint(rows: Sequence[dict[str, Any]]) -> str:
    return sha256_json([
        {"sample_id": r["sample_id"], "trajectory_fingerprint": r["trajectory_fingerprint"]}
        for r in rows
    ])


def write_solo_cache(
    cache_dir: Path,
    rows: Iterable[dict[str, Any]],
    *,
    metadata: dict[str, Any],
) -> SoloCache:
    cache_dir.mkdir(parents=True, exist_ok=True)
    data = [dict(r) for r in rows]
    for row in data:
        row["trajectory_fingerprint"] = trajectory_fingerprint(row)
    validate_solo_rows(data)
    fp = compute_cache_fingerprint(data)
    rows_path = cache_dir / "solo_samples.jsonl"
    with rows_path.open("x", encoding="utf-8") as f:
        for row in data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "schema_version": "e3-solo-cache-v1",
        "num_samples": len(data),
        "sample_ids": [r["sample_id"] for r in data],
        "sample_ids_hash": sha256_json([r["sample_id"] for r in data]),
        "cache_fingerprint": fp,
        "rows_file": rows_path.name,
        **metadata,
    }
    (cache_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return SoloCache(cache_dir, tuple(data), manifest)


def load_solo_cache(cache_dir: Path, expected_sample_ids: Sequence[str] | None = None) -> SoloCache:
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"solo cache manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows_path = cache_dir / str(manifest.get("rows_file", "solo_samples.jsonl"))
    rows: list[dict[str, Any]] = []
    with rows_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    validate_solo_rows(rows, expected_sample_ids)
    actual = compute_cache_fingerprint(rows)
    if actual != manifest.get("cache_fingerprint"):
        raise ValueError("solo cache aggregate fingerprint mismatch")
    if int(manifest.get("num_samples", -1)) != len(rows):
        raise ValueError("solo cache manifest count mismatch")
    return SoloCache(cache_dir, tuple(rows), manifest)


def assert_strategy_uses_cache(rows: Sequence[dict[str, Any]], cache: SoloCache) -> None:
    if [str(r.get("sample_id")) for r in rows] != cache.sample_ids:
        raise ValueError("strategy result sample order differs from frozen Solo cache")
    base = cache.by_id()
    for row in rows:
        sid = str(row["sample_id"])
        if row.get("solo_pred") != base[sid].get("pred_normalized"):
            raise ValueError(f"strategy changed frozen solo_pred for {sid}")
        if bool(row.get("solo_correct")) != bool(base[sid].get("correct")):
            raise ValueError(f"strategy changed frozen solo_correct for {sid}")
        if row.get("solo_trajectory_fingerprint") != base[sid].get("trajectory_fingerprint"):
            raise ValueError(f"strategy trajectory fingerprint mismatch for {sid}")
