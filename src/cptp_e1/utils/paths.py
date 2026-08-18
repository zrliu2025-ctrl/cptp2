"""项目相对路径与 YAML 加载。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def ensure_project_dirs(cfg: dict[str, Any], project_root: Path) -> None:
    """根据配置创建 data/outputs/results/logs（若不存在）。"""
    p = cfg.get("paths") or {}
    for key in ("data_dir", "outputs_dir", "results_dir", "logs_dir"):
        sub = p.get(key)
        if sub:
            (project_root / sub).mkdir(parents=True, exist_ok=True)
