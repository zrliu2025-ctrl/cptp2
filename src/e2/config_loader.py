"""
读取 E2 配置文件：支持 ``.json``（仅标准库）与 ``.yaml`` / ``.yml``（需 PyYAML）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def load_e2_config(path: Path) -> dict[str, Any]:
    """加载配置为 dict；``.json`` 不依赖第三方包。"""
    suf = path.suffix.lower()
    if suf == ".json":
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    if suf in (".yaml", ".yml"):
        try:
            import yaml
        except ModuleNotFoundError:
            print(
                "错误: 读取 .yaml/.yml 需要 PyYAML。\n"
                "  可选: pip install pyyaml（建议在 venv 内）或 apt install python3-yaml\n"
                "  或使用同内容的 .json 配置: --config configs/e2/e2_*.json",
                file=sys.stderr,
            )
            raise SystemExit(1) from None
        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}
    print(f"错误: 不支持的配置后缀 {suf!r}（请使用 .json 或 .yaml）", file=sys.stderr)
    raise SystemExit(1)
