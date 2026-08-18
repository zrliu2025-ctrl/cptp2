"""
模块入口：在仓库根目录执行（需将 src 加入模块搜索路径）：

    PYTHONPATH=src python -m cptp_e1

或先 ``pip install -e .``（建议在虚拟环境中）再 ``python -m cptp_e1``。

.. deprecated::
    占位流程，**不用于真实 E1 实验**。请使用 ``docs/script_entry_guide.md`` 中的 main 入口。
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

from cptp_e1.pipeline import e1 as pipeline_e1
from cptp_e1.utils import paths as path_utils


def main() -> int:
    warnings.warn(
        "python -m cptp_e1 为历史占位入口，不产出真实验主链数据；请改用 scripts/e1/ 与 docs/script_entry_guide.md 中的推荐入口。",
        DeprecationWarning,
        stacklevel=1,
    )
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Run E1 CPTP scaffold (python -m cptp_e1)")
    parser.add_argument("--config", type=Path, default=root / "configs" / "e1" / "e1_default.yaml")
    args = parser.parse_args()
    cfg = path_utils.load_yaml(args.config)
    path_utils.ensure_project_dirs(cfg, project_root=root)
    pipeline_e1.run_e1_placeholder(cfg, project_root=root)
    print("[E1] Placeholder pipeline finished.", file=sys.stderr)
    print(
        "WARNING: 此为 deprecated 占位流程；真实验请见 docs/script_entry_guide.md。",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
