#!/usr/bin/env python3
"""
E1 入口脚本：加载配置并调用 pipeline 占位流程。

WARNING
-------
This is a placeholder/legacy entrypoint and should NOT be used for real E1 experiments.
For real E1 runs, use the official scripts listed in README:
  - scripts/e1/run_main_trajectory.py
  - scripts/e1/run_step_segmentation.py
  - scripts/e1/run_rollout_from_candidates.py
  - scripts/e1/run_bifurcation_labeling.py
  - scripts/e1/run_e1_statistics.py
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

# 允许未安装包时从仓库根目录运行
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from cptp_e1.pipeline import e1 as pipeline_e1
from cptp_e1.utils import paths as path_utils


def main() -> int:
    warnings.warn(
        "scripts/e1/run_e1.py 为历史占位入口，不用于真实 E1 实验；请见 docs/script_entry_guide.md。",
        DeprecationWarning,
        stacklevel=1,
    )
    parser = argparse.ArgumentParser(description="Run E1 CPTP scaffold pipeline")
    parser.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "configs" / "e1" / "e1_default.yaml",
        help="Path to YAML config",
    )
    args = parser.parse_args()

    cfg = path_utils.load_yaml(args.config)
    path_utils.ensure_project_dirs(cfg, project_root=_ROOT)
    pipeline_e1.run_e1_placeholder(cfg, project_root=_ROOT)
    print("WARNING: This is a placeholder/legacy entrypoint and should not be used for real E1 experiments.")
    print("[E1] Placeholder pipeline finished (see logs/results when implemented).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
