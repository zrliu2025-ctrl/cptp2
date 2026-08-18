"""
E1 流水线：data → perturbation → generation → segmentation → evaluation → 写 results。

当前为占位串联，便于扩展。
"""
from __future__ import annotations

from pathlib import Path

from cptp_e1.data import loader as data_loader
from cptp_e1.evaluation import metrics as eval_metrics
from cptp_e1.generation import runner as gen_runner
from cptp_e1.perturbation import noise as perturb
from cptp_e1.segmentation import segments as seg
from cptp_e1.utils import logging_utils


def run_e1_placeholder(cfg: dict, project_root: Path) -> None:
    """读取配置，跑通占位步骤，写一条日志。"""
    paths_cfg = cfg.get("paths") or {}
    log_dir = project_root / paths_cfg.get("logs_dir", "logs")
    logging_utils.setup_file_log(log_dir / "e1_run.log")

    _ = data_loader.load_split_placeholder("data/placeholder.jsonl")
    prompt = "E1 placeholder prompt"
    prompt = perturb.maybe_perturb(prompt, cfg)
    out = gen_runner.run_generation(prompt, cfg)
    segments = seg.segment_placeholder(out)
    scores = eval_metrics.score_placeholder(segments)

    results_dir = project_root / paths_cfg.get("results_dir", "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    stub_path = results_dir / "e1_stub_summary.txt"
    stub_path.write_text(f"segments={len(segments)} scores={scores}\n", encoding="utf-8")
