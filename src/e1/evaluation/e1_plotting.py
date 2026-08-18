"""
E1：基于 ``compute_e1_summary`` 结果的基础图表（matplotlib）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _ensure_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("绘图需要 matplotlib，请安装: pip install matplotlib") from e
    return plt


def render_e1_figures(summary: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """
    在 ``out_dir/figures`` 下写出 PNG。

    返回写出文件路径列表。
    """
    plt = _ensure_matplotlib()
    out = Path(out_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1) CPTP density 柱状图
    dens = summary.get("cptp_density")
    if dens is not None:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.bar(["CPTP density"], [float(dens)], color="steelblue", width=0.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("fraction of steps")
        ax.set_title("CPTP density (bifurcation_label=1 / all steps)")
        fig.tight_layout()
        fp = out / "cptp_density.png"
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(fp)

    # 2) 每题 CPTP 个数直方图
    hist = summary.get("cptp_count_histogram") or {}
    if hist:
        keys = sorted(int(k) for k in hist.keys())
        vals = [int(hist[str(k)]) for k in keys]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar([str(k) for k in keys], vals, color="coral", edgecolor="black", linewidth=0.5)
        ax.set_xlabel("CPTP count per sample")
        ax.set_ylabel("number of samples")
        ax.set_title("Distribution of CPTP counts per question")
        fig.tight_layout()
        fp = out / "cptp_count_per_sample_histogram.png"
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(fp)

    # 3) CPTP 位置分布（标准归一化：step_index / max(total_steps - 1, 1)）
    pos = summary.get("cptp_normalized_positions") or []
    if pos:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist([float(x) for x in pos], bins=min(20, max(5, len(pos))), color="seagreen", edgecolor="white")
        ax.set_xlabel("step_index / max(total_steps - 1, 1)")
        ax.set_ylabel("count (CPTP steps)")
        ax.set_title("Normalized position of CPTP steps")
        ax.set_xlim(0, 1.05)
        fig.tight_layout()
        fp = out / "cptp_position_histogram.png"
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(fp)

    # 4) 有/无 CPTP 样本的最终错误率对比（仅绘制有定义的组）
    ra = summary.get("final_wrong_rate_samples_with_any_cptp")
    rn = summary.get("final_wrong_rate_samples_with_no_cptp")
    labels: list[str] = []
    vals: list[float] = []
    colors_list: list[str] = []
    if ra is not None:
        labels.append("≥1 CPTP / sample")
        vals.append(float(ra))
        colors_list.append("#e74c3c")
    if rn is not None:
        labels.append("no CPTP / sample")
        vals.append(float(rn))
        colors_list.append("#3498db")
    if labels:
        fig, ax = plt.subplots(figsize=(5, 4))
        x = list(range(len(labels)))
        ax.bar(x, vals, color=colors_list, width=0.55, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_ylabel("final answer wrong rate")
        ax.set_ylim(0, 1.05)
        ax.set_title("Wrong rate: samples with vs without any CPTP")
        fig.tight_layout()
        fp = out / "wrong_rate_with_vs_without_cptp.png"
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(fp)

    return written


def render_cptp_position_figures(position_summary: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """
    CPTP 位置分布相关基础图，写到 ``out_dir/plots`` 下：

    - ``cptp_position_hist.png``：CPTP 归一化位置直方图
    - ``first_cptp_correct_vs_wrong.png``：correct vs wrong 的 first CPTP 均值对比
    """
    plt = _ensure_matplotlib()
    out = Path(out_dir) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    pos = position_summary.get("cptp_position_distribution") or []
    if pos:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist([float(x) for x in pos], bins=min(20, max(5, len(pos))), color="seagreen", edgecolor="white")
        ax.set_xlabel("step_index / max(total_steps - 1, 1)")
        ax.set_ylabel("count (CPTP steps)")
        ax.set_title("CPTP normalized position distribution")
        ax.set_xlim(0, 1.05)
        fig.tight_layout()
        fp = out / "cptp_position_hist.png"
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(fp)

    mc = position_summary.get("mean_first_cptp_pos_correct")
    mw = position_summary.get("mean_first_cptp_pos_wrong")
    labels: list[str] = []
    vals: list[float] = []
    colors_list: list[str] = []
    if mc is not None:
        labels.append("correct")
        vals.append(float(mc))
        colors_list.append("#2ecc71")
    if mw is not None:
        labels.append("wrong")
        vals.append(float(mw))
        colors_list.append("#e74c3c")
    if labels:
        fig, ax = plt.subplots(figsize=(5, 4))
        x = list(range(len(labels)))
        ax.bar(x, vals, color=colors_list, width=0.55, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("mean first CPTP normalized position")
        ax.set_ylim(0, 1.05)
        ax.set_title("First CPTP position: correct vs wrong")
        fig.tight_layout()
        fp = out / "first_cptp_correct_vs_wrong.png"
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(fp)

    return written


def render_position_bin_rate_figure(position_bins_summary: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """
    在 ``out_dir/plots`` 下输出 ``cptp_rate_by_position_bin.png``：
    weak CPTP rate 与 flip-strong rate 按 early/middle/late 三桶。
    """
    plt = _ensure_matplotlib()
    out = Path(out_dir) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    bins = position_bins_summary.get("bins") or []
    if not bins:
        return written

    labels = [str(b.get("bin", "")) for b in bins]
    weak_rates: list[float] = []
    flip_rates: list[float] = []
    for b in bins:
        wr = b.get("weak_cptp_rate_in_bin")
        fr = b.get("flip_strong_rate_in_bin")
        weak_rates.append(float(wr) if wr is not None else 0.0)
        flip_rates.append(float(fr) if fr is not None else 0.0)

    x = list(range(len(labels)))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - w / 2 for i in x], weak_rates, width=w, label="weak CPTP rate", color="steelblue")
    ax.bar([i + w / 2 for i in x], flip_rates, width=w, label="flip-strong v1 rate", color="darkorange")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("rate (within bin)")
    ax.set_ylim(0, 1.05)
    ax.set_title("CPTP rates by normalized position bin (denominator = tested steps in bin)")
    ax.legend()
    fig.tight_layout()
    fp = out / "cptp_rate_by_position_bin.png"
    fig.savefig(fp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(fp)
    return written


def render_step_index_exposure_figure(exposure_summary: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """
    在 ``out_dir/plots`` 下输出 ``cptp_rate_by_step_index.png``。
    """
    plt = _ensure_matplotlib()
    out = Path(out_dir) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    rows = exposure_summary.get("by_index") or []
    if not rows:
        return written

    labels = [str(r["step_index"]) for r in rows]
    weak_rates = [float(r["weak_cptp_rate"]) if r.get("weak_cptp_rate") is not None else 0.0 for r in rows]
    flip_rates = [float(r["flip_strong_rate"]) if r.get("flip_strong_rate") is not None else 0.0 for r in rows]

    x = list(range(len(labels)))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.4), 4))
    ax.bar([i - w / 2 for i in x], weak_rates, width=w, label="weak CPTP rate", color="seagreen")
    ax.bar([i + w / 2 for i in x], flip_rates, width=w, label="flip-strong v1 rate", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel("absolute step_index (see caveat in summary_step_index_exposure.json)")
    ax.set_ylabel("rate (within step_index)")
    ax.set_ylim(0, 1.05)
    ax.set_title("CPTP rates by tested step_index")
    ax.legend()
    fig.tight_layout()
    fp = out / "cptp_rate_by_step_index.png"
    fig.savefig(fp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(fp)
    return written
