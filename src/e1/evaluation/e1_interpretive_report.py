"""
从 ``run_e1_statistics`` 产出的 ``report`` 字典（与 ``report.json`` 同构）生成
面向研究者的解读型 Markdown（英文），不改动统计算法。
"""

from __future__ import annotations

from typing import Any


def _f(x: Any, *, nd: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        if x != x:  # NaN
            return "—"
        return f"{x:.{nd}f}".rstrip("0").rstrip(".")
    return str(x)


def _pct(x: Any) -> str:
    if x is None:
        return "not available (missing sample-level summary or insufficient data)"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return f"{100.0 * v:.2f}%"


def _overall_verdict(
    *,
    total_cptp: int,
    n_samples: int,
    samples_with_any: int,
    weak_density: float | None,
    flip_steps: int,
    wr_has: Any,
    wr_no: Any,
) -> str:
    """审慎的一句话总结，不夸大。"""
    if total_cptp <= 0 or samples_with_any <= 0:
        return (
            "This run does **not** provide evidence for weak CPTP under the tested steps; "
            "E1 existence claims are **not** supported by these numbers alone."
        )
    if n_samples >= 20 and samples_with_any >= 5 and (weak_density or 0) >= 0.05 and flip_steps > 0:
        return (
            "This run provides **moderate, preliminary** evidence consistent with E1: "
            "weak CPTP appears at non-trivial density on tested steps, and flip-based strong CPTP steps are observed."
        )
    if samples_with_any >= 1:
        return (
            "This run provides **preliminary** support for E1: weak CPTP is observed, but the scale of evidence "
            "is limited; conclusions should be treated as tentative until sensitivity checks are added."
        )
    return "Evidence strength is **unclear** from this run alone; interpret cautiously."


def render_interpretive_report_md(report: dict[str, Any]) -> str:
    """
    生成 ``report.md`` 全文（英文）。输入为与 ``report.json`` 相同的顶层结构：
    ``run_id``, ``generated_at_utc``, ``input_files``, ``config_path``, ``out_dir``, ``aliases``, ``raw``。
    """
    raw = report.get("raw") or {}
    s = raw.get("summary") or {}
    ss = raw.get("summary_sample_level")
    sp = raw.get("summary_position") or {}
    sf = raw.get("summary_flip_metrics") or {}
    aliases = report.get("aliases") or {}

    run_id = report.get("run_id", "")
    gen_at = report.get("generated_at_utc", "")
    out_dir = report.get("out_dir", "")
    cfg = report.get("config_path")
    inputs = report.get("input_files") or {}
    step_sel = report.get("step_selection")
    cov_raw = raw.get("summary_coverage") or {}
    pos_bins_raw = raw.get("summary_position_bins") or {}
    step_exp_raw = raw.get("summary_step_index_exposure") or {}

    n_samples = ss.get("total_samples") if isinstance(ss, dict) else None
    if n_samples is None:
        n_samples = s.get("n_samples")

    tested = s.get("tested_step_records", s.get("n_step_records"))
    denom_key = s.get("cptp_density_denominator", "tested_step_records")
    total_cptp = int(s.get("total_cptp_steps") or 0)
    weak_density = s.get("cptp_density")
    if weak_density is None:
        weak_density = aliases.get("cptp_weak_density_over_tested_steps")

    samples_with_any = ss.get("samples_with_any_cptp") if isinstance(ss, dict) else None
    if samples_with_any is None:
        samples_with_any = aliases.get("samples_with_any_cptp")

    sample_cptp_rate = ss.get("sample_cptp_rate") if isinstance(ss, dict) else None

    wr_has = ss.get("wrong_rate_given_has_cptp") if isinstance(ss, dict) else None
    wr_no = ss.get("wrong_rate_given_no_cptp") if isinstance(ss, dict) else None
    if wr_has is None:
        wr_has = aliases.get("wrong_rate_given_has_cptp")
    if wr_no is None:
        wr_no = aliases.get("wrong_rate_given_no_cptp")

    avg_c_correct = ss.get("avg_cptp_count_in_correct_samples") if isinstance(ss, dict) else None
    avg_c_wrong = ss.get("avg_cptp_count_in_wrong_samples") if isinstance(ss, dict) else None

    flip_steps = sf.get("cptp_flip_strong_steps_v1")
    if flip_steps is None:
        flip_steps = sf.get("cptp_strong_steps", 0)
    flip_density = sf.get("cptp_flip_strong_density_v1")
    if flip_density is None:
        flip_density = sf.get("cptp_strong_density")

    w_induce = sf.get("wrong_inducing_step_count")
    w_correct = sf.get("correcting_step_count")

    mean_all = sp.get("mean_first_cptp_pos_all")
    mean_corr = sp.get("mean_first_cptp_pos_correct")
    mean_wrong = sp.get("mean_first_cptp_pos_wrong")
    pos_def = sp.get("normalized_step_position_definition") or (
        s.get("normalized_step_position_definition")
        or "step_index / max(total_steps - 1, 1)"
    )

    cfg_line = (
        "No separate YAML config path was recorded for this statistics run (`config_path` is null)."
        if cfg is None
        else f"`{cfg}`"
    )

    # Executive summary
    exec_lines = [
        f"This run summarizes **{n_samples}** evaluated samples and **{tested}** tested step records "
        f"(rows in the bifurcation JSONL). **CPTP density** is computed over **`{denom_key}`**, "
        f"i.e. **not** over all reasoning steps in every trajectory.",
        f"Weak CPTP (bifurcation at a tested step) appears **{total_cptp}** times at step level, "
        f"corresponding to a density of **{_f(weak_density)}** over tested steps.",
        f"At the sample level, **{samples_with_any}** samples exhibit at least one weak CPTP step.",
        f"Flip-based strong CPTP (v1) counts **{int(flip_steps or 0)}** steps at "
        f"density **{_f(flip_density)}** over tested step records.",
    ]
    if wr_has is not None and wr_no is not None:
        exec_lines.append(
            f"Final-answer wrong rate is **{_pct(wr_has)}** among samples with any CPTP vs **{_pct(wr_no)}** "
            f"among samples without CPTP; the gap is large enough to warrant caution but not a causal claim."
        )
    else:
        exec_lines.append(
            "Sample-level wrong-rate conditional on CPTP is **not available** (missing main trajectory or "
            "sample-level block); do not interpret failure association from this report alone."
        )
    if mean_all is not None:
        exec_lines.append(
            f"The mean normalized position of the **first** CPTP step (when defined) is **{_f(mean_all)}** "
            f"on scale `{pos_def}` (0≈start of reasoning, 1≈end)."
        )
    else:
        exec_lines.append(
            "Mean first CPTP position is **not defined** for this run (no CPTP steps or insufficient data)."
        )
    exec_lines.append(
        "**Overall:** "
        + _overall_verdict(
            total_cptp=total_cptp,
            n_samples=int(n_samples or 0),
            samples_with_any=int(samples_with_any or 0),
            weak_density=float(weak_density) if weak_density is not None else None,
            flip_steps=int(flip_steps or 0),
            wr_has=wr_has,
            wr_no=wr_no,
        )
    )

    # Section 3 helper text
    def _block_scale() -> list[str]:
        return [
            f"- **`n_samples`**: **{_f(n_samples)}** — number of distinct `sample_id` values represented in the bifurcation JSONL.",
            f"- **`tested_step_records`**: **{_f(tested)}** — one row per (sample, step) tested in this run; **this is the denominator for weak CPTP density**, not the count of all reasoning steps.",
            f"- **`cptp_density_denominator`**: **`{denom_key}`** — always interpret weak CPTP density as “per tested step record”, not “per full reasoning trace”.",
        ]

    def _block_existence() -> list[str]:
        return [
            f"- **`total_cptp_steps`**: **{total_cptp}** — count of step records with `bifurcation_label==1` (weak CPTP).",
            f"- **`cptp_weak_density_over_tested_steps`**: **{_f(weak_density)}** — `total_cptp_steps / tested_step_records`.",
            f"- **`samples_with_any_cptp`**: **{_f(samples_with_any)}** — how many samples show ≥1 weak CPTP step.",
            "**Interpretation this run:** "
            + (
                "Weak CPTP is observed at both step and sample level; it is not a single isolated artifact."
                if (total_cptp > 0 and (samples_with_any or 0) >= 2)
                else (
                    "Weak CPTP is observed but sparse; treat as exploratory."
                    if total_cptp > 0
                    else "No weak CPTP in this run’s tested steps."
                )
            ),
        ]

    def _block_fate() -> list[str]:
        return [
            f"- **`cptp_flip_strong_steps_v1`**: **{int(flip_steps or 0)}** — steps where flip-based strong v1 holds (see protocol note below).",
            f"- **`wrong_inducing_step_count`**: **{_f(w_induce)}** — tested steps where a candidate path flips from correct main path to incorrect.",
            f"- **`correcting_step_count`**: **{_f(w_correct)}** — tested steps where a candidate flips from incorrect main path to correct.",
            "**Interpretation this run:** "
            + (
                "Non-zero flip-based strong counts suggest that some bifurcations are tied to **answer fate**, not only superficial formatting."
                if int(flip_steps or 0) > 0
                else "No flip-based strong steps; bifurcations may still be weak-only or label-only."
            ),
        ]

    def _block_error_pos() -> list[str]:
        wr_note = (
            "Rates are available from the main trajectory + sample-level summary."
            if wr_has is not None and wr_no is not None
            else "**Not available** — sample-level summary was skipped (e.g. missing main trajectory JSONL)."
        )
        lines = [
            f"- **`wrong_rate_given_has_cptp`**: **{_f(wr_has) if wr_has is not None else '—'}** — wrong rate among samples with ≥1 CPTP. {wr_note}",
            f"- **`wrong_rate_given_no_cptp`**: **{_f(wr_no) if wr_no is not None else '—'}** — wrong rate among samples with no CPTP.",
            f"- **`avg_cptp_count_in_correct_samples`**: **{_f(avg_c_correct)}** — mean CPTP count per sample when the main trajectory is correct.",
            f"- **`avg_cptp_count_in_wrong_samples`**: **{_f(avg_c_wrong)}** — mean CPTP count when the main trajectory is wrong.",
            f"- **`mean_first_cptp_pos_correct` | `mean_first_cptp_pos_wrong` | `mean_first_cptp_pos_all`**: "
            f"**{_f(mean_corr)}** / **{_f(mean_wrong)}** / **{_f(mean_all)}** — normalized position of first CPTP using `{pos_def}`.",
            "**Interpretation this run:** "
            + (
                "Wrong samples carry more CPTP steps on average; first CPTP may appear earlier in wrong samples."
                if avg_c_wrong is not None
                and avg_c_correct is not None
                and float(avg_c_wrong) > float(avg_c_correct)
                else "Association between CPTP and final error should be read descriptively (no causality)."
            ),
        ]
        return lines

    # Key metrics table
    table_rows = [
        ("scale", "total_samples", n_samples, "Number of samples represented in bifurcation rows."),
        ("scale", "tested_step_records", tested, "Rows in bifurcation JSONL; density denominator for weak CPTP."),
        ("weak CPTP", "total_cptp_steps", total_cptp, "Step-level weak CPTP count (bifurcation_label==1)."),
        ("weak CPTP", "cptp_weak_density_over_tested_steps", weak_density, "total_cptp_steps / tested_step_records."),
        ("weak CPTP", "samples_with_any_cptp", samples_with_any, "Samples with at least one weak CPTP step."),
        ("weak CPTP", "sample_cptp_rate", sample_cptp_rate, "Fraction of samples with any CPTP."),
        ("error", "wrong_rate_given_has_cptp", wr_has, "Wrong rate when main trajectory has ≥1 CPTP (null if N/A)."),
        ("error", "wrong_rate_given_no_cptp", wr_no, "Wrong rate when main trajectory has no CPTP."),
        ("error", "avg_cptp_count_in_correct_samples", avg_c_correct, "Mean CPTP count among correct main trajectories."),
        ("error", "avg_cptp_count_in_wrong_samples", avg_c_wrong, "Mean CPTP count among wrong main trajectories."),
        ("flip strong v1", "cptp_flip_strong_steps_v1", flip_steps, "Flip-based strong CPTP count (not protocol strong)."),
        ("flip strong v1", "cptp_flip_strong_density_v1", flip_density, "flip strong steps / tested_step_records."),
        ("fate flip", "wrong_inducing_step_count", w_induce, "Steps where flip correct→wrong exists."),
        ("fate flip", "correcting_step_count", w_correct, "Steps where flip wrong→correct exists."),
        ("position", "mean_first_cptp_pos_all", mean_all, "Mean first CPTP position (all samples with defined first)."),
        ("position", "mean_first_cptp_pos_correct", mean_corr, "Mean first CPTP position when main is correct."),
        ("position", "mean_first_cptp_pos_wrong", mean_wrong, "Mean first CPTP position when main is wrong."),
    ]

    lines_md = [
        "# E1 Experimental Report",
        "",
        "## 1. Title and run information",
        "",
        f"- **run_id**: `{run_id}`",
        f"- **generated_at_utc**: `{gen_at}`",
        f"- **out_dir**: `{out_dir}`",
        "- **input_files**:",
        f"  - `bifurcation_jsonl`: `{inputs.get('bifurcation_jsonl', '')}`",
        f"  - `segmented_jsonl`: `{inputs.get('segmented_jsonl', '')}`",
        f"  - `main_trajectory_jsonl`: `{inputs.get('main_trajectory_jsonl') or 'null'}`",
        f"- **step_selection**: `{step_sel}`" if step_sel is not None else "- **step_selection**: not recorded",
        f"- **config_path**: {cfg_line}",
        "",
        "## 2. Executive Summary",
        "",
        *exec_lines,
        "",
        "## 3. How to Read This Report",
        "",
        "### 3.1 Scale of this run",
        "",
        *_block_scale(),
        "",
        "### 3.2 Existence of CPTP",
        "",
        *_block_existence(),
        "",
        "### 3.3 Fate sensitivity",
        "",
        *_block_fate(),
        "",
        "### 3.4 Relation to final error and position",
        "",
        *_block_error_pos(),
        "",
        "### 3.5 Protocol note: strong definitions",
        "",
        "- **`cptp_strong` in `docs/e1_protocol.md`** follows the **protocol** definition (answer-set vs main-path).",
        "- **`cptp_flip_strong_v1`** in this codebase is **flip-based** (bifurcation + deviation + fate flip). **Do not conflate** the two in writing or in paper claims.",
        "",
        "## 4. Key Metrics Table",
        "",
        "| category | metric | value | interpretation |",
        "|---|---|---|---|",
    ]
    for cat, metric, val, interp in table_rows:
        lines_md.append(f"| {cat} | `{metric}` | {_f(val)} | {interp} |")

    lines_md += [
        "",
        "## 5. Detailed Interpretation",
        "",
        "### 5.1 Does this run support the existence of CPTP?",
        "",
        "**Weak CPTP:** "
        + (
            f"Yes — **{total_cptp}** step-level records show `bifurcation_label==1`, spread across **{samples_with_any}** samples."
            if total_cptp > 0
            else "No — zero weak CPTP steps on the tested subset."
        )
        + " Evidence strength is **descriptive** only; it does not prove a universal CPTP law.",
        "",
        "### 5.2 Do CPTP steps change the fate of reasoning?",
        "",
        f"Flip-based strong CPTP (v1) appears on **{int(flip_steps or 0)}** steps. "
        f"`wrong_inducing_step_count` = **{_f(w_induce)}** and `correcting_step_count` = **{_f(w_correct)}** "
        "indicate directional sensitivity of candidate rollouts relative to the main path. "
        + (
            "With non-zero flip-based strong counts, some bifurcations act more like **fate-relevant** branch points than pure formatting noise."
            if int(flip_steps or 0) > 0
            else "No flip-based strong steps; bifurcations may still be weak-only."
        ),
        "",
        "### 5.3 Are CPTPs associated with final failure?",
        "",
        (
            (
                f"Conditional wrong rates: **{_pct(wr_has)}** (has CPTP) vs **{_pct(wr_no)}** (no CPTP). "
                f"Average CPTP counts: **{_f(avg_c_correct)}** (correct mains) vs **{_f(avg_c_wrong)}** (wrong mains). "
                "This is **association** on one run, not a causal statement."
            )
            if wr_has is not None and wr_no is not None and avg_c_correct is not None and avg_c_wrong is not None
            else "Sample-level conditional rates or averages are **not available**; skip association claims here."
        ),
        "",
        "### 5.4 Do CPTPs tend to appear early?",
        "",
        (
            f"Mean first CPTP position (all): **{_f(mean_all)}**; correct vs wrong: **{_f(mean_corr)}** vs **{_f(mean_wrong)}** "
            f"on `{pos_def}`. Lower values indicate earlier CPTP in the normalized step index."
            if mean_all is not None
            else "No mean first position — either no CPTP or no defined first CPTP."
        ),
        "",
        "## 6. What This Run Supports / Does Not Yet Support",
        "",
        "### 6.1 What this run supports",
        "",
    ]

    supports: list[str] = []
    if total_cptp > 0:
        supports.append("- Weak CPTP (operational bifurcation) can appear in **single-model** greedy rollouts on the tested steps.")
    if flip_steps and int(flip_steps) > 0:
        supports.append("- **Flip-based strong** CPTP (v1) can occur on **non-zero** test steps (not the same as protocol `cptp_strong`).")
    if wr_has is not None and wr_no is not None and float(wr_has) > float(wr_no):
        supports.append("- Higher final wrong rate is **associated** with samples that have at least one CPTP step on this run.")
    if avg_c_wrong is not None and avg_c_correct is not None and float(avg_c_wrong) > float(avg_c_correct):
        supports.append("- Wrong main trajectories carry **more** CPTP steps on average than correct ones (descriptive).")
    if mean_corr is not None and mean_wrong is not None and float(mean_wrong) < float(mean_corr):
        supports.append(
            "- First CPTP may appear **earlier** on **wrong** mains than on correct mains (lower normalized position; confirm in sensitivity)."
        )
    if not supports:
        supports.append("- **Limited** descriptive facts only; avoid strong claims beyond the printed numbers.")
    lines_md.extend(supports)

    lines_md += [
        "",
        "### 6.2 What this run does not yet fully establish",
        "",
        "- This is **not** a complete formal construction of CPTP in the paper sense; it is an **operational** pipeline.",
        "- **Robustness** across seeds, `top_k`, segmentation mode, and model endpoints is **not** established here.",
        "- **Protocol strong** vs **flip-based strong v1** must stay **separate** in claims and figures.",
        "- **Density** is over **tested step records**, not every reasoning step in the trajectory.",
        "",
        "## 7. Coverage and position-analysis notes",
        "",
        "### A. Full-trajectory coverage check",
        "",
        (
            (
                f"- **Tested vs usable (aggregate)**: `tested_step_records` = **{_f(cov_raw.get('tested_step_records'))}**, "
                f"`total_usable_steps_all_samples` = **{_f(cov_raw.get('total_usable_steps_all_samples'))}**, "
                f"so **`tested_step_coverage_ratio` = {_f(cov_raw.get('tested_step_coverage_ratio'))}** "
                f"(tested / all usable steps across samples)."
            )
            if cov_raw.get("total_usable_steps_all_samples") is not None
            else "- **Coverage summary** was not attached to this report (`summary_coverage` missing); re-run `run_e1_statistics.py` to generate it."
        ),
        (
            (
                f"- **Step selection observed**: `{cov_raw.get('step_selection_strategy_observed')}`. "
                f"Under `full_trajectory_coverage`: "
                f"`strategy_is_all` = **{_f(cov_raw.get('full_trajectory_coverage', {}).get('strategy_is_all'))}**, "
                f"`every_sample_tested_equals_usable` = **{_f(cov_raw.get('full_trajectory_coverage', {}).get('every_sample_tested_equals_usable'))}**, "
                f"`aggregate_tested_equals_aggregate_usable` = **{_f(cov_raw.get('full_trajectory_coverage', {}).get('aggregate_tested_equals_aggregate_usable'))}**."
            )
            if isinstance(cov_raw.get("full_trajectory_coverage"), dict)
            else ""
        ),
        (
            "- **Interpretation**: When `step_selection.strategy` is **`all`** and both per-sample and aggregate equality flags are **true**, "
            "this run’s bifurcation rows cover **all usable steps** (non-empty, non-`####` lines) for each evaluated sample; "
            "normalized-position summaries are then comparable to a full-trajectory probe **within this segmentation**."
            if (
                isinstance(cov_raw.get("full_trajectory_coverage"), dict)
                and cov_raw.get("full_trajectory_coverage", {}).get("strategy_is_all")
                and cov_raw.get("full_trajectory_coverage", {}).get("every_sample_tested_equals_usable")
                and cov_raw.get("full_trajectory_coverage", {}).get("aggregate_tested_equals_aggregate_usable")
            )
            else (
                "- **Interpretation**: If the run was **not** `step_selection=all`, or equality flags are **false**, "
                "position summaries reflect **only tested steps**; they should not be read as unbiased estimates over the entire reasoning chain."
                if cov_raw
                else ""
            )
        ),
        "",
        "### B. Position-distribution caveat",
        "",
        f"- **Sample size**: this report’s `n_samples` is **{_f(n_samples, nd=0)}**. Even with full usable-step coverage, "
        "trends in `summary_position_bins` / `mean_first_cptp_pos_*` are **pilot signals** only.",
        "- **Do not** treat bin-level rates or first-position means as stable population estimates without more questions and sensitivity checks.",
        (
            f"- **Absolute `step_index` exposure** (see `summary_step_index_exposure.json`): {step_exp_raw.get('caveat', 'Rates along absolute step indices depend on trajectory length distribution.')}"
            if step_exp_raw
            else "- **Absolute `step_index` exposure** tables were not attached; prefer normalized bins for cross-length comparisons."
        ),
        "",
        (
            f"- **Artifacts**: see `summary_coverage.json`, `per_sample_coverage.csv`, `summary_position_bins.json`, "
            f"`summary_step_index_exposure.json`, `per_sample_full_summary.csv`, and `cases_*.csv` under `{out_dir}`."
            if out_dir
            else "- **Artifacts**: see extended summary JSON/CSV files next to this report."
        ),
        "",
        "## 8. Final Conclusion",
        "",
        _overall_verdict(
            total_cptp=total_cptp,
            n_samples=int(n_samples or 0),
            samples_with_any=int(samples_with_any or 0),
            weak_density=float(weak_density) if weak_density is not None else None,
            flip_steps=int(flip_steps or 0),
            wr_has=wr_has,
            wr_no=wr_no,
        )
        + " Treat this as a **single-run** experimental report; use it to guide **hypotheses** and **sensitivity analysis**, not as final proof.",
        "",
    ]

    return "\n".join(lines_md)
