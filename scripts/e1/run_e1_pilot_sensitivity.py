#!/usr/bin/env python3
"""
E1 Pilot 敏感性：多 top_k、多 step 切分模式，比较 CPTP 集合 Jaccard 与密度变化。

读取 ``configs/e1/e1_pilot.yaml``，写出 segmented / rollouts / bifurcation 子目录及 ``sensitivity_report.json``。

示例：
  PYTHONPATH=src python scripts/e1/run_e1_pilot_sensitivity.py
  PYTHONPATH=src python scripts/e1/run_e1_pilot_sensitivity.py --config configs/e1/e1_pilot.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e1.evaluation.bifurcation_labeler import build_label_row_from_rollout_dict  # noqa: E402
from e1.evaluation.pilot_sensitivity import (  # noqa: E402
    bifurcation_agreement_by_sample_step,
    cptp_key_set_from_bifurcation_rows,
    cptp_prefix_key_set_from_bifurcation_rows,
    jaccard_with_sizes,
    pairwise_jaccard_details_for_topk,
    pairwise_jaccard_for_topk,
)
from e1.evaluation.bifurcation_labeler import load_main_trajectory_index  # noqa: E402
from shared.model.model_service import ModelService  # noqa: E402
from shared.perturbation.candidate_step_generator import generate_candidate_steps_at_index  # noqa: E402
from shared.perturbation.rollout_generator import collect_rollouts_for_step  # noqa: E402
from shared.segmentation.step_segmenter import SegmentMode, add_parsed_steps_to_record  # noqa: E402


def _resolve(p: str | Path) -> Path:
    x = Path(p)
    if x.is_absolute():
        return x
    return (_ROOT / x).resolve()


def _load_config(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("配置根应为 mapping")
    return raw


def run_combo(
    *,
    segmented_rows: list[dict],
    main_index: dict[str, dict],
    step_indices: list[int],
    top_k: int,
    model: ModelService,
    rollout_max_tokens: int,
    rollout_root: Path,
) -> list[dict[str, object]]:
    """对一组已切分样本跑候选 + rollout + bifurcation 行。"""
    bifurcation_rows: list[dict[str, object]] = []
    rollout_root.mkdir(parents=True, exist_ok=True)

    for row in segmented_rows:
        sid = str(row.get("sample_id", ""))
        parsed = row.get("parsed_steps") or []
        main_row = main_index.get(sid)
        q = str(row.get("question", ""))
        pr = str(row.get("prompt") or row.get("original_prompt") or "")

        for step_index in step_indices:
            if step_index < 0 or step_index >= len(parsed):
                continue
            cand_out = generate_candidate_steps_at_index(
                question=q,
                original_prompt=pr,
                parsed_steps=parsed,
                current_step_index=step_index,
                model=model,
                top_k=top_k,
            )
            cands = cand_out.get("candidates") or []
            if not cands:
                continue
            rec = collect_rollouts_for_step(
                sample_id=sid,
                step_index=step_index,
                question=q,
                original_prompt=pr,
                gold_answer_normalized=str(
                    main_row.get("gold_answer_normalized")
                    or main_row.get("gold_answer")
                    or ""
                ).strip()
                if main_row
                else "",
                parsed_steps=parsed,
                candidates=cands,
                model=model,
                max_tokens=rollout_max_tokens,
                step_selection_strategy="explicit_indices",
                step_selection_params={"step_indices": step_indices, "top_k": top_k},
                usable_step_indices=None,
                selected_step_indices=step_indices,
            )
            step_id = int(rec["step_id"])
            sample_dir = rollout_root / sid
            sample_dir.mkdir(parents=True, exist_ok=True)
            fp = sample_dir / f"step_{step_id:04d}.json"
            fp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

            label = build_label_row_from_rollout_dict(rec, main_trajectory_row=main_row)
            bifurcation_rows.append(label)

    return bifurcation_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="E1 pilot 敏感性（top_k / step 粒度）")
    ap.add_argument("--config", type=Path, default=_ROOT / "configs" / "e1" / "e1_pilot.yaml")
    args = ap.parse_args()

    cfg_path = _resolve(args.config)
    if not cfg_path.is_file():
        print(f"配置不存在: {cfg_path}", file=sys.stderr)
        return 1

    cfg = _load_config(cfg_path)
    paths = cfg.get("paths") or {}
    sens = cfg.get("sensitivity") or {}
    model_cfg = cfg.get("model") or {}

    main_jsonl = _resolve(paths.get("main_trajectory_jsonl", "outputs/main_trajectories/main_test.jsonl"))
    out_root = _resolve(paths.get("output_root", "outputs/e1_pilot_sensitivity"))

    segment_modes: list[str] = list(sens.get("segment_modes") or ["newline"])
    top_k_values: list[int] = [int(x) for x in (sens.get("top_k_values") or [2, 3, 5])]
    step_indices: list[int] = [int(x) for x in (sens.get("step_indices") or [2])]
    max_tok_step = int(sens.get("max_tokens_per_step", 50))
    rollout_max = int(sens.get("rollout_max_tokens", 2048))
    ref_k = int(sens.get("reference_top_k_for_mode_comparison", 3))

    model_id = int(model_cfg.get("model_id", 3))
    models_json = model_cfg.get("models_json")
    models_path = _resolve(models_json) if models_json else None

    if not main_jsonl.is_file():
        print(f"主轨迹不存在: {main_jsonl}", file=sys.stderr)
        return 1

    main_lines = [ln for ln in main_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    main_rows_base = [json.loads(ln) for ln in main_lines]
    main_index = load_main_trajectory_index(main_jsonl)

    svc = ModelService(config_path=models_path, model_id=model_id)
    print(f"[model_id={svc.model_id}] {svc.url}", file=sys.stderr)

    report: dict = {
        "config_path": str(cfg_path),
        "segment_modes": segment_modes,
        "top_k_values": top_k_values,
        "step_indices": step_indices,
        "by_segment_mode": {},
        "cptp_density_by_mode_and_top_k": {},
        "jaccard_cptp_sets_same_mode_different_top_k": {},
        "jaccard_pair_details_same_mode_different_top_k": {},
        "cptp_density_reference_top_k_across_modes": {},
        "reference_top_k_for_mode_comparison": ref_k,
        "cross_mode_bifurcation_agreement_at_ref_top_k": {},
        "cross_mode_cptp_prefix_jaccard_at_ref_top_k": {},
    }

    all_bifurcation_by_mode: dict[str, dict[int, list[dict]]] = {}

    for mode in segment_modes:
        if mode not in ("newline", "newline_plus_sentence_split"):
            print(f"未知 segment_mode: {mode}，跳过", file=sys.stderr)
            continue
        sm: SegmentMode = mode  # type: ignore[assignment]

        segmented: list[dict] = []
        for r in main_rows_base:
            segmented.append(
                add_parsed_steps_to_record(
                    dict(r),
                    max_tokens_per_step=max_tok_step,
                    mode=sm,
                )
            )

        seg_dir = out_root / "segmented" / mode
        seg_dir.mkdir(parents=True, exist_ok=True)
        seg_jsonl = seg_dir / "main.jsonl"
        with seg_jsonl.open("w", encoding="utf-8") as f:
            for r in segmented:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"写出 {seg_jsonl}", file=sys.stderr)

        cptp_sets_by_top_k: dict[int, set] = {}
        densities: dict[str, float] = {}
        bifurcation_by_k: dict[int, list[dict]] = {}

        for k in top_k_values:
            roll_root = out_root / "rollouts" / mode / f"k{k}"
            rows_b = run_combo(
                segmented_rows=segmented,
                main_index=main_index,
                step_indices=step_indices,
                top_k=k,
                model=svc,
                rollout_max_tokens=rollout_max,
                rollout_root=roll_root,
            )
            bifur_path = out_root / "bifurcation" / f"{mode}_k{k}.jsonl"
            bifur_path.parent.mkdir(parents=True, exist_ok=True)
            with bifur_path.open("w", encoding="utf-8") as f:
                for row in rows_b:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"写出 {bifur_path} ({len(rows_b)} 行)", file=sys.stderr)

            n = len(rows_b)
            n_cptp = sum(1 for x in rows_b if int(x.get("bifurcation_label", 0)) == 1)
            dens = (n_cptp / n) if n else 0.0
            densities[f"k{k}"] = dens
            report["cptp_density_by_mode_and_top_k"][f"{mode}_k{k}"] = dens
            cptp_sets_by_top_k[k] = cptp_key_set_from_bifurcation_rows(rows_b)  # type: ignore[arg-type]
            bifurcation_by_k[k] = rows_b

        jacc = pairwise_jaccard_for_topk(cptp_sets_by_top_k)  # type: ignore[arg-type]
        report["jaccard_cptp_sets_same_mode_different_top_k"][mode] = jacc
        report["jaccard_pair_details_same_mode_different_top_k"][mode] = (
            pairwise_jaccard_details_for_topk(cptp_sets_by_top_k)  # type: ignore[arg-type]
        )

        report["by_segment_mode"][mode] = {
            "cptp_density_by_top_k": densities,
            "jaccard_between_top_k": jacc,
            "segmented_jsonl": str(seg_jsonl),
        }

        all_bifurcation_by_mode[mode] = bifurcation_by_k

        if ref_k in top_k_values and ref_k in bifurcation_by_k:
            n = len(bifurcation_by_k[ref_k])
            n_cptp = sum(1 for x in bifurcation_by_k[ref_k] if int(x.get("bifurcation_label", 0)) == 1)
            report["cptp_density_reference_top_k_across_modes"][mode] = (n_cptp / n) if n else 0.0
        elif ref_k not in top_k_values:
            report.setdefault("warnings", []).append(
                f"reference_top_k_for_mode_comparison={ref_k} 不在 top_k_values 中，已跳过跨模式密度对比。"
            )

    valid_modes = [m for m in segment_modes if m in all_bifurcation_by_mode]
    if ref_k in top_k_values and len(valid_modes) >= 2:
        cptp_fp_by_mode: dict[str, set] = {}
        for m in valid_modes:
            rows_ref = all_bifurcation_by_mode[m].get(ref_k) or []
            cptp_fp_by_mode[m] = cptp_prefix_key_set_from_bifurcation_rows(rows_ref)

        for i, m1 in enumerate(valid_modes):
            rows1 = all_bifurcation_by_mode[m1].get(ref_k) or []
            for m2 in valid_modes[i + 1 :]:
                rows2 = all_bifurcation_by_mode[m2].get(ref_k) or []
                pair_key = f"{m1}_vs_{m2}"
                report["cross_mode_bifurcation_agreement_at_ref_top_k"][pair_key] = (
                    bifurcation_agreement_by_sample_step(rows1, rows2)
                )
                a_fp = cptp_fp_by_mode[m1]
                b_fp = cptp_fp_by_mode[m2]
                jw = jaccard_with_sizes(a_fp, b_fp)
                report["cross_mode_cptp_prefix_jaccard_at_ref_top_k"][pair_key] = {
                    "reference_top_k": ref_k,
                    "jaccard": jw["jaccard"],
                    "size_a": jw["size_a"],
                    "size_b": jw["size_b"],
                    "intersection": jw["intersection"],
                    "union": jw["union"],
                    "note": (
                        "CPTP 集合键为 (sample_id, prefix_fingerprint)；"
                        "与 step_index 键的跨模式 Jaccard 相比，更反映分叉点前前缀一致时的集合重合。"
                    ),
                }
    elif ref_k not in top_k_values:
        pass
    elif len(valid_modes) < 2:
        report.setdefault("notes", []).append(
            "segment_modes 少于 2 个，已跳过 cross_mode_bifurcation_agreement 与 prefix Jaccard。"
        )

    out_report = out_root / "sensitivity_report.json"
    out_root.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告 -> {out_report}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
