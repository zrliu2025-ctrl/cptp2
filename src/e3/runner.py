"""
E3 运行入口：加载配置、对齐 E2 test ``sample_id``、执行策略并落盘。

用法：
  python -m src.e3.runner --config configs/e3/e3_gsm8k_qwen9b_qwen27b.yaml --strategy probe_top1_once
  python -m src.e3.runner --config configs/e3/e3_gsm8k_qwen9b_qwen27b.yaml --strategies solo,random_once,probe_top1_once
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e1.generation.main_trajectory import build_main_trajectory_prompt  # noqa: E402
from e2.probe_model import load_sklearn_probe, resolve_feature_preset  # noqa: E402
from shared.data.gsm8k_loader import load_gsm8k  # noqa: E402
from shared.data.split_paths import default_e3_gsm8k_data_path, infer_split_for_e1_data_path  # noqa: E402
from shared.data.schema import (  # noqa: E402
    FIELD_GOLD_ANSWER_NORMALIZED,
    FIELD_QUESTION,
    FIELD_SAMPLE_ID,
    GSM8KSample,
)
from shared.model.model_service import ModelService  # noqa: E402
from shared.segmentation.step_segmenter import segment_raw_response  # noqa: E402

from e3.collaborator import DecodeConfig, run_full_collaborative, run_solo, run_trigger_once_then_continue  # noqa: E402
from e3.discovery import E2ArtifactPaths, discover_latest_gsm8k_e2, load_test_ids_from_path, load_test_sample_ids_from_resplit, parse_model_ref  # noqa: E402
from e3.metrics import flip_type_for, is_correct, rough_token_estimate, usage_to_int_pair  # noqa: E402
from e3.strategies import (  # noqa: E402
    StrategyName,
    TriggerSelection,
    boundary_hit,
    load_boundary_first_hit,
    load_fate_critical_first_hit,
    select_fixed_middle_once,
    select_heuristic_entropy_once,
    select_oracle_boundary_once,
    select_probe_top1_once,
    select_random_once,
)
from e3.strategies import _valid_trigger_indices  # noqa: E402


def _load_yaml_or_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError("读取 YAML 需要 PyYAML：pip install pyyaml") from e
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"配置根类型须为 dict: {path}")
    return data


def _samples_for_ids(all_test: list[GSM8KSample], ids: Sequence[str]) -> list[GSM8KSample]:
    by_id = {s[FIELD_SAMPLE_ID]: s for s in all_test}
    out: list[GSM8KSample] = []
    for sid in ids:
        if sid in by_id:
            out.append(by_id[sid])
    return out


def _resolve_output_root(cfg: dict[str, Any], project_root: Path) -> Path:
    out_root = Path(str(cfg.get("output_dir", "outputs/e3/gsm8k_qwen9b_qwen27b")))
    if not out_root.is_absolute():
        out_root = project_root / out_root
    return out_root


def export_eval_test_set(
    export_dir: Path,
    *,
    eval_samples: list[GSM8KSample],
    all_id_list: Sequence[str],
    n_matched_full: int,
    cfg: dict[str, Any],
    dataset_path: Path,
    e2paths: E2ArtifactPaths,
    test_id_source: str,
    strategies: list[StrategyName],
) -> None:
    """
    将本次实际评测用的样本落盘到独立目录，便于核对与复现。

    写出 ``manifest.json``、``test_sample_ids.txt``、``samples.jsonl``。
    """
    export_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "exported_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_split": str(cfg.get("data_split", "test")),
        "dataset_path": str(dataset_path.resolve()),
        "question_key": str(cfg.get("question_key", "question")),
        "max_samples": cfg.get("max_samples"),
        "n_ids_from_source": len(all_id_list),
        "n_matched_in_gsm8k_test": n_matched_full,
        "n_samples_this_run": len(eval_samples),
        "test_id_source": test_id_source,
        "e2_pipeline_run_root": str(e2paths.run_root.resolve()),
        "probe_resplit_path": str(e2paths.probe_resplit_path.resolve()),
        "strategies_this_run": list(strategies),
        "sample_ids_order": [s[FIELD_SAMPLE_ID] for s in eval_samples],
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (export_dir / "test_sample_ids.txt").write_text(
        "\n".join(manifest["sample_ids_order"]) + ("\n" if manifest["sample_ids_order"] else ""),
        encoding="utf-8",
    )
    with (export_dir / "samples.jsonl").open("w", encoding="utf-8") as f:
        for s in eval_samples:
            row = {
                "sample_id": s[FIELD_SAMPLE_ID],
                "question": s[FIELD_QUESTION],
                "gold_answer_normalized": s[FIELD_GOLD_ANSWER_NORMALIZED],
                "split": s.get("split", "test"),
                "dataset_name": s.get("dataset_name", "gsm8k"),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_boundary_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _resolve_e2_paths(cfg: dict[str, Any], project_root: Path) -> E2ArtifactPaths:
    disc = discover_latest_gsm8k_e2(project_root)
    e2 = dict(cfg.get("e2_artifacts") or {})
    pt_raw = e2.get("probe_train_dir") or (str(disc.e2_probe_train_dir) if disc else "")
    if not str(pt_raw).strip():
        raise FileNotFoundError(
            "未找到 GSM8K 流水线 manifest 且未配置 e2_artifacts.probe_train_dir；"
            "请指定 probe 训练目录或保留 outputs/pipeline_runs/*/pipeline_manifest.json。"
        )
    probe_train = Path(str(pt_raw))
    if not probe_train.is_absolute():
        probe_train = project_root / probe_train
    boundary = Path(
        str(
            cfg.get("boundary_labels_path")
            or e2.get("boundary_labels_path")
            or (disc.e2_boundary_labels if disc else "")
        )
    )
    if not boundary.is_absolute():
        boundary = project_root / boundary
    resplit = Path(str(e2.get("probe_resplit_path") or (disc.probe_resplit_path if disc else probe_train / "probe_dataset_resplit.jsonl")))
    if not resplit.is_absolute():
        resplit = project_root / resplit
    probe_model = Path(str(cfg.get("probe_model_path") or e2.get("probe_model_path") or (disc.probe_model_path if disc else probe_train / "probe_logreg.joblib")))
    if not probe_model.is_absolute():
        probe_model = project_root / probe_model
    run_root = Path(str(e2.get("pipeline_run_root") or (disc.run_root if disc else probe_train.parent.parent)))
    if not run_root.is_absolute():
        run_root = project_root / run_root
    probe_ds = Path(str(e2.get("probe_dataset_path") or (disc.e2_probe_dataset if disc else "")))
    if not probe_ds.is_absolute():
        probe_ds = project_root / probe_ds
    metrics = probe_train / "metrics.json"
    return E2ArtifactPaths(
        run_root=run_root,
        e2_probe_train_dir=probe_train,
        e2_probe_dataset=probe_ds,
        e2_boundary_labels=boundary,
        probe_model_path=probe_model,
        probe_resplit_path=resplit,
        metrics_path=metrics,
    )


def _build_trigger(
    strategy: StrategyName,
    *,
    step_texts: list[str],
    sample_id: str,
    rng: random.Random,
    pipeline: Any | None,
    feature_names: tuple[str, ...],
    boundary_rows: list[dict[str, Any]],
) -> TriggerSelection:
    n = len(step_texts)
    if strategy == "solo":
        return TriggerSelection(
            selected_step=None,
            candidate_steps=_valid_trigger_indices(n),
            selection_reason="solo_no_collab",
        )
    if strategy == "full_collab":
        return TriggerSelection(
            selected_step=None,
            candidate_steps=list(range(n)),
            selection_reason="full_collab_delegated",
        )
    if strategy == "random_once":
        return select_random_once(n, rng)
    if strategy == "fixed_middle_once":
        return select_fixed_middle_once(n)
    if strategy == "heuristic_entropy_once":
        return select_heuristic_entropy_once(step_texts)
    if strategy == "probe_top1_once":
        if pipeline is None:
            raise RuntimeError("probe_top1_once 需要已训练的 probe pipeline")
        return select_probe_top1_once(step_texts, sample_id, pipeline=pipeline, feature_names=feature_names)
    if strategy == "oracle_boundary_once":
        return select_oracle_boundary_once(n, sample_id, boundary_rows)
    raise ValueError(f"未知策略: {strategy}")


def _oracle_raw_step(boundary_rows: list[dict[str, Any]], sample_id: str) -> int | None:
    raw_i, _, _ = load_boundary_first_hit(boundary_rows, sample_id)
    return raw_i


def _labels_at_step(boundary_rows: list[dict[str, Any]], sample_id: str, step_index: int) -> tuple[int | None, int | None]:
    for r in boundary_rows:
        if str(r.get("sample_id", "")) != sample_id:
            continue
        try:
            si = int(r.get("step_index", -1))
        except (TypeError, ValueError):
            continue
        if si == int(step_index):
            b, f = r.get("boundary_label"), r.get("fate_critical_label")
            bi = int(b) if isinstance(b, (int, float)) and int(b) in (0, 1) else None
            fi = int(f) if isinstance(f, (int, float)) and int(f) in (0, 1) else None
            return bi, fi
    return None, None


def _main_chat(svc: ModelService, prompt: str, decode: DecodeConfig) -> tuple[str, int, int]:
    greedy = decode.greedy_main and decode.temperature == 0.0
    text, meta = svc.complete_chat(
        [{"role": "user", "content": prompt}],
        temperature=0.0 if greedy else float(decode.temperature),
        max_tokens=int(decode.max_tokens_main),
        top_p=decode.top_p,
    )
    pt, ct = usage_to_int_pair(meta.get("usage"))
    if pt + ct == 0:
        ct = rough_token_estimate(text)
        pt = rough_token_estimate(prompt)
    return text, pt, ct


def run_strategy_on_samples(
    *,
    project_root: Path,
    cfg: dict[str, Any],
    strategy: StrategyName,
    samples: list[GSM8KSample],
    e2paths: E2ArtifactPaths,
    boundary_rows: list[dict[str, Any]],
    probe_pipeline: Any | None,
    feature_names: tuple[str, ...],
    eval_export_dir: Path | None = None,
) -> Path:
    exp = cfg.get("experiment") or {}
    seed = int(exp.get("random_seed", cfg.get("random_seed", 0)))
    rng = random.Random(seed)

    main_id = parse_model_ref(str(cfg.get("main_model_name", "model-4")))
    collab_id = parse_model_ref(str(cfg.get("collaborator_model_name", "model-5")))
    models_json = Path(str(cfg.get("models_json", _SRC / "shared" / "model" / "models.json")))
    if not models_json.is_absolute():
        models_json = project_root / models_json

    decode = DecodeConfig(
        temperature=float(cfg.get("temperature", 0.0)),
        top_p=float(cfg["top_p"]) if cfg.get("top_p") is not None else None,
        max_tokens_main=int(cfg.get("max_tokens_main", cfg.get("max_tokens", 2048))),
        max_tokens_collab=int(cfg.get("max_tokens_collab", 512)),
        max_tokens_continue=int(cfg.get("max_tokens_continue", 1536)),
        greedy_main=bool(cfg.get("greedy_main", True)),
    )
    seg_mode_raw = str(cfg.get("step_segmentation_mode", cfg.get("segment_mode", "newline")))
    if seg_mode_raw not in ("newline", "newline_plus_sentence_split"):
        raise ValueError(f"未知 step_segmentation_mode: {seg_mode_raw!r}")
    seg_mode = seg_mode_raw  # type: ignore[assignment]
    max_tok_step = int(cfg.get("max_tokens_per_step", 50))

    main = ModelService(models_json, main_id)
    collab = ModelService(models_json, collab_id)

    out_root = _resolve_output_root(cfg, project_root)
    strat_dir = out_root / str(strategy)
    strat_dir.mkdir(parents=True, exist_ok=True)

    preds_path = strat_dir / "predictions.jsonl"
    per_path = strat_dir / "per_sample.jsonl"
    trig_path = strat_dir / "trigger_events.jsonl"
    summ_path = strat_dir / "summary.json"

    use_samples = samples
    if not use_samples:
        summary = {
            "strategy": strategy,
            "num_samples": 0,
            "error": "max_samples=0 或未匹配到样本，未调用模型",
        }
        summ_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[E3] 策略 {strategy!r} 无样本可跑，已写出空 summary。", file=sys.stderr, flush=True)
        return strat_dir

    total_n = len(use_samples)
    print(
        f"[E3] 开始策略={strategy!r} 样本数={total_n} 主模型={main_id} 协作模型={collab_id}",
        flush=True,
    )

    sum_collab_pt = sum_collab_ct = sum_extra = sum_lat = 0.0
    sum_main_x_pt = sum_main_x_ct = 0.0
    n_trig_samples = 0
    trig_count_total = 0
    correct = 0
    solo_correct_n = 0
    wtr = rtw = 0
    bhits = 0
    fhits = 0
    noracle = 0
    n_fate_denom = 0

    with preds_path.open("w", encoding="utf-8") as fp, per_path.open("w", encoding="utf-8") as fs, trig_path.open(
        "w", encoding="utf-8"
    ) as ft:
        for idx, sample in enumerate(use_samples):
            sid = sample[FIELD_SAMPLE_ID]
            t_wall0 = time.perf_counter()

            if strategy == "solo":
                trace = run_solo(
                    sample,
                    main,
                    decode,
                    segment_mode=seg_mode,
                    max_tokens_per_step=max_tok_step,
                )
                sel = _build_trigger(
                    "solo",
                    step_texts=[str(s["step_text"]) for s in trace.parsed_steps],
                    sample_id=sid,
                    rng=rng,
                    pipeline=None,
                    feature_names=feature_names,
                    boundary_rows=boundary_rows,
                )
            elif strategy == "full_collab":
                trace = run_full_collaborative(
                    sample,
                    main,
                    collab,
                    decode,
                    segment_mode=seg_mode,
                    max_tokens_per_step=max_tok_step,
                )
                step_texts_fc = [str(s["step_text"]) for s in trace.parsed_steps]
                sel = _build_trigger(
                    "full_collab",
                    step_texts=step_texts_fc,
                    sample_id=sid,
                    rng=rng,
                    pipeline=None,
                    feature_names=feature_names,
                    boundary_rows=boundary_rows,
                )
            else:
                base_prompt = build_main_trajectory_prompt(sample[FIELD_QUESTION])
                solo_raw, _, _ = _main_chat(main, base_prompt, decode)
                steps = segment_raw_response(solo_raw, max_tokens_per_step=max_tok_step, mode=seg_mode)
                step_texts = [str(s["step_text"]) for s in steps]
                sel = _build_trigger(
                    strategy,
                    step_texts=step_texts,
                    sample_id=sid,
                    rng=rng,
                    pipeline=probe_pipeline,
                    feature_names=feature_names,
                    boundary_rows=boundary_rows,
                )
                trace = run_trigger_once_then_continue(
                    sample,
                    main,
                    collab,
                    decode,
                    segment_mode=seg_mode,
                    max_tokens_per_step=max_tok_step,
                    trigger=sel,
                    solo_raw_precomputed=solo_raw,
                    parsed_steps_precomputed=steps,
                )

            solo_pred, solo_ok = is_correct(trace.solo_raw_response, sample)
            final_pred, final_ok = is_correct(trace.final_raw_response, sample)
            flip = flip_type_for(solo_ok, final_ok)

            if solo_ok:
                solo_correct_n += 1
            if final_ok:
                correct += 1
            if flip == "wrong_to_right":
                wtr += 1
            elif flip == "right_to_wrong":
                rtw += 1

            n_collab = len(trace.collab_records)
            collab_pt = sum(c.collab_prompt_tokens for c in trace.collab_records)
            collab_ct = sum(c.collab_output_tokens for c in trace.collab_records)
            extra_tok = collab_pt + collab_ct + trace.main_extra_prompt_tokens + trace.main_extra_completion_tokens
            sum_collab_pt += collab_pt
            sum_collab_ct += collab_ct
            sum_extra += extra_tok
            sum_main_x_pt += trace.main_extra_prompt_tokens
            sum_main_x_ct += trace.main_extra_completion_tokens
            if strategy in ("solo", "full_collab"):
                lat = float(trace.latency_ms)
            else:
                lat = (time.perf_counter() - t_wall0) * 1000.0
            sum_lat += lat

            triggered = n_collab > 0 or (strategy == "full_collab" and n_collab > 0)
            if strategy == "solo":
                triggered = False
            if triggered:
                n_trig_samples += 1
            trig_count_total += n_collab if strategy == "full_collab" else (1 if triggered else 0)

            tidx = sel.selected_step if sel else None
            ttext = ""
            if tidx is not None and trace.parsed_steps and 0 <= int(tidx) < len(trace.parsed_steps):
                ttext = str(trace.parsed_steps[int(tidx)]["step_text"])

            ora_raw = _oracle_raw_step(boundary_rows, sid)
            fate_raw = load_fate_critical_first_hit(boundary_rows, sid)
            n_steps = len(trace.parsed_steps)
            if ora_raw is not None:
                noracle += 1
                if boundary_hit(tidx, ora_raw, n_steps):
                    bhits += 1
            if fate_raw is not None:
                n_fate_denom += 1
                if tidx is not None:
                    oc_f = max(0, min(fate_raw, max(n_steps - 1, 0)))
                    if n_steps > 0 and int(tidx) == oc_f:
                        fhits += 1

            bl_at = sel.boundary_label_at_trigger if sel else None
            fc_at = sel.fate_critical_label_at_trigger if sel else None
            if (
                tidx is not None
                and strategy != "oracle_boundary_once"
                and (bl_at is None and fc_at is None)
                and boundary_rows
            ):
                bl_at, fc_at = _labels_at_step(boundary_rows, sid, int(tidx))

            per_row = {
                "sample_id": sid,
                "question": sample[FIELD_QUESTION],
                "gold_answer": sample[FIELD_GOLD_ANSWER_NORMALIZED],
                "solo_pred": solo_pred,
                "final_pred": final_pred,
                "solo_correct": solo_ok,
                "final_correct": final_ok,
                "flip_type": flip,
                "strategy": strategy,
                "triggered": triggered,
                "trigger_step_index": tidx,
                "trigger_step_text": ttext,
                "trigger_score": sel.trigger_score if sel else None,
                "boundary_label_at_trigger": bl_at,
                "fate_critical_label_at_trigger": fc_at,
                "collab_prompt_tokens": collab_pt,
                "collab_output_tokens": collab_ct,
                "total_extra_tokens": extra_tok,
                "latency_ms": lat,
            }
            fs.write(json.dumps(per_row, ensure_ascii=False) + "\n")

            pred_row = {
                "sample_id": sid,
                "strategy": strategy,
                "solo_raw_response": trace.solo_raw_response,
                "final_raw_response": trace.final_raw_response,
                "solo_pred": solo_pred,
                "final_pred": final_pred,
                "solo_correct": solo_ok,
                "final_correct": final_ok,
            }
            fp.write(json.dumps(pred_row, ensure_ascii=False) + "\n")

            fb0 = trace.collab_records[0].feedback_text if trace.collab_records else ""
            cand_idx = list(sel.candidate_steps) if sel else []
            cand_txt = [str(trace.parsed_steps[i]["step_text"]) for i in cand_idx if 0 <= i < len(trace.parsed_steps)]
            trig_row = {
                "sample_id": sid,
                "strategy": strategy,
                "candidate_steps": cand_idx,
                "candidate_step_texts": cand_txt,
                "selected_step": tidx,
                "selection_reason": sel.selection_reason if sel else "",
                "collaborator_feedback": fb0
                if strategy != "full_collab"
                else [c.feedback_text for c in trace.collab_records],
            }
            ft.write(json.dumps(trig_row, ensure_ascii=False) + "\n")

            print(
                f"[E3][{strategy}] 进度 {idx + 1}/{total_n} sample_id={sid} "
                f"solo_ok={solo_ok} final_ok={final_ok} flip={flip} "
                f"triggered={triggered} latency_ms={lat:.0f}",
                flush=True,
            )

    n = max(len(use_samples), 1)
    summary = {
        "strategy": strategy,
        "num_samples": len(use_samples),
        "accuracy": correct / n,
        "solo_accuracy": solo_correct_n / n,
        "wrong_to_right_count": wtr,
        "right_to_wrong_count": rtw,
        "triggered_sample_count": n_trig_samples,
        "avg_trigger_count": trig_count_total / n,
        "avg_collab_prompt_tokens": sum_collab_pt / n,
        "avg_collab_output_tokens": sum_collab_ct / n,
        "avg_extra_tokens": sum_extra / n,
        "avg_latency_ms": sum_lat / n,
        "boundary_hit_rate": (bhits / noracle) if noracle else None,
        "fate_critical_hit_rate": (fhits / n_fate_denom) if n_fate_denom else None,
        "e2_probe_train_dir": str(e2paths.e2_probe_train_dir),
        "probe_model_path": str(e2paths.probe_model_path),
        "random_seed": seed,
        "eval_test_set_dir": str(eval_export_dir.resolve()) if eval_export_dir else None,
    }
    summ_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return strat_dir


def _parse_strategies_arg(s: str) -> list[StrategyName]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    valid: list[StrategyName] = [
        "solo",
        "full_collab",
        "random_once",
        "fixed_middle_once",
        "heuristic_entropy_once",
        "probe_top1_once",
        "oracle_boundary_once",
    ]
    out: list[StrategyName] = []
    for p in parts:
        if p not in valid:
            raise ValueError(f"未知策略 {p!r}；可选: {valid}")
        out.append(p)  # type: ignore[assignment]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E3 触发协作实验")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--strategy", type=str, default=None)
    ap.add_argument("--strategies", type=str, default=None, help="逗号分隔；若设置则忽略 --strategy")
    ap.add_argument("--project-root", type=Path, default=_ROOT)
    ap.add_argument("--max-samples", type=int, default=None, help="覆盖配置中的 max_samples（调试用）")
    ap.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="覆盖 experiment.random_seed / random_seed（如 random_once 多 seed；不改 YAML）",
    )
    args = ap.parse_args(argv)

    project_root = args.project_root.resolve()
    cfg_path = args.config if args.config.is_absolute() else project_root / args.config
    cfg = _load_yaml_or_json(cfg_path)
    if args.max_samples is not None:
        cfg["max_samples"] = int(args.max_samples)
    if args.random_seed is not None:
        exp = cfg.get("experiment")
        if not isinstance(exp, dict):
            cfg["experiment"] = {}
        cfg["experiment"]["random_seed"] = int(args.random_seed)

    if args.strategies:
        strategies = _parse_strategies_arg(args.strategies)
    elif args.strategy:
        strategies = _parse_strategies_arg(args.strategy)
    else:
        s = str(cfg.get("strategy", "solo"))
        strategies = _parse_strategies_arg(s)

    _e3_gsm = default_e3_gsm8k_data_path()
    _default_e3_ds = _e3_gsm if _e3_gsm is not None else (_SRC / "shared" / "data" / "GSM8K_zh.json")
    dataset_path = Path(str(cfg.get("dataset_path", _default_e3_ds)))
    if not dataset_path.is_absolute():
        dataset_path = project_root / dataset_path
    question_key = str(cfg.get("question_key", "question"))
    if question_key not in ("question", "question_zh"):
        raise ValueError("question_key 须为 question 或 question_zh")

    e2paths = _resolve_e2_paths(cfg, project_root)
    if not e2paths.probe_resplit_path.is_file():
        raise FileNotFoundError(f"缺少 probe_dataset_resplit: {e2paths.probe_resplit_path}")
    test_id_source = ""
    if cfg.get("split_path"):
        sp = Path(cfg["split_path"]) if Path(str(cfg["split_path"])).is_absolute() else project_root / str(cfg["split_path"])
        ids = load_test_ids_from_path(sp)
        test_id_source = f"split_path:{sp.resolve()}"
    elif cfg.get("test_ids_path"):
        tp = Path(cfg["test_ids_path"]) if Path(str(cfg["test_ids_path"])).is_absolute() else project_root / str(cfg["test_ids_path"])
        ids = load_test_ids_from_path(tp)
        test_id_source = f"test_ids_path:{tp.resolve()}"
    else:
        ids = load_test_sample_ids_from_resplit(e2paths.probe_resplit_path)
        test_id_source = f"probe_dataset_resplit:{e2paths.probe_resplit_path.resolve()}"

    # 与 ``dataset_path`` 父目录（train/ 或 test/）对齐，避免 E2 仅在 train 池标注时 id 与 GSM8K test 行对不上
    inferred = infer_split_for_e1_data_path(dataset_path, "test")  # type: ignore[arg-type]
    split_name = str(cfg.get("data_split") or inferred)
    if split_name not in ("train", "test"):
        raise ValueError(f"data_split 须为 train 或 test，收到: {split_name!r}")
    if split_name != inferred:
        print(
            f"[E3] 配置 data_split={split_name!r} 与路径推断 {inferred!r} 不一致，以配置为准（请确认与 E2 sample_id 同源）",
            file=sys.stderr,
            flush=True,
        )
    pool = load_gsm8k(dataset_path, split=split_name, pilot_n=None, question_key=question_key)  # type: ignore[arg-type]
    for s in pool:
        s["dataset_name"] = "gsm8k"
    samples = _samples_for_ids(pool, ids)
    if not samples:
        raise RuntimeError("过滤后样本为空：请检查 test_ids 与 GSM8K test 是否对齐")

    max_samples = cfg.get("max_samples")
    n_take = len(samples) if max_samples is None else min(int(max_samples), len(samples))
    eval_samples = samples[:n_take]

    out_root = _resolve_output_root(cfg, project_root)
    eval_export_dir: Path | None = None
    if bool(cfg.get("save_eval_dataset", True)):
        raw_eval = cfg.get("eval_dataset_dir")
        if raw_eval:
            eval_export_dir = Path(str(raw_eval))
            if not eval_export_dir.is_absolute():
                eval_export_dir = project_root / eval_export_dir
        else:
            eval_export_dir = out_root / "eval_test_set"
        export_eval_test_set(
            eval_export_dir,
            eval_samples=eval_samples,
            all_id_list=ids,
            n_matched_full=len(samples),
            cfg=cfg,
            dataset_path=dataset_path,
            e2paths=e2paths,
            test_id_source=test_id_source,
            strategies=strategies,
        )
        print(f"[E3] 已保存评测集快照目录: {eval_export_dir.resolve()}", flush=True)

    preset = str(cfg.get("probe_feature_preset", "position_plus_length"))
    feature_names = resolve_feature_preset(preset)
    probe_pipeline = None
    if "probe_top1_once" in strategies:
        if not e2paths.probe_model_path.is_file():
            raise FileNotFoundError(f"probe 模型不存在: {e2paths.probe_model_path}")
        artifact = load_sklearn_probe(e2paths.probe_model_path)
        probe_pipeline = artifact.pipeline
        feature_names = artifact.feature_names

    boundary_path = Path(str(cfg.get("boundary_labels_path", e2paths.e2_boundary_labels)))
    if not boundary_path.is_absolute():
        boundary_path = project_root / boundary_path
    boundary_rows = _load_boundary_rows(boundary_path)

    for st in strategies:
        run_strategy_on_samples(
            project_root=project_root,
            cfg=cfg,
            strategy=st,
            samples=eval_samples,
            e2paths=e2paths,
            boundary_rows=boundary_rows,
            probe_pipeline=probe_pipeline,
            feature_names=feature_names,
            eval_export_dir=eval_export_dir,
        )
        print(f"[E3] 完成策略 {st!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
