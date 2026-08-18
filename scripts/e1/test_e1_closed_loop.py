#!/usr/bin/env python3
"""
E1 小闭环冒烟测试（10 题）：验证 pipeline 是否能跑到底、产物是否完整、关键环节是否健康。

顺序（每题）：
1) 生成主轨迹（main trajectory）
2) 切分 steps
3) 选该题主轨迹前 3–5 个「可用 step」生成 candidate steps
4) 从 candidate step rollout 到最终答案
5) 做 bifurcation label

冒烟阶段关注：
- 无大量报错
- 无大量空 candidate
- 无大量答案提取失败（rollout final_answer_normalized 为空）
- 至少有少数 step 出现 bifurcation（distinct_answer_set >= 2）

示例：
cd e1_cptp
PYTHONPATH=src python scripts/e1/test_e1_closed_loop.py --samples 10 --top-k 3 --steps-per-sample 3 --seed 0
参数解释：
    samples/num/n:测试题数（主轨迹生成条数）
    top-k:candidate条数
    steps-per-sample:每题只测试主轨迹前多少个可用 step
    seed:固定 Python 随机种子（注意：不保证模型服务端可复现）
    out-dir:保存中间产物的目录；默认 outputs/closed_loop_smoke/<utc_timestamp>
    split:数据集
    question-key:题干字段
    data:数据集路径
    model-id:模型ID
    models-json:模型配置文件
    main-max-tokens:主轨迹最大token数
    segment-mode:切分模式
    max-tokens-per-step:单步最大token数
    steps-per-sample:每题只测试主轨迹前多少个可用 step
    top-k:candidate条数
    rollout-max-tokens:rollout最大token数
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import random

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from shared.data.e1_dataset import load_e1_samples  # noqa: E402
from shared.data.ceval_dev_loader import default_ceval_dev_path  # noqa: E402
from shared.data.gsm8k_loader import default_gsm8k_zh_path  # noqa: E402
from shared.data.math500_loader import default_math500_path  # noqa: E402
from shared.data.split_paths import infer_split_for_e1_data_path, resolve_e1_data_path  # noqa: E402
from e1.generation.main_trajectory import run_main_trajectory_for_sample  # noqa: E402
from shared.model.model_service import ModelService  # noqa: E402
from shared.perturbation.candidate_step_generator import generate_candidate_steps_at_index  # noqa: E402
from shared.perturbation.rollout_generator import collect_rollouts_for_step  # noqa: E402
from shared.segmentation.step_segmenter import add_parsed_steps_to_record  # noqa: E402
from e1.evaluation.bifurcation_labeler import build_label_row_from_rollout_dict  # noqa: E402


def _p(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

def _now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _is_usable_step(step: dict) -> bool:
    t = str(step.get("step_text", "")).strip()
    if not t:
        return False
    # 通常最后一步是 #### 答案行，不应作为可替换 reasoning step
    if t.startswith("####"):
        return False
    return True

def _pick_uniform_positions(n: int, k: int) -> list[int]:
    """
    从 [0, n-1] 中选 k 个尽量均匀分布的位置（确定性，无随机）。
    返回升序、去重后的索引列表。
    """
    if n <= 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))
    if k == 1:
        return [n // 2]
    # 端点包含的均匀取点：round(i*(n-1)/(k-1))
    pos = [int(round(i * (n - 1) / (k - 1))) for i in range(k)]
    # 去重并保持顺序
    out: list[int] = []
    seen: set[int] = set()
    for p in pos:
        p = max(0, min(n - 1, p))
        if p not in seen:
            seen.add(p)
            out.append(p)
    return sorted(out)

def _select_step_indices(
    *,
    usable_step_indices: list[int],
    strategy: str,
    steps_per_sample: int,
    scan_segments: int,
    scan_per_segment: int,
) -> list[int]:
    """
    4 种策略：
    1) first_n: 前 n 个 usable step
    2) all: 全程（全部 usable step）
    3) uniform: 在 usable steps 上均匀抽样 k 个（确定性）
    4) scan: 分段扫描（把 usable steps 按位置分为若干段，每段取若干个均匀点）
    """
    u = list(usable_step_indices)
    if not u:
        return []
    if strategy == "all":
        return u
    if strategy == "first_n":
        return u[: max(0, steps_per_sample)]
    if strategy == "uniform":
        k = max(0, steps_per_sample)
        picks = _pick_uniform_positions(len(u), k)
        return [u[i] for i in picks]
    if strategy == "scan":
        segs = max(1, int(scan_segments))
        per = max(1, int(scan_per_segment))
        out: list[int] = []
        n = len(u)
        for s in range(segs):
            start = int(round(s * n / segs))
            end = int(round((s + 1) * n / segs))
            if end <= start:
                continue
            seg = u[start:end]
            picks = _pick_uniform_positions(len(seg), per)
            out.extend(seg[i] for i in picks)
        # 全局去重 + 排序（保持 step 顺序）
        return sorted(set(out), key=lambda x: x)
    raise ValueError(f"未知 step 选择策略: {strategy}")


def main() -> int:
    ap = argparse.ArgumentParser(description="E1 小闭环冒烟测试（链条通不通 + 产物落盘）")
    ap.add_argument("--seed", type=int, default=0, help="固定 Python 随机种子（注意：不保证模型服务端可复现）")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="保存中间产物的目录；默认 outputs/closed_loop_smoke/<utc_timestamp>",
    )

    # 数据集
    ap.add_argument(
        "--split",
        choices=("train", "test"),
        default="train",
        help="与数据文件 ``split`` 字段一致；使用 ``shared/data/train/*.jsonl`` 时应为 train",
    )
    ap.add_argument(
        "--dataset-name",
        choices=("gsm8k", "math500", "ceval_dev"),
        default="gsm8k",
        help="数据集：gsm8k / math500 / ceval_dev（随附 ceval_dev.json）",
    )
    # 测试题数（主轨迹生成条数）
    ap.add_argument("--samples", type=int, default=10, help="测试题数（主轨迹生成条数，建议 10）")
    ap.add_argument(
        "--samples-from-end",
        action="store_true",
        help="在该 split 内取末尾 --samples 条（而非开头）；sample_id 为全局下标，可与「前 N 条」池子区分",
    )
    ap.add_argument("--num", type=int, default=None, help="兼容旧参数：等价于 --samples")
    ap.add_argument(
        "--n",
        type=int,
        default=None,
        help="兼容旧参数：等价于 --samples（若同时给出，以 --samples 为准）",
    )
    # 题干字段
    ap.add_argument("--question-key", choices=("question", "question_zh"), default="question_zh")
    # 数据集路径
    ap.add_argument(
        "--data",
        type=Path,
        default=None,
        help="数据文件路径；默认按 --dataset-name：gsm8k→GSM8K_zh.json，math500→MATH-500.jsonl，ceval_dev→ceval_dev.json",
    )
    # 模型ID
    ap.add_argument("--model-id", type=int, default=3)
    ap.add_argument(
        "--max-chat-retries",
        type=int,
        default=None,
        help="Chat HTTP 可恢复错误时的最大重试次数（共 1+该值 次尝试）；"
        "不传则使用环境变量 CPTP_HTTP_MAX_RETRIES（默认 8）",
    )
    # 模型配置文件
    ap.add_argument("--models-json", type=Path, default=None)
    # 主轨迹最大token数
    ap.add_argument("--main-max-tokens", type=int, default=2048)

    # 切分模式
    ap.add_argument("--segment-mode", choices=("newline", "newline_plus_sentence_split"), default="newline")
    # 单步最大token数
    ap.add_argument("--max-tokens-per-step", type=int, default=50)

    ap.add_argument(
        "--step-selection",
        choices=("first_n", "all", "uniform", "scan"),
        default="first_n",
        help="选择哪些 step 进行 candidate+rollout：first_n(前n个)/all(全程)/uniform(均匀抽样)/scan(分段扫描)",
    )
    ap.add_argument(
        "--steps-per-sample",
        type=int,
        default=3,
        help="每题测试 step 数/预算：first_n=前n个；uniform=抽样k个；scan=不使用该值（见 scan-* 参数）",
    )
    ap.add_argument("--scan-segments", type=int, default=3, help="scan 策略：分成多少段（默认 3：early/mid/late）")
    ap.add_argument("--scan-per-segment", type=int, default=1, help="scan 策略：每段抽多少个 step（默认 1）")
    # candidate条数
    ap.add_argument("--top-k", type=int, default=3, help="candidate 条数")
    # rollout最大token数
    ap.add_argument("--rollout-max-tokens", type=int, default=2048)
    args = ap.parse_args()

    random.seed(args.seed)
    samples_n = int(
        args.samples
        if args.samples is not None
        else (args.num if args.num is not None else (args.n if args.n is not None else 10))
    )

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = _ROOT / "outputs" / "closed_loop_smoke" / _now_ts()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rollouts").mkdir(parents=True, exist_ok=True)

    data_path = resolve_e1_data_path(
        dataset_name=args.dataset_name,
        data_arg=args.data,
        math500_default=default_math500_path(),
        ceval_default=default_ceval_dev_path(),
        gsm8k_legacy=default_gsm8k_zh_path(),
    )
    eff_split = infer_split_for_e1_data_path(Path(data_path), args.split)  # type: ignore[arg-type]
    if eff_split != args.split:
        print(
            f"[data] 路径 {data_path} 位于 {eff_split!r} 池，使用 split={eff_split!r}（CLI 为 {args.split!r}）",
            file=sys.stderr,
            flush=True,
        )
    samples = load_e1_samples(
        args.dataset_name,
        data_path,
        split=eff_split,
        pilot_n=samples_n,
        pilot_from_end=bool(args.samples_from_end),
        question_key=args.question_key,
    )
    if not samples:
        print("无样本，退出。", file=sys.stderr)
        return 1

    # 初始化模型服务（连接超时/拒连/429/502/503/504 等会自动退避重试）
    _ms_kw: dict = {"config_path": args.models_json, "model_id": args.model_id}
    if args.max_chat_retries is not None:
        _ms_kw["http_max_retries"] = max(0, int(args.max_chat_retries))
    svc = ModelService(**_ms_kw)
    _p(f"[Model] model_id={svc.model_id} url={svc.url} model={svc.model!r}")

    _p(
        f"[1/5] 生成主轨迹：dataset={args.dataset_name} samples={len(samples)} "
        f"split={args.split} question_key={args.question_key}"
    )
    main_rows: list[dict] = []
    for i, s in enumerate(samples):
        row = run_main_trajectory_for_sample(s, svc, max_tokens=args.main_max_tokens)
        main_rows.append(row)
        print(f"- main[{i:02d}] sample_id={row.get('sample_id')} is_correct={row.get('is_correct')} final={row.get('final_answer_normalized')!r}")

    _p(f"[2/5] 切分 steps：segment_mode={args.segment_mode} max_tokens_per_step={args.max_tokens_per_step}")
    seg_rows: list[dict] = []
    for i, r in enumerate(main_rows):
        sr = add_parsed_steps_to_record(dict(r), max_tokens_per_step=args.max_tokens_per_step, mode=args.segment_mode)
        seg_rows.append(sr)
        steps = sr.get("parsed_steps") or []
        print(f"- seg[{i:02d}] sample_id={sr.get('sample_id')} steps={len(steps)}")

    # 落盘：main / segmented（JSONL）
    main_jsonl = out_dir / "main_trajectories.jsonl"
    seg_jsonl = out_dir / "segmented_trajectories.jsonl"
    with main_jsonl.open("w", encoding="utf-8") as f:
        for r in main_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with seg_jsonl.open("w", encoding="utf-8") as f:
        for r in seg_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[写出] {main_jsonl}")
    print(f"[写出] {seg_jsonl}")

    # 统计关注点
    n_steps_tested = 0
    n_empty_candidates = 0
    n_rollout_answers_empty = 0
    n_bifurcation = 0

    candidates_jsonl = out_dir / "candidate_steps.jsonl"
    rollouts_jsonl = out_dir / "rollouts.jsonl"
    bifur_jsonl = out_dir / "bifurcation.jsonl"
    fcand = candidates_jsonl.open("w", encoding="utf-8")
    froll = rollouts_jsonl.open("w", encoding="utf-8")
    fbif = bifur_jsonl.open("w", encoding="utf-8")

    _p(
        "[3/5] candidate + rollout + bifurcation（"
        f"step_selection={args.step_selection}, "
        f"steps_per_sample={args.steps_per_sample}, "
        f"scan_segments={args.scan_segments}, scan_per_segment={args.scan_per_segment}, "
        f"top_k={args.top_k}）"
    )
    try:
        for idx, picked in enumerate(seg_rows):
            sid = str(picked.get("sample_id", f"row_{idx:04d}"))
            q = str(picked.get("question", ""))
            pr = str(picked.get("prompt", ""))
            parsed = picked.get("parsed_steps") or []

            usable_step_indices = [i for i, s in enumerate(parsed) if _is_usable_step(s)]
            selected_step_indices = _select_step_indices(
                usable_step_indices=usable_step_indices,
                strategy=str(args.step_selection),
                steps_per_sample=int(args.steps_per_sample),
                scan_segments=int(args.scan_segments),
                scan_per_segment=int(args.scan_per_segment),
            )

            if not selected_step_indices:
                print(f"- [WARN] sample_id={sid} 无可用 step（parsed_steps={len(parsed)}）")
                continue

            print(
                f"\n[sample {idx:02d}] sample_id={sid} parsed_steps={len(parsed)} "
                f"usable_steps={usable_step_indices} selected_steps={selected_step_indices} "
                f"strategy={args.step_selection}"
            )
            for si in selected_step_indices:
                n_steps_tested += 1
                original_step_text = str(parsed[si].get("step_text", ""))

                cand_out = generate_candidate_steps_at_index(
                    question=q,
                    original_prompt=pr,
                    parsed_steps=parsed,
                    current_step_index=si,
                    model=svc,
                    top_k=args.top_k,
                )
                cands = cand_out.get("candidates") or []
                if not cands:
                    n_empty_candidates += 1
                    print(f"  - step_index={si} [EMPTY candidates]")
                else:
                    print(f"  - step_index={si} candidates={len(cands)} orig_step={original_step_text!r}")
                    for c in cands:
                        print(f"      * cand_id={c.get('candidate_id')} text={str(c.get('candidate_text',''))!r}")

                fcand.write(
                    json.dumps(
                        {
                            "sample_id": sid,
                            "step_index": si,
                            "original_step_text": original_step_text,
                            "top_k": args.top_k,
                            "candidates": cands,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                if not cands:
                    continue

                ds_name = picked.get("dataset_name") if isinstance(picked.get("dataset_name"), str) else None
                bundle = collect_rollouts_for_step(
                    sample_id=sid,
                    step_index=si,
                    question=q,
                    original_prompt=pr,
                    gold_answer_normalized=str(picked.get("gold_answer", "")).strip(),
                    parsed_steps=parsed,
                    candidates=cands,
                    model=svc,
                    max_tokens=args.rollout_max_tokens,
                    step_selection_strategy=str(args.step_selection),
                    step_selection_params={
                        "steps_per_sample": int(args.steps_per_sample),
                        "scan_segments": int(args.scan_segments),
                        "scan_per_segment": int(args.scan_per_segment),
                    },
                    usable_step_indices=usable_step_indices,
                    selected_step_indices=selected_step_indices,
                    dataset_name=ds_name,
                )
                froll.write(json.dumps(bundle, ensure_ascii=False) + "\n")

                # 同时保存单步 JSON（便于定位）
                step_dir = out_dir / "rollouts" / sid
                step_dir.mkdir(parents=True, exist_ok=True)
                (step_dir / f"step_{si:04d}.json").write_text(
                    json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8"
                )

                for cr in bundle.get("candidate_rollouts") or []:
                    if not str(cr.get("final_answer_normalized", "")).strip():
                        n_rollout_answers_empty += 1

                label_row = build_label_row_from_rollout_dict(bundle, main_trajectory_row=main_rows[idx])
                label_row["cptp_weak"] = bool(int(label_row.get("bifurcation_label", 0)) == 1)
                if label_row["cptp_weak"]:
                    n_bifurcation += 1
                fbif.write(json.dumps(label_row, ensure_ascii=False) + "\n")
    finally:
        fcand.close()
        froll.close()
        fbif.close()

    _p("[DONE] 小闭环结束（此阶段仅检查链条是否通）")
    print(f"[写出] {candidates_jsonl}")
    print(f"[写出] {rollouts_jsonl}")
    print(f"[写出] {bifur_jsonl}")
    print("\n[健康指标]")
    print(f"- samples: {len(samples)}")
    print(f"- steps_tested: {n_steps_tested}")
    print(f"- empty_candidates_steps: {n_empty_candidates}")
    print(f"- rollout_answer_empty_count: {n_rollout_answers_empty}")
    print(f"- bifurcation_steps(cptp_weak): {n_bifurcation}")
    if n_steps_tested > 0:
        print(f"- empty_candidates_rate: {n_empty_candidates / n_steps_tested:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

