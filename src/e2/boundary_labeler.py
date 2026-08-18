"""
E2 边界标注：由一步上的 ``CandidateRollout`` 列表计算最小可行 ``boundary_label`` / ``fate_critical_label``。

与 E1 ``bifurcation_label`` 的对比与禁止混用说明见 ``docs/e1_e2_label_protocol.md``。

规则（v1，验收口径统一）：
  - ``distinct_answer_count``：各分支 ``final_answer_normalized`` 去空白后，**仅非空串**去重计数；
    无非空答案时返回 ``-1``。
  - ``boundary_label``：与上式**同一非空去重口径**——当且仅当 ``distinct_answer_count >= 2`` 时为 ``1``，
    否则 ``0``（含 ``distinct_answer_count`` 为 ``-1`` 或 ``1`` 的情况）。
  - ``fate_critical_label``：与上式**同一非空口径**——仅对 strip 后**非空**的 ``final_answer_normalized`` 分簇；
    空串 / ``None`` 分支不参与分簇与对比。簇内 ``is_correct`` 不一致 → ``1``；
    否则若各非空簇的代表 ``is_correct`` 不完全相同 → ``1``；否则 ``0``。
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection, Iterator, Sequence, TextIO

from e2.http_retry_context import E2_HTTP_RETRY_STEP_CTX
from e2.schema import BoundaryLabelRecord, CandidateRollout, E2StepFrame, StepBoundaryRecord
from shared.model.model_service import ModelService


def count_nonempty_jsonl_lines(path: Path) -> int:
    """JSONL 中非空物理行数（与 ``build_boundary_labels`` 读取粒度一致）。"""
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


@dataclass
class BoundaryLabelingPaths:
    """输入输出路径集合（占位；glob 管线可后续接）。"""

    input_glob: str
    out_jsonl: Path


def compute_distinct_answer_count(rollouts: Sequence[CandidateRollout]) -> int:
    """规范化答案的非空去重个数；无有效答案时返回 -1。``None`` 按空串处理。"""
    norms = [(r.final_answer_normalized or "").strip() for r in rollouts]
    non_empty = [n for n in norms if n]
    if not non_empty:
        return -1
    return len(set(non_empty))


def compute_boundary_label(rollouts: Sequence[CandidateRollout]) -> int:
    """
    与 ``compute_distinct_answer_count`` **完全同一口径**（仅非空规范化答案去重）：
    ``distinct_answer_count >= 2`` → ``1``，否则 ``0``。
    """
    d = compute_distinct_answer_count(rollouts)
    return 1 if d >= 2 else 0


def _warn_invalid_step_metadata(sample_id: str, first: CandidateRollout) -> None:
    """轻量告警：步下标 / 位置比例异常（不修改上游数据）。"""
    sid = f"sample_id={sample_id!r} " if sample_id else ""
    si, ns = first.step_index, first.num_steps
    if si < 0 or (ns > 0 and si >= ns):
        warnings.warn(
            f"{sid}step_index/num_steps 异常: step_index={si}, num_steps={ns}",
            UserWarning,
            stacklevel=3,
        )
    pr = first.position_ratio
    if math.isnan(pr) or pr < 0.0 or pr > 1.0:
        warnings.warn(
            f"{sid}position_ratio 不在 [0,1]: {pr!r}",
            UserWarning,
            stacklevel=3,
        )


def compute_fate_critical_label(rollouts: Sequence[CandidateRollout]) -> int:
    """
    与 ``compute_distinct_answer_count`` / ``boundary_label`` 对齐：**仅非空**规范化答案参与分簇。

    空串 / ``None`` 的 rollout 不进入任何簇，也不单独制造「命运分叉」。
    在非空簇上：若某簇内 ``is_correct`` 不一致 → ``1``；
    否则若各簇代表 ``is_correct`` 不完全相同 → ``1``；否则 ``0``。
    无非空答案时 → ``0``。
    """
    if not rollouts:
        return 0
    by_ans: dict[str, set[bool]] = {}
    for r in rollouts:
        k = (r.final_answer_normalized or "").strip()
        if not k:
            continue
        by_ans.setdefault(k, set()).add(r.is_correct)
    if not by_ans:
        return 0
    for _k, ss in by_ans.items():
        if len(ss) > 1:
            return 1
    reps = [next(iter(ss)) for ss in by_ans.values() if ss]
    if len(set(reps)) >= 2:
        return 1
    return 0


def step_boundary_record_from_rollouts(
    rollouts: Sequence[CandidateRollout],
    *,
    raw_candidate_count: int | None = None,
    dedup_candidate_count: int | None = None,
    filtered_candidate_count: int | None = None,
    filtered_out_reasons: dict[str, int] | None = None,
    step_frame: E2StepFrame | None = None,
) -> StepBoundaryRecord:
    """
    由一步的 ``CandidateRollout`` 列表组装 ``StepBoundaryRecord``（含标签与嵌套列表）。

    若 ``rollouts`` 非空，则 ``sample_id`` / ``step_index`` / 文本等自第一条复制；
    ``distinct_answer_count`` 在 rollout 内已填时仍会按当前列表重算以与标签一致。
    """
    _reasons = dict(filtered_out_reasons or {})

    if not rollouts:
        if step_frame is not None:
            return StepBoundaryRecord(
                sample_id=step_frame.sample_id,
                question=step_frame.question,
                step_index=step_frame.step_index,
                num_steps=step_frame.num_steps,
                position_ratio=step_frame.position_ratio,
                prefix_text=step_frame.prefix_text,
                original_step_text=step_frame.original_step_text,
                candidate_rollouts=[],
                distinct_answer_count=-1,
                boundary_label=0,
                fate_critical_label=0,
                raw_candidate_count=raw_candidate_count,
                dedup_candidate_count=dedup_candidate_count,
                filtered_candidate_count=filtered_candidate_count,
                filtered_out_reasons=_reasons,
            )
        return StepBoundaryRecord(
            candidate_rollouts=[],
            distinct_answer_count=-1,
            boundary_label=0,
            fate_critical_label=0,
            raw_candidate_count=raw_candidate_count,
            dedup_candidate_count=dedup_candidate_count,
            filtered_candidate_count=filtered_candidate_count,
            filtered_out_reasons=_reasons,
        )

    first = rollouts[0]
    _warn_invalid_step_metadata(first.sample_id, first)

    dcount = compute_distinct_answer_count(rollouts)
    bl = compute_boundary_label(rollouts)
    fc = compute_fate_critical_label(rollouts)

    # 嵌套列表内同步 distinct_answer_count，便于单文件自洽
    nested = list(rollouts)
    for r in nested:
        r.distinct_answer_count = dcount

    return StepBoundaryRecord(
        sample_id=first.sample_id,
        question=first.question,
        step_index=first.step_index,
        num_steps=first.num_steps,
        position_ratio=first.position_ratio,
        prefix_text=first.prefix_text,
        original_step_text=first.original_step_text,
        candidate_rollouts=nested,
        distinct_answer_count=dcount,
        boundary_label=bl,
        fate_critical_label=fc,
        raw_candidate_count=raw_candidate_count,
        dedup_candidate_count=dedup_candidate_count,
        filtered_candidate_count=filtered_candidate_count,
        filtered_out_reasons=_reasons,
    )


def iter_step_boundary_records(
    *,
    project_root: Path,
    segmented_jsonl: Path,
    model: ModelService,
    max_samples: int | None = None,
    max_steps_per_sample: int | None = None,
    sampler_cfg: Any | None = None,
    show_progress: bool = True,
    progress_file: TextIO | None = None,
    print_sample_headers: bool | None = None,
    print_step_lines: bool | None = None,
    skip_keys: Collection[tuple[str, int]] | None = None,
    suppress_step_errors: bool = False,
    on_step_error: Callable[[str, int, BaseException], None] | None = None,
) -> Iterator[tuple[str, int, BoundaryLabelRecord]]:
    """
    与 ``build_boundary_labels`` 相同遍历逻辑，每完成一步模型调用后产出
    ``(sample_id, step_index, StepBoundaryRecord)``，供流式写盘脚本使用。

    若 ``show_progress`` 为真：仅在**每步记录生成之后**打印「累计 step 记录 #N」（N 为已产出条数），
    不在调用模型之前打印该步的累计行，以免与真实写盘顺序不一致。

    ``print_sample_headers`` / ``print_step_lines``：细粒度控制进度；默认随 ``show_progress``，
    脚本可 ``show_progress=True, print_step_lines=False`` 仅保留样本头行。

    ``skip_keys``：``(sample_id, step_index)`` 集合；命中时**不调用模型**、不 yield（用于断点续跑）。

    ``suppress_step_errors``：单步异常时若真则吞掉异常并 ``continue``（须配合 ``on_step_error`` 记录原因）。
    """
    from e2.lookahead_sampler import E2LookaheadSampler, E2LookaheadSamplerConfig

    path = project_root / segmented_jsonl if not segmented_jsonl.is_absolute() else segmented_jsonl
    if not path.is_file():
        raise FileNotFoundError(f"segmented_jsonl 不存在: {path}")

    pf = progress_file if progress_file is not None else sys.stderr
    total_file_samples = count_nonempty_jsonl_lines(path)
    sample_budget = min(total_file_samples, max_samples) if max_samples is not None else total_file_samples
    _ph = show_progress if print_sample_headers is None else print_sample_headers
    _pl = show_progress if print_step_lines is None else print_step_lines

    cfg = sampler_cfg if sampler_cfg is not None else E2LookaheadSamplerConfig()
    sampler = E2LookaheadSampler(model)
    produced = 0
    sk: set[tuple[str, int]] = set(skip_keys) if skip_keys is not None else set()

    with path.open(encoding="utf-8") as f:
        n_read = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            if max_samples is not None and n_read >= max_samples:
                break
            row = json.loads(line)
            n_read += 1

            parsed = row.get("parsed_steps")
            if not isinstance(parsed, list) or not parsed:
                continue

            n_steps = len(parsed)
            last_step = n_steps
            if max_steps_per_sample is not None:
                last_step = min(n_steps, max_steps_per_sample)

            sid = str(row.get("sample_id", ""))
            if _ph:
                print(
                    f"[E2 progress] >>> 样本 {n_read}/{sample_budget} sample_id={sid!r} 本轨迹步数={last_step}",
                    file=pf,
                    flush=True,
                )

            for step_index in range(last_step):
                if (sid, step_index) in sk:
                    continue
                tok = E2_HTTP_RETRY_STEP_CTX.set({"sample_id": sid, "step_index": step_index})
                try:
                    try:
                        rollouts = sampler.sample_step_candidates_and_rollouts(row, step_index, cfg)
                    except BaseException as exc:
                        if suppress_step_errors:
                            if on_step_error is not None:
                                on_step_error(sid, step_index, exc)
                            continue
                        raise
                finally:
                    E2_HTTP_RETRY_STEP_CTX.reset(tok)
                rec = step_boundary_record_from_rollouts(
                    rollouts,
                    raw_candidate_count=sampler.last_raw_candidate_count,
                    dedup_candidate_count=sampler.last_dedup_candidate_count,
                    filtered_candidate_count=sampler.last_filtered_candidate_count,
                    filtered_out_reasons=dict(sampler.last_filtered_out_reasons),
                    step_frame=sampler.last_step_frame,
                )
                produced += 1
                if _pl:
                    print(
                        f"[E2 progress]     步 {step_index + 1}/{last_step} "
                        f"sample_id={sid!r} 累计写出 step 记录 #{produced}",
                        file=pf,
                        flush=True,
                    )
                yield (sid, step_index, rec)


def build_boundary_labels(
    *,
    project_root: Path,
    segmented_jsonl: Path,
    model: ModelService,
    max_samples: int | None = None,
    max_steps_per_sample: int | None = None,
    sampler_cfg: Any | None = None,
    show_progress: bool = True,
    progress_file: TextIO | None = None,
) -> list[BoundaryLabelRecord]:
    """
    读取 segmented trajectory JSONL，对每条样本的前若干步做 lookahead，再逐步组装 ``StepBoundaryRecord``。

    ``max_samples`` / ``max_steps_per_sample`` 为 ``None`` 时不限制。
    ``sampler_cfg`` 为 ``E2LookaheadSamplerConfig``；``None`` 时用默认（含 ``rollout_to_final=True``）。

    ``show_progress`` 为真时向 ``progress_file``（默认 ``sys.stderr``）打印样本/步进度（无第三方依赖）。
    """
    return list(
        r[2]
        for r in iter_step_boundary_records(
            project_root=project_root,
            segmented_jsonl=segmented_jsonl,
            model=model,
            max_samples=max_samples,
            max_steps_per_sample=max_steps_per_sample,
            sampler_cfg=sampler_cfg,
            show_progress=show_progress,
            progress_file=progress_file,
            print_sample_headers=None,
            print_step_lines=None,
            skip_keys=None,
        )
    )


# 与文档/脚本命名对齐的别名（核心逻辑仍为 ``step_boundary_record_from_rollouts``）
build_step_boundary_record = step_boundary_record_from_rollouts


def write_boundary_jsonl(records: list[BoundaryLabelRecord], out_path: Path) -> None:
    """将标注记录写出为 JSONL。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")


def load_boundary_jsonl(path: Path) -> list[StepBoundaryRecord]:
    """读取 ``boundary_labels`` JSONL 为 ``StepBoundaryRecord`` 列表。"""
    out: list[StepBoundaryRecord] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            out.append(StepBoundaryRecord.from_dict(json.loads(s)))
    return out


def refresh_step_boundary_labels_from_rollouts(rec: StepBoundaryRecord) -> None:
    """
    仅根据行内 ``candidate_rollouts`` 重算 ``distinct_answer_count`` / ``boundary_label`` / ``fate_critical_label``，
    并同步嵌套 ``CandidateRollout.distinct_answer_count``。
    """
    rollouts = list(rec.candidate_rollouts or [])
    if not rollouts:
        rec.distinct_answer_count = -1
        rec.boundary_label = 0
        rec.fate_critical_label = 0
        return
    dcount = compute_distinct_answer_count(rollouts)
    bl = compute_boundary_label(rollouts)
    fc = compute_fate_critical_label(rollouts)
    rec.distinct_answer_count = dcount
    rec.boundary_label = bl
    rec.fate_critical_label = fc
    for r in rollouts:
        r.distinct_answer_count = dcount


def recompute_boundary_jsonl_file(path: Path) -> list[StepBoundaryRecord]:
    """读入 JSONL，按当前规则重算标签并覆盖写回 ``path``。"""
    records = load_boundary_jsonl(path)
    for rec in records:
        refresh_step_boundary_labels_from_rollouts(rec)
    write_boundary_jsonl(records, path)
    return records


def run_boundary_labeling(
    cfg: dict[str, Any],
    project_root: Path,
    *,
    model: ModelService | None = None,
    max_samples: int | None = None,
    max_steps_per_sample: int | None = None,
    top_k: int | None = None,
    sampler_cfg: Any | None = None,
) -> list[BoundaryLabelRecord]:
    """
    从 ``cfg["labeling"]`` 读路径与默认规模；若传入 ``model`` 则执行批量构建并返回记录
    （不写盘；写盘由脚本 ``write_boundary_jsonl`` 完成）。

    未提供 ``model`` 时返回空列表（兼容仅解析配置的调用）。
    """
    from e2.lookahead_sampler import E2LookaheadSamplerConfig
    labeling = cfg.get("labeling") or {}
    seg = labeling.get("segmented_jsonl") or labeling.get("input_glob")
    if not seg or not model:
        return []

    ms = max_samples if max_samples is not None else labeling.get("max_samples")
    mss = max_steps_per_sample if max_steps_per_sample is not None else labeling.get("max_steps_per_sample")
    tk = top_k if top_k is not None else labeling.get("top_k", 3)
    rmax = int(labeling.get("rollout_max_tokens", 2048))
    rg = labeling.get("rollout_greedy")
    rollout_greedy = True if rg is None else bool(rg)
    ff = labeling.get("filter_fallback_when_empty")
    filter_fallback_when_empty = True if ff is None else bool(ff)
    fcap = labeling.get("filter_fallback_cap")
    filter_fallback_cap = None if fcap is None else int(fcap)
    rtemp = labeling.get("rollout_temperature")
    rollout_temperature = None if rtemp is None else float(rtemp)

    sc = sampler_cfg
    if sc is None:
        sc = E2LookaheadSamplerConfig(
            top_k=int(tk),
            rollout_max_tokens=rmax,
            rollout_greedy=rollout_greedy,
            filter_fallback_when_empty=filter_fallback_when_empty,
            filter_fallback_cap=filter_fallback_cap,
            rollout_temperature=rollout_temperature,
        )

    return build_boundary_labels(
        project_root=project_root,
        segmented_jsonl=Path(str(seg)),
        model=model,
        max_samples=int(ms) if ms is not None else None,
        max_steps_per_sample=int(mss) if mss is not None else None,
        sampler_cfg=sc,
    )
