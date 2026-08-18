#!/usr/bin/env python3
"""
E2 批量边界标注：读取 segmented trajectory JSONL，逐步 lookahead，写出 ``boundary_labels.jsonl``。

示例：
  PYTHONPATH=src python scripts/e2/run_e2_boundary_labeling.py \\
    --config configs/e2/e2_labeling.json \\
    --max-samples 2 --max-steps-per-sample 2 --top-k 3 --overwrite

断点续跑与跳过错误：
  PYTHONPATH=src python scripts/e2/run_e2_boundary_labeling.py \\
    --config configs/e2/e2_labeling.json --resume --skip-errors
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from e2.config_loader import load_e2_config  # noqa: E402
from e2.boundary_labeler import (  # noqa: E402
    count_nonempty_jsonl_lines,
    iter_step_boundary_records,
    load_boundary_jsonl,
    recompute_boundary_jsonl_file,
)
from e2.lookahead_sampler import E2LookaheadSamplerConfig  # noqa: E402
from e2.schema import BoundaryLabelRecord  # noqa: E402
from shared.model.model_service import ModelService  # noqa: E402

FSYNC_EVERY_N_LINES = 20
ERRORS_JSONL_NAME = "boundary_labeling_errors.jsonl"
LOCK_FILENAME = "boundary_labeling.lock"
_LOCK_ACQUIRE_RETRIES = 64


def _read_lock_payload(lock_path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    return raw if isinstance(raw, dict) else None


def _pid_is_alive(pid: int) -> bool:
    """判断 pid 是否可能仍为活动进程（用于陈旧锁恢复）。"""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import subprocess

        try:
            r = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            out = (r.stdout or "").strip()
            if not out or "INFO:" in out.upper():
                return False
            return str(pid) in out
        except (OSError, subprocess.SubprocessError):
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as e:
        if e.errno == errno.ESRCH:
            return False
        raise
    return True


def _acquire_boundary_labeling_lock(out_dir: Path, out_jsonl: Path) -> tuple[Path, str] | None:
    """
    在输出目录创建单实例锁。成功返回 ``(lock_path, status)``，
    ``status`` 为 ``created`` 或 ``replaced_stale``；若已有存活实例则打印错误并返回 ``None``。
    """
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / LOCK_FILENAME
    my_pid = os.getpid()
    start_time = datetime.now(timezone.utc).isoformat()
    body = json.dumps(
        {
            "pid": my_pid,
            "start_time": start_time,
            "output_dir": str(out_dir),
            "out_jsonl": str(out_jsonl.resolve()),
        },
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    for _ in range(_LOCK_ACQUIRE_RETRIES):
        replaced_stale = False
        if lock_path.is_file():
            payload = _read_lock_payload(lock_path)
            other_raw = payload.get("pid") if payload else None
            try:
                other_pid = int(other_raw) if other_raw is not None else None
            except (TypeError, ValueError):
                other_pid = None

            if other_pid is not None and _pid_is_alive(other_pid):
                print(
                    "错误: 已有 boundary labeling 实例正在写该输出目录，请勿并发运行。\n"
                    f"  锁文件: {lock_path}\n"
                    f"  占用进程 pid: {other_pid}",
                    file=sys.stderr,
                    flush=True,
                )
                return None

            if other_pid is not None:
                print(
                    f"[E2] 提示: 发现陈旧锁（pid={other_pid} 已不存在），将删除后启动。",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                print(
                    "[E2] 提示: 锁文件损坏或缺少有效 pid，将删除后重建。",
                    file=sys.stderr,
                    flush=True,
                )
            replaced_stale = True
            try:
                lock_path.unlink()
            except OSError:
                continue

        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            continue
        try:
            os.write(fd, body)
        finally:
            os.close(fd)
        status = "replaced_stale" if replaced_stale else "created"
        return lock_path, status

    print(
        "错误: 多次尝试仍无法创建锁文件（可能有多进程激烈竞争），请稍后重试。",
        file=sys.stderr,
        flush=True,
    )
    return None


def _release_boundary_labeling_lock(lock_path: Path) -> None:
    """删除锁文件；仅当内容与当前进程 pid 一致时才删除，避免误删他进程锁。"""
    my_pid = os.getpid()
    try:
        if not lock_path.is_file():
            return
        payload = _read_lock_payload(lock_path)
        if payload is None:
            lock_path.unlink(missing_ok=True)
            return
        try:
            f_pid = int(payload.get("pid"))
        except (TypeError, ValueError):
            lock_path.unlink(missing_ok=True)
            return
        if f_pid == my_pid:
            lock_path.unlink(missing_ok=True)
    except OSError:
        pass


def _print_lock_startup_info(lock_path: Path, lock_status: str) -> None:
    status_zh = "新建锁" if lock_status == "created" else "已清理陈旧锁并新建"
    print("[E2] 单实例锁", file=sys.stderr)
    print(f"  锁文件: {lock_path.resolve()}", file=sys.stderr)
    print(f"  本进程 pid: {os.getpid()}", file=sys.stderr)
    print(f"  状态: {status_zh}", file=sys.stderr)


def _resolve(root: Path, p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (root / path)


def _ternary_int_label_key(v: int | None) -> str:
    if v is None:
        return "null"
    return str(int(v))


def _distinct_sort_key(kv: tuple[str, int]) -> tuple[int, str]:
    k = kv[0]
    try:
        return (0, int(k), k)
    except ValueError:
        return (1, 0, k)


def load_done_keys_from_boundary_jsonl(path: Path) -> set[tuple[str, int]]:
    """从已有 boundary_labels.jsonl 读取已完成的 (sample_id, step_index)。"""
    done: set[tuple[str, int]] = set()
    if not path.is_file():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except json.JSONDecodeError:
                continue
            sid_raw = row.get("sample_id")
            si = row.get("step_index")
            if isinstance(sid_raw, int):
                sid = str(sid_raw)
            elif isinstance(sid_raw, str):
                sid = sid_raw
            else:
                continue
            if isinstance(si, int):
                done.add((sid, si))
    return done


def _ensure_output_jsonl_created(out_path: Path, *, overwrite: bool) -> None:
    """创建父目录并生成空输出文件（overwrite 时截断）。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "a"
    with out_path.open(mode, encoding="utf-8"):
        pass


def _verify_out_file_exists(out_path: Path) -> bool:
    try:
        return out_path.is_file()
    except OSError:
        return False


def _write_jsonl_line_and_flush(
    f: TextIO,
    obj: dict[str, Any],
    *,
    lines_written_session: int,
) -> int:
    """
    a) 序列化一行 JSONL → b) 写入 → c) flush → d) 每 FSYNC_EVERY_N_LINES 条 fsync。
    返回本进程累计已写入条数（调用方用于计数）。
    """
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    f.write(line)
    f.flush()
    n = lines_written_session + 1
    if n % FSYNC_EVERY_N_LINES == 0:
        os.fsync(f.fileno())
    return n


def _flush_fsync_file(f: TextIO) -> None:
    f.flush()
    os.fsync(f.fileno())


def print_boundary_labeling_quality_report(records: list[BoundaryLabelRecord]) -> None:
    """写出后打印：条数、标签分布、filtered=0、distinct 分布、过滤回退次数。"""
    n = len(records)
    bd: Counter[str] = Counter()
    fd: Counter[str] = Counter()
    dd: Counter[str] = Counter()
    for r in records:
        bd[_ternary_int_label_key(r.boundary_label)] += 1
        fd[_ternary_int_label_key(r.fate_critical_label)] += 1
        dd[str(r.distinct_answer_count)] += 1

    n_filt0 = sum(1 for r in records if (r.filtered_candidate_count or 0) == 0)
    n_fallback = 0
    for r in records:
        fr = r.filtered_out_reasons
        if isinstance(fr, dict) and fr.get("fallback_kept_after_filter_empty"):
            n_fallback += 1
    n_dist_ge2 = sum(1 for r in records if isinstance(r.distinct_answer_count, int) and r.distinct_answer_count >= 2)
    n_boundary_pos = sum(1 for r in records if (r.boundary_label or 0) == 1)
    n_fate_pos = sum(1 for r in records if (r.fate_critical_label or 0) == 1)

    empty_norm_rollouts = 0
    for rec in records:
        for cr in rec.candidate_rollouts or []:
            if not (cr.final_answer_normalized or "").strip():
                empty_norm_rollouts += 1

    print("\n--- E2 boundary_labels 质量摘要（stdout）---")
    print(f"  总记录数（step 行）: {n}")
    print(f"  boundary_label=1 的步数: {n_boundary_pos}")
    print(f"  fate_critical_label=1 的步数: {n_fate_pos}")
    if n_fate_pos <= n_boundary_pos:
        print("  fate_critical=1 步数 <= boundary=1 步数: 是")
    else:
        print(
            "  fate_critical=1 步数 <= boundary=1 步数: 否（可能：单一非空答案簇内 is_correct 不一致 → fate=1 且 boundary=0）"
        )
    print(f"  boundary_label 分布: {dict(sorted(bd.items()))}")
    print(f"  fate_critical_label 分布: {dict(sorted(fd.items()))}")
    print(f"  candidate_rollouts 中 final_answer_normalized 为空（strip 后）的条数: {empty_norm_rollouts}")
    print(f"  fate 计算时因空答案未参与分簇的 rollout 条数（同上口径）: {empty_norm_rollouts}")
    print(f"  filtered_candidate_count == 0 的记录数: {n_filt0}")
    print(f"  曾触发「过滤后回退」的步数（fallback_kept_after_filter_empty）: {n_fallback}")
    print(f"  distinct_answer_count 分布: {dict(sorted(dd.items(), key=_distinct_sort_key))}")
    print(f"  distinct_answer_count >= 2 的记录数（可形成 boundary 正例）: {n_dist_ge2}")
    if n_filt0:
        print(
            "  提示: filtered_candidate_count=0 多为「生成 0 条候选」或「去重后为空」；"
            "已启用 filter_fallback 时若仍出现，请检查模型是否返回候选。",
        )
    if n_dist_ge2 == 0 and n and n_boundary_pos == 0:
        print(
            "  提示: boundary_label 全为 0 且 distinct 全为 1 时，多为续写过强确定性；"
            "可设 rollout_greedy=false、rollout_temperature≈1.0，并增大 top_k / max_samples。",
        )


def main() -> int:
    p = argparse.ArgumentParser(description="E2 批量边界标注（segmented → lookahead → boundary_labels.jsonl）")
    p.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "configs" / "e2" / "e2_labeling.json",
        help="配置（.json 无需 PyYAML；.yaml 需 pip install pyyaml）",
    )
    p.add_argument("--segmented-jsonl", type=Path, default=None, help="覆盖配置中的 segmented JSONL")
    p.add_argument("--out-jsonl", type=Path, default=None, help="覆盖配置中的输出 JSONL")
    p.add_argument("--max-samples", type=int, default=None, help="最多处理样本条数（默认取配置）")
    p.add_argument("--max-steps-per-sample", type=int, default=None, help="每样本最多处理前几步")
    p.add_argument("--top-k", type=int, default=None, help="每步候选数")
    p.add_argument("--model-id", type=int, default=None, help="models.json 中的模型编号")
    p.add_argument(
        "--models-json",
        type=Path,
        default=None,
        help="模型列表 JSON（默认 src/shared/model/models.json）",
    )
    p.add_argument("--rollout-max-tokens", type=int, default=None, help="单次 rollout max_tokens")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="全量重写：截断输出 JSONL 与错误日志（若使用 --skip-errors）后从头写入",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="若 boundary_labels.jsonl 已存在则追加写入，并跳过已有 (sample_id, step_index)",
    )
    p.add_argument(
        "--skip-errors",
        action="store_true",
        help="单步在重试耗尽后仍失败时写入 boundary_labeling_errors.jsonl 并继续后续样本/步",
    )
    p.add_argument(
        "--max-chat-retries",
        type=int,
        default=None,
        help="Chat 可恢复错误时的最大重试次数（共 1+该值 次尝试）；"
        "不传则使用环境变量 CPTP_HTTP_MAX_RETRIES（默认 8）",
    )
    p.add_argument(
        "--no-progress",
        action="store_true",
        help="关闭 stderr 进度行（默认每步在成功落盘后打印一条）",
    )
    p.add_argument(
        "--relabel-only",
        action="store_true",
        help="不调模型：从已有 boundary JSONL 按当前规则重算 distinct/boundary/fate 并覆盖写回",
    )
    args = p.parse_args()

    cfg = load_e2_config(args.config)
    labeling = cfg.get("labeling") or {}

    out = args.out_jsonl or labeling.get("out_jsonl") or "outputs/e2/boundary_labels/boundary_labels.jsonl"
    out_path = _resolve(_ROOT, out)
    out_dir = out_path.resolve().parent
    errors_path = out_dir / ERRORS_JSONL_NAME

    if args.relabel_only:
        if not out_path.is_file():
            print(f"错误: --relabel-only 需要已存在的文件: {out_path}", file=sys.stderr)
            return 1
        if not args.overwrite:
            print("错误: --relabel-only 须加 --overwrite 以确认覆盖", file=sys.stderr)
            return 1
        out_dir.mkdir(parents=True, exist_ok=True)
        acquired = _acquire_boundary_labeling_lock(out_dir, out_path)
        if acquired is None:
            return 1
        lock_path, lock_status = acquired
        _print_lock_startup_info(lock_path, lock_status)
        try:
            print(f"[E2] relabel-only 读入并覆盖: {out_path}", file=sys.stderr)
            records = recompute_boundary_jsonl_file(out_path)
            print(f"[E2] 已重算并写出 {len(records)} 条", file=sys.stderr)
            print_boundary_labeling_quality_report(records)
            return 0
        finally:
            _release_boundary_labeling_lock(lock_path)

    if args.overwrite and args.resume:
        print("错误: --overwrite 与 --resume 互斥（全量重写时不使用断点续跑）", file=sys.stderr)
        return 1

    seg = args.segmented_jsonl or labeling.get("segmented_jsonl")
    if not seg:
        print("错误: 未配置 segmented_jsonl（配置 labeling.segmented_jsonl 或 --segmented-jsonl）", file=sys.stderr)
        return 1

    max_samples = args.max_samples if args.max_samples is not None else labeling.get("max_samples")
    max_steps = args.max_steps_per_sample if args.max_steps_per_sample is not None else labeling.get(
        "max_steps_per_sample"
    )
    top_k = args.top_k if args.top_k is not None else labeling.get("top_k", 3)
    model_id = args.model_id if args.model_id is not None else labeling.get("model_id", 1)
    rmax = args.rollout_max_tokens if args.rollout_max_tokens is not None else labeling.get("rollout_max_tokens", 2048)

    rg = labeling.get("rollout_greedy")
    rollout_greedy = True if rg is None else bool(rg)
    ff = labeling.get("filter_fallback_when_empty")
    filter_fallback_when_empty = True if ff is None else bool(ff)
    fcap = labeling.get("filter_fallback_cap")
    filter_fallback_cap = None if fcap is None else int(fcap)
    rtemp = labeling.get("rollout_temperature")
    rollout_temperature = None if rtemp is None else float(rtemp)

    models_path = args.models_json or (_ROOT / "src" / "shared" / "model" / "models.json")
    models_path = _resolve(_ROOT, models_path)

    seg_path = _resolve(_ROOT, seg)

    # ---- 输出策略：overwrite / resume / 新建 ----
    done_keys: set[tuple[str, int]] = set()
    open_mode: str
    if args.overwrite:
        open_mode = "w"
        _ensure_output_jsonl_created(out_path, overwrite=True)
        if args.skip_errors:
            errors_path.parent.mkdir(parents=True, exist_ok=True)
            errors_path.open("w", encoding="utf-8").close()
    elif args.resume:
        if out_path.is_file():
            done_keys = load_done_keys_from_boundary_jsonl(out_path)
        _ensure_output_jsonl_created(out_path, overwrite=False)
        open_mode = "a"
    else:
        if out_path.is_file():
            print(f"错误: 输出已存在 {out_path}，请加 --overwrite 或 --resume 或换路径", file=sys.stderr)
            return 1
        _ensure_output_jsonl_created(out_path, overwrite=True)
        open_mode = "w"

    abs_out = out_path.resolve()
    created_ok = _verify_out_file_exists(out_path)
    print("[E2] 启动自检", file=sys.stderr)
    print(f"  输出目录: {out_dir.resolve()}", file=sys.stderr)
    print(f"  boundary_labels.jsonl: {abs_out}", file=sys.stderr)
    print(f"  文件已创建: {created_ok}", file=sys.stderr)
    if not created_ok:
        print("错误: boundary_labels.jsonl 未能创建，退出。", file=sys.stderr)
        return 1

    acquired = _acquire_boundary_labeling_lock(out_dir, out_path)
    if acquired is None:
        return 1
    lock_path, lock_status = acquired
    _print_lock_startup_info(lock_path, lock_status)

    try:
        _m_kw: dict[str, Any] = {"config_path": models_path, "model_id": int(model_id)}
        if args.max_chat_retries is not None:
            _m_kw["http_max_retries"] = max(0, int(args.max_chat_retries))
        model = ModelService(**_m_kw)
        sampler_cfg = E2LookaheadSamplerConfig(
            top_k=int(top_k),
            rollout_max_tokens=int(rmax),
            rollout_greedy=rollout_greedy,
            filter_fallback_when_empty=filter_fallback_when_empty,
            filter_fallback_cap=filter_fallback_cap,
            rollout_temperature=rollout_temperature,
        )

        print(f"[E2] segmented_jsonl={seg_path}", file=sys.stderr)
        print(f"[E2] out_jsonl={out_path}", file=sys.stderr)
        print(
            f"[E2] max_samples={max_samples} max_steps_per_sample={max_steps} top_k={top_k} model_id={model_id}",
            file=sys.stderr,
        )
        print(
            f"[E2] rollout_greedy={rollout_greedy} rollout_temperature={rollout_temperature} "
            f"filter_fallback_when_empty={filter_fallback_when_empty} filter_fallback_cap={filter_fallback_cap}",
            file=sys.stderr,
        )
        print(
            f"[E2] resume={args.resume} done_keys={len(done_keys)} skip_errors={args.skip_errors} "
            f"max_chat_retries={args.max_chat_retries}",
            file=sys.stderr,
        )

        n_lines = count_nonempty_jsonl_lines(seg_path)
        sample_budget = min(n_lines, int(max_samples)) if max_samples is not None else n_lines
        avg_steps_guess = 7
        if max_steps is not None:
            avg_steps_guess = min(avg_steps_guess, int(max_steps))
        est_steps_upper = sample_budget * avg_steps_guess
        print(
            f"[E2] 粗估：将处理约 {sample_budget} 条轨迹；"
            f"若平均每条约 {avg_steps_guess} 步，总 step 点约 ≤{est_steps_upper}，"
            f"墙钟常约 **{max(1, est_steps_upper * 4 // 60)}–{max(1, est_steps_upper * 12 // 60)} 分钟**（仅参考）",
            file=sys.stderr,
        )

        t0 = time.perf_counter()
        new_lines = 0
        failed_steps = 0
        failed_samples: set[str] = set()
        err_f: TextIO | None = None

        baseline_lines = count_nonempty_jsonl_lines(out_path)

        def on_step_error(sid: str, si: int, exc: BaseException) -> None:
            nonlocal err_f, failed_steps
            failed_steps += 1
            failed_samples.add(sid)
            if err_f is None:
                err_f = errors_path.open("a", encoding="utf-8")
            row = {
                "sample_id": sid,
                "step_index": si,
                "error_type": type(exc).__name__,
                "error": repr(exc),
            }
            err_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            err_f.flush()
            os.fsync(err_f.fileno())

        try:
            with out_path.open(open_mode, encoding="utf-8") as out_f:
                prev_sid: str | None = None
                iterator = iter_step_boundary_records(
                    project_root=_ROOT,
                    segmented_jsonl=seg_path,
                    model=model,
                    max_samples=int(max_samples) if max_samples is not None else None,
                    max_steps_per_sample=int(max_steps) if max_steps is not None else None,
                    sampler_cfg=sampler_cfg,
                    show_progress=not args.no_progress,
                    print_step_lines=False,
                    skip_keys=done_keys,
                    suppress_step_errors=args.skip_errors,
                    on_step_error=on_step_error if args.skip_errors else None,
                )
                for sid, step_index, rec in iterator:
                    if prev_sid is not None and sid != prev_sid:
                        _flush_fsync_file(out_f)
                    prev_sid = sid

                    payload = rec.to_dict()
                    new_lines = _write_jsonl_line_and_flush(
                        out_f,
                        payload,
                        lines_written_session=new_lines,
                    )

                    if not args.no_progress:
                        total_n = baseline_lines + new_lines
                        print(
                            f"[E2 progress]     sample_id={sid!r} step_index={step_index} "
                            f"累计写出 step 记录 #{total_n}",
                            file=sys.stderr,
                            flush=True,
                        )

                _flush_fsync_file(out_f)
        except (OSError, FileNotFoundError, ValueError) as e:
            print(f"错误: {e}", file=sys.stderr)
            return 1
        finally:
            if err_f is not None:
                err_f.close()

        elapsed = time.perf_counter() - t0
        total_file_lines = count_nonempty_jsonl_lines(out_path)

        print("\n--- E2 boundary labeling 统计 ---", file=sys.stderr)
        print(f"  墙钟时间: {elapsed:.1f}s（本次新写入 {new_lines} 条 step）", file=sys.stderr)
        print(f"  已写出: {out_path.resolve()}", file=sys.stderr)

        print("\n[E2] 结束自检", file=sys.stderr)
        print(f"  boundary_labels.jsonl 实际行数（非空行）: {total_file_lines}", file=sys.stderr)
        print(f"  本次新写入行数: {new_lines}", file=sys.stderr)
        print(f"  失败 step 数: {failed_steps}", file=sys.stderr)
        print(f"  失败 sample 数（至少一步失败的去重 sample_id）: {len(failed_samples)}", file=sys.stderr)

        try:
            records = load_boundary_jsonl(out_path)
        except (OSError, json.JSONDecodeError, ValueError) as e:
            print(f"[E2] 警告: 无法加载 boundary_labels 做质量摘要: {e}", file=sys.stderr)
            return 0

        n_b1 = sum(1 for r in records if (r.boundary_label or 0) == 1)
        n_f1 = sum(1 for r in records if (r.fate_critical_label or 0) == 1)
        sample_ids = {r.sample_id for r in records}
        print(f"  全文件样本数（按 sample_id 去重）: {len(sample_ids)}", file=sys.stderr)
        print(f"  全文件 step 行数: {len(records)}", file=sys.stderr)
        print(f"  boundary_label=1: {n_b1}", file=sys.stderr)
        print(f"  fate_critical_label=1: {n_f1}", file=sys.stderr)

        print_boundary_labeling_quality_report(records)
        return 0
    finally:
        _release_boundary_labeling_lock(lock_path)


if __name__ == "__main__":
    raise SystemExit(main())
