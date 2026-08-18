#!/usr/bin/env python3
"""
合并多条 ``segmented_trajectories.jsonl``：为每条轨迹的 ``sample_id`` 加前缀，避免不同 run 中 id 冲突。

典型用法（扩容标注前准备单一输入文件）：

  cd e1_cptp && .venv/bin/python scripts/e2/merge_segmented_trajectories_jsonl.py \\
    --out outputs/e2/merged_segmented_for_scale.jsonl \\
    outputs/closed_loop_smoke/20260401T074649Z/segmented_trajectories.jsonl:run_a \\
    outputs/closed_loop_smoke/20260331T105553Z/segmented_trajectories.jsonl:run_b

每项参数为 ``路径:标签``；若省略 ``:标签``，则用该文件父目录名作为标签。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _parse_spec(spec: str) -> tuple[Path, str]:
    if ":" in spec:
        path_s, tag = spec.rsplit(":", 1)
        if not path_s.strip():
            raise ValueError(f"无效项 {spec!r}：路径为空")
        tag = tag.strip() or Path(path_s).parent.name
    else:
        path_s = spec
        tag = Path(path_s).parent.name
    return Path(path_s), tag


def _prefix_sample_id(obj: dict[str, object], tag: str) -> None:
    sid = obj.get("sample_id")
    if isinstance(sid, str) and sid.strip():
        obj["sample_id"] = f"{tag}__{sid}"
    steps = obj.get("parsed_steps")
    if isinstance(steps, list):
        for st in steps:
            if isinstance(st, dict):
                s = st.get("sample_id")
                if isinstance(s, str) and s.strip():
                    st["sample_id"] = f"{tag}__{s}"


def main() -> int:
    p = argparse.ArgumentParser(description="合并 segmented_trajectories.jsonl 并前缀 sample_id")
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="写出路径（父目录不存在则创建）",
    )
    p.add_argument(
        "inputs",
        nargs="+",
        help="路径:标签 或 路径（标签=父目录名）",
    )
    args = p.parse_args()

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_total = 0
    with out_path.open("w", encoding="utf-8") as out_f:
        for spec in args.inputs:
            path, tag = _parse_spec(spec)
            if not path.is_file():
                print(f"错误: 文件不存在 {path}", file=sys.stderr)
                return 1
            with path.open(encoding="utf-8") as inf:
                for lineno, line in enumerate(inf, start=1):
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        d = json.loads(s)
                    except json.JSONDecodeError as e:
                        print(f"错误: {path} 第 {lineno} 行 JSON 无效: {e}", file=sys.stderr)
                        return 1
                    if not isinstance(d, dict):
                        print(
                            f"错误: {path} 第 {lineno} 行应为 JSON 对象",
                            file=sys.stderr,
                        )
                        return 1
                    _prefix_sample_id(d, tag)
                    out_f.write(json.dumps(d, ensure_ascii=False) + "\n")
                    n_total += 1

    print(f"合并完成: {n_total} 条轨迹 -> {out_path.resolve()}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
