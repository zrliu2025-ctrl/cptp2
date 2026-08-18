#!/usr/bin/env python3
"""调用 ModelService 新接口的冒烟测试（需可访问 models.json 中的节点）。
示例：
  python scripts/e1/test_model_interface.py --model-id 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 保证可导入 src.model
_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
for p in (_SRC, _ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from shared.model.model_service import ModelService  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="测试 ModelService 生成接口")
    p.add_argument("--model-id", type=int, default=3, help="models.json 中的模型编号")
    p.add_argument("--skip-remote", action="store_true", help="不发起 HTTP，仅校验导入与构造")
    args = p.parse_args()

    svc = ModelService(model_id=args.model_id)
    print(f"[model_id={svc.model_id}] url={svc.url} model={svc.model!r}")

    if args.skip_remote:
        print("skip-remote: 跳过网络请求。")
        return 0

    ok = True

    # 1) 单独 prompt 能返回非空
    print("\n--- [检查] 单独 prompt -> generate_full_response ---")
    r1 = svc.generate_full_response("只回答数字：2+3=", greedy=True, max_tokens=32)
    print("  回复:", repr(r1[:300]))
    if not (r1 and r1.strip()):
        print("  FAIL: 空回复")
        ok = False
    else:
        print("  OK: 非空")

    # 2) greedy：同一题连打两次应一致（temperature=0；若服务端忽略 temperature 可能仍不一致）
    print("\n--- [检查] greedy 稳定性（两次相同 prompt）---")
    q = "只回答一个字母：下一个拉丁字母 after A is"
    a1 = svc.generate_full_response(q, greedy=True, max_tokens=8)
    a2 = svc.generate_full_response(q, greedy=True, max_tokens=8)
    print("  第一次:", repr(a1))
    print("  第二次:", repr(a2))
    if a1.strip() and a1 == a2:
        print("  OK: 两次一致（greedy 路径可用）")
    elif a1.strip():
        print("  WARN: 两次不一致，服务端可能对 temperature=0 仍采样或非确定性")
    else:
        print("  FAIL: 空回复")
        ok = False

    # 3) generate_step_candidates：条数与换行约束
    svc.user_prompt_for_prefix = "计算 7+8，分步写，每步一行。"
    print("\n--- [检查] generate_step_candidates(top_k=3, stop_on_newline=True) ---")
    cands = svc.generate_step_candidates("步骤1：", top_k=3, stop_on_newline=True, max_tokens=64)
    for i, c in enumerate(cands):
        print(f"  [{i}] {repr(c)}")
    if len(cands) < 3:
        print(f"  WARN: 只得到 {len(cands)} 条（目标 3，可能 n>1 不支持已走退化）")
    nl_bad = [i for i, c in enumerate(cands) if "\n" in c]
    if nl_bad:
        print(f"  WARN: 候选中含换行（stop 可能未生效）: indices {nl_bad}")
    if len(cands) >= 1 and all(c.strip() for c in cands):
        print("  OK: 至少 1 条且非空，基本可用")
    elif not cands or not any(c.strip() for c in cands):
        print("  FAIL: 无有效候选")
        ok = False

    print("\n--- continue_from_prefix（参考）---")
    r2 = svc.continue_from_prefix("步骤1：", greedy=True, max_tokens=128)
    print(repr(r2[:200] + ("..." if len(r2) > 200 else "")))

    print("\n" + ("全部检查通过。" if ok else "存在 FAIL，请上看日志。"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
