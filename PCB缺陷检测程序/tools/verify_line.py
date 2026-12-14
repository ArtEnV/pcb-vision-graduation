#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""核对工位判决与真值：产线最重要的指标不是 F1，而是"有没有把不良品放过去"。

读工位日志 ``boards.jsonl`` 与仿真真值 ``gt.jsonl``，逐板比对，给出：

- **一致率**：判决与真值相符的比例
- **假放行（漏检）**：真值不良却被判 OK —— 产线上后果最严重的一类错误
- **假拦截（误报）**：真值合格却被判 NG —— 影响良率统计与产能
- **待复判**：判不了而被挡下的板子（不是错误，是设计上的失败安全）

用法：
    python tools/verify_line.py --log data\\line_C\\boards.jsonl --gt data\\line_sim\\gt.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="核对工位判决与真值")
    ap.add_argument("--log", required=True, help="工位日志 boards.jsonl")
    ap.add_argument("--gt", required=True, help="仿真真值 gt.jsonl")
    ap.add_argument("--show-mismatch", action="store_true", help="打印每一条不一致的明细")
    args = ap.parse_args()

    log = {r["board"]: r for r in load_jsonl(Path(args.log)) if r.get("board")}
    gt = {r["board"]: r for r in load_jsonl(Path(args.gt)) if r.get("board")}
    if not log:
        print(f"工位日志为空：{args.log}")
        return 2
    if not gt:
        print(f"真值为空：{args.gt}")
        return 2

    n = miss_pass = false_ng = review = error = 0
    mismatches = []
    for board, g in gt.items():
        rec = log.get(board)
        if rec is None:
            continue
        n += 1
        v = rec.get("verdict")
        if v == "REVIEW":
            review += 1
            continue
        if v == "ERROR":
            error += 1
            continue
        if v != g["expect"]:
            if g["expect"] == "NG" and v == "OK":
                miss_pass += 1
            else:
                false_ng += 1
            mismatches.append((board, g["expect"], v, g.get("defects_gt"), rec.get("defects")))

    decided = n - review - error
    agree = decided - miss_pass - false_ng
    print(f"=== 判决核对（工位日志 {len(log)} 条 / 真值 {len(gt)} 条 / 可比对 {n} 块）===")
    print(f"判定的板子：{decided} 块；其中与真值一致 {agree} 块 "
          f"（{(agree / decided if decided else 0):.1%}）")
    print(f"假放行（真值不良→判 OK，最严重）：{miss_pass}")
    print(f"假拦截（真值合格→判 NG）        ：{false_ng}")
    print(f"待复判（失败安全挡下）          ：{review}")
    print(f"软件异常                        ：{error}")
    if args.show_mismatch and mismatches:
        print("\n不一致明细：")
        for board, exp, got, gt_d, det_d in mismatches:
            print(f"  {board}: 期望 {exp}（真值 {gt_d} 个）→ 实测 {got}（检出 {det_d} 个）")
    ok = miss_pass == 0
    print("\n" + ("产线口径：没有漏放行 ✔（假拦截可通过调参或加严阈值权衡）" if ok
                  else "产线口径：存在漏放行，必须处理 ✘"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
