#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""数据集标注一致性核对：真值框里到底有多少「铜的变化」。

换用新数据集（例如 DeepPCB）时先跑这个工具，确认三件事，避免把数据集本身的问题
误判成算法问题：
    1) 真值框内是否存在与标注类型相符的铜增减（检测有没有「东西」可检）；
    2) 真值框面积与「实际铜变化面积」的比值（差值检测得到的框天然比人工标注框小）；
    3) 全图未匹配的铜变化规模分布（判断是否有大面积配准残差）。

    python tools/check_dataset_alignment.py --limit 20
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pcb import paths  # noqa: E402

from pcb.io_utils import imread  # noqa: E402


def check_case(ref_path: Path, test_path: Path, gt_path: Path, thresh: int = 110) -> Dict[str, Any]:
    ref = cv2.cvtColor(imread(ref_path), cv2.COLOR_BGR2GRAY)
    test = cv2.cvtColor(imread(test_path), cv2.COLOR_BGR2GRAY)
    ref_bin = (ref > thresh).astype(np.uint8)
    test_bin = (test > thresh).astype(np.uint8)
    missing = ref_bin & (1 - test_bin)          # 铜减少
    extra = test_bin & (1 - ref_bin)            # 铜增加
    change = (missing | extra).astype(np.uint8)

    data = json.loads(gt_path.read_text(encoding="utf-8"))
    defects = data.get("defects", data) if isinstance(data, dict) else data

    rows: List[Dict[str, Any]] = []
    for d in defects:
        x, y, w, h = (int(v) for v in d["bbox"])
        sub = (slice(y, y + h), slice(x, x + w))
        miss_px = int(missing[sub].sum())
        extra_px = int(extra[sub].sum())
        rows.append({
            "type": d.get("type"),
            "bbox": [x, y, w, h],
            "gt_area": w * h,
            "copper_lost": miss_px,
            "copper_added": extra_px,
            "change_px": miss_px + extra_px,
            "change_ratio": round((miss_px + extra_px) / float(max(1, w * h)), 3),
        })

    n_lbl, _labels, stats, _cent = cv2.connectedComponentsWithStats(change, connectivity=8)
    areas = sorted((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_lbl)), reverse=True)
    return {
        "case": test_path.stem,
        "image_size": [int(ref.shape[1]), int(ref.shape[0])],
        "copper_lost_px": int(missing.sum()),
        "copper_added_px": int(extra.sum()),
        "change_components": len(areas),
        "change_top_areas": areas[:8],
        "gt": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="核对标注框与图像中实际铜变化的一致性")
    ap.add_argument("--data", default=None, help="数据集目录（默认自动解析）")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--thresh", type=int, default=110)
    args = ap.parse_args()

    root = Path(args.data) if args.data else paths.converted_dir()
    tests = sorted((root / "test").glob("test_*.png"))
    if not tests:
        raise SystemExit(f"未找到待检图：{root / 'test'}")

    ratios: List[float] = []
    covered = total = 0
    for tp in tests[: args.limit]:
        case_id = tp.stem[len("test_"):]
        rp = root / "reference" / f"ref_{case_id}.png"
        gp = root / "annotations" / f"test_{case_id}.json"
        if not (rp.exists() and gp.exists()):
            continue
        r = check_case(rp, tp, gp, args.thresh)
        print(f"[{r['case']}] 铜减少={r['copper_lost_px']} 铜增加={r['copper_added_px']} "
              f"差异连通域={r['change_components']} 最大差异块={r['change_top_areas'][:4]}")
        for row in r["gt"]:
            total += 1
            if row["change_px"] >= 30:
                covered += 1
            ratios.append(row["change_ratio"])
            print(f"    {row['type']:<4} 框={row['bbox']} 框面积={row['gt_area']} "
                  f"铜减少={row['copper_lost']} 铜增加={row['copper_added']} "
                  f"变化/框面积={row['change_ratio']}")
    if ratios:
        print(f"\n汇总: 真值框 {total} 个，其中框内铜变化>=30px 的 {covered} 个 "
              f"({covered / max(1, total):.1%})")
        print(f"      「变化面积/真值框面积」中位数 = {statistics.median(ratios):.3f}"
              f"（差值法天然小于人工框：框内大面积是空白或未变化区域）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
