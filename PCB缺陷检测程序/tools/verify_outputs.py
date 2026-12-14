#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""输出自检：核对结果图上每个缺陷是否真的按类别颜色画出了标注框。

用途：避免「检测到了但图上没画出来」这类可视化链路故障被漏掉——
缺陷清单（json）与结果图（png）必须一致，否则答辩现场演示会出问题。

    python tools/verify_outputs.py --out ../data/outputs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pcb import paths  # noqa: E402

from pcb.io_utils import imread  # noqa: E402
from pcb.visualize import COLORS  # noqa: E402


def check_pair(result_png: Path, defects_json: Path, tol: int = 40, min_px: int = 20) -> Dict[str, Any]:
    """核对单个结果图与其缺陷清单是否一致。"""
    img = imread(result_png)
    defects: List[Dict[str, Any]] = json.loads(defects_json.read_text(encoding="utf-8"))
    h, w = img.shape[:2]
    per_defect = []
    for d in defects:
        color = np.array(COLORS.get(d["type"], (150, 150, 150)), np.int16)
        x0 = max(0, int(d["x"]) - 3)
        y0 = max(0, int(d["y"]) - 3)
        x1 = min(w - 1, int(d["x"]) + int(d["w"]) + 3)
        y1 = min(h - 1, int(d["y"]) + int(d["h"]) + 3)
        roi = img[y0:y1 + 1, x0:x1 + 1].astype(np.int16)
        dist = np.abs(roi - color).sum(axis=2)
        matched = int((dist <= tol * 3).sum())
        per_defect.append({
            "id": d["id"], "type": d["type"],
            "bbox": [d["x"], d["y"], d["w"], d["h"]],
            "color_matched_px": matched,
            "ok": matched >= min_px,
        })
    ok = bool(defects) and all(p["ok"] for p in per_defect)
    if not defects:
        ok = True  # 无缺陷的合格板：图上不应有标注框，直接判过
    return {"result_png": str(result_png), "defects": len(defects), "per_defect": per_defect, "ok": ok}


def main() -> int:
    ap = argparse.ArgumentParser(description="核对结果图与缺陷清单的一致性")
    ap.add_argument("--out", default=str(paths.outputs_dir()))
    args = ap.parse_args()

    out_dir = Path(args.out)
    pairs = []
    for png in sorted(out_dir.glob("*_result.png")):
        js = out_dir / png.name.replace("_result.png", "_defects.json")
        if js.exists():
            pairs.append((png, js))

    if not pairs:
        print(f"未找到可核对的结果图: {out_dir}")
        return 2

    all_ok = True
    for png, js in pairs:
        r = check_pair(png, js)
        all_ok = all_ok and r["ok"]
        flag = "PASS" if r["ok"] else "FAIL"
        print(f"[{flag}] {png.name}: 缺陷 {r['defects']} 个")
        for p in r["per_defect"]:
            mark = "ok " if p["ok"] else "BAD"
            print(f"    {mark} #{p['id']} {p['type']} 框={p['bbox']} 命中像素={p['color_matched_px']}")
    print(("全部通过: " if all_ok else "存在未通过项: ") + f"{len(pairs)} 张结果图")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
