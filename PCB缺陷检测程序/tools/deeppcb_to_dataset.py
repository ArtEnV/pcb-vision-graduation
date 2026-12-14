#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DeepPCB 数据集转换：把官方标注转成本项目的图像对 + JSON 真值格式。

DeepPCB 原始格式（PCBData/groupXXXXX/XXXXXXXX/）：
    XXXXXXXX_test.jpg   待检图（含缺陷，640x640）
    XXXXXXXX_temp.jpg   无缺陷模板图
    XXXXXXXX.txt        标注，每行 "x1,y1,x2,y2,type"
    type: 1-open, 2-short, 3-mousebite, 4-spur, 5-copper, 6-pin-hole

原始类别 -> 本课题类别（规则分类表的类别名）：
    1 open       -> 断路   （导体被切断）
    2 short      -> 短路
    3 mousebite  -> 鼠咬   （导体边缘被啃掉缺口，导体仍连通）
    4 spur       -> 毛刺
    5 copper     -> 残铜
    6 pin-hole   -> 针孔

官方评测口径（README）：IoU > 0.33 且类别一致才算命中，因此批量评估建议
    --set eval_iou_thresh=0.33

用法：
    python tools/deeppcb_to_dataset.py --split test   # 默认从 工作区/数据集/DeepPCB原始 读、
                                                      # 写到 工作区/数据集/DeepPCB测试集
    python tools/deeppcb_to_dataset.py --split all --limit 50
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pcb import paths  # noqa: E402

from pcb.io_utils import imread, imwrite, save_json  # noqa: E402

DEEPPCB_CLASS_MAP: Dict[int, str] = {
    1: "断路",
    2: "短路",
    3: "鼠咬",
    4: "毛刺",
    5: "残铜",
    6: "针孔",
}
DEEPPCB_CLASS_NAME: Dict[int, str] = {
    1: "open", 2: "short", 3: "mousebite", 4: "spur", 5: "copper", 6: "pin-hole",
}


def _parse_annotation(path: Path) -> List[Dict[str, object]]:
    """解析 DeepPCB 标注：x1 y1 x2 y2 type -> 本项目 bbox=[x,y,w,h]。

    注意：官方 README 写的是逗号分隔 "x1,y1,x2,y2,type"，但仓库里的实际文件是
    **空格分隔** "x1 y1 x2 y2 type"（实测 group20085/20085_not/*.txt）。因此这里
    先把逗号统一替换成空格再切分，两种写法都能吃。
    """
    defects: List[Dict[str, object]] = []
    if not path.exists():
        return defects
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        if len(parts) < 5:
            continue
        try:
            x1, y1, x2, y2 = (int(float(p)) for p in parts[:4])
            cls = int(float(parts[4]))
        except ValueError:
            continue
        if cls not in DEEPPCB_CLASS_MAP:
            continue
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        defects.append({
            "id": len(defects) + 1,
            "type": DEEPPCB_CLASS_MAP[cls],
            "src_type": DEEPPCB_CLASS_NAME[cls],
            "bbox": [x1, y1, x2 - x1 + 1, y2 - y1 + 1],
            "area": max(1, (x2 - x1 + 1)) * max(1, (y2 - y1 + 1)),
        })
    return defects


def _official_test_ids(src: Path) -> Optional[set]:
    """从 evaluation/gt/ 或 evaluation/gt.zip 读取官方测试集文件名（若存在）。"""
    ids: set = set()
    gt_dir = src / "evaluation" / "gt"
    if gt_dir.is_dir():
        ids.update(p.stem for p in gt_dir.glob("*.txt"))
        return ids or None
    gt_zip = src / "evaluation" / "gt.zip"
    if gt_zip.exists():
        with zipfile.ZipFile(gt_zip) as zf:
            for name in zf.namelist():
                stem = Path(name).stem
                if stem:
                    ids.add(stem)
        return ids or None
    return None


def convert(src: Path, out: Path, split: str = "test", limit: int = 0,
            verbose: bool = True) -> Dict[str, object]:
    pcb_root = src / "PCBData"
    if not pcb_root.is_dir():
        raise SystemExit(f"未找到 PCBData 目录：{pcb_root}（--src 应指向 DeepPCB 仓库根目录）")

    test_ids = _official_test_ids(src) if split == "test" else None
    if split == "test" and test_ids is None:
        print("[提示] 未找到 evaluation/gt 划分文件，改为转换全部图像")

    ref_dir = out / "reference"
    test_dir = out / "test"
    ann_dir = out / "annotations"
    for d in (ref_dir, test_dir, ann_dir):
        d.mkdir(parents=True, exist_ok=True)

    cases: List[Dict[str, object]] = []
    skipped = 0
    type_counter: Dict[str, int] = {}

    for group in sorted(pcb_root.iterdir()):
        if not group.is_dir():
            continue
        for case in sorted(group.iterdir()):
            if not case.is_dir() or case.name.endswith("_not"):
                continue
            # 注意：DeepPCB 的实际布局是 groupXXXXX/XXXXX/ 里平铺上百对图，
            # 标注文件并不在图像旁边，而在同级目录 groupXXXXX/XXXXX_not/ 下（同名 .txt）。
            ann_dir_candidate = case.parent / f"{case.name}_not"
            for test_jpg in sorted(case.glob("*_test.jpg")):
                case_id = test_jpg.name[: -len("_test.jpg")]
                if test_ids is not None and case_id not in test_ids:
                    continue
                temp_jpg = case / f"{case_id}_temp.jpg"
                ann_txt = ann_dir_candidate / f"{case_id}.txt"
                if not ann_txt.exists():
                    ann_txt = case / f"{case_id}.txt"
                if not temp_jpg.exists():
                    skipped += 1
                    continue
                defects = _parse_annotation(ann_txt) if ann_txt.exists() else []
                if not defects:
                    skipped += 1
                    continue
                if limit and len(cases) >= limit:
                    break

                test_img = imread(test_jpg)
                ref_img = imread(temp_jpg)
                h, w = test_img.shape[:2]
                imwrite(test_dir / f"test_{case_id}.png", test_img)
                imwrite(ref_dir / f"ref_{case_id}.png", ref_img)
                save_json(ann_dir / f"test_{case_id}.json", {
                    "image": f"test_{case_id}.png",
                    "reference": f"ref_{case_id}.png",
                    "size": [w, h],
                    "source": "DeepPCB",
                    "source_case": case_id,
                    "split": split,
                    "note": "由 tools/deeppcb_to_dataset.py 转换；bbox 为 DeepPCB 原始标注框 [x,y,w,h]",
                    "defects": defects,
                })
                for d in defects:
                    key = str(d["type"])
                    type_counter[key] = type_counter.get(key, 0) + 1
                cases.append({"case": case_id, "defects": len(defects)})
                if verbose and len(cases) % 25 == 0:
                    print(f"[转换] 已完成 {len(cases)} 例 ...")
        if limit and len(cases) >= limit:
            break

    summary = {
        "source": str(src),
        "out": str(out),
        "split": split,
        "cases": len(cases),
        "skipped": skipped,
        "defect_total": sum(int(c["defects"]) for c in cases),
        "defect_by_type": type_counter,
        "official_test_ids": len(test_ids) if test_ids else None,
    }
    save_json(out / "manifest.json", summary)
    if verbose:
        print(f"[转换] 完成: {summary['cases']} 例, 缺陷 {summary['defect_total']} 个 -> {out}")
        print(f"[转换] 类别分布: {type_counter}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepPCB -> 本项目数据格式")
    ap.add_argument("--src", default=None, help="DeepPCB 仓库根目录（含 PCBData；默认自动解析）")
    ap.add_argument("--out", default=None, help="输出目录（默认 数据集\\DeepPCB测试集）")
    ap.add_argument("--split", default="test", choices=("test", "all"), help="test=官方测试集（默认）")
    ap.add_argument("--limit", type=int, default=0, help="仅转换前 N 例（0=不限）")
    args = ap.parse_args()
    src = Path(args.src) if args.src else paths.raw_deeppcb_dir()
    out = Path(args.out) if args.out else paths.converted_dir()
    convert(src, out, split=args.split, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
