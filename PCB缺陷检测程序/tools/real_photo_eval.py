#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真实照片验证：在真实 PCB 照片上检验差分检测流程（PKU / HRIPCB 数据集）。

为什么要单独做这件事
--------------------
本项目技术路线是「参考图—待检图」成对差分，而公开的真实照片数据集（PKU-Market-PCB /
HRIPCB，693 张、6 类）只有单张缺陷照片，没有同一块板的无缺陷参考图，所以不能
直接拿真实缺陷做成对评估。本工具用两种可核对的方式在真实照片上验证流程：

1) canary（自比对 + 扰动）：同一张真实照片做旋转 / 平移 / 缩放 / 亮度 / 噪声扰动后
   再检测，理想结果是 0 个缺陷；统计误检，回答「真实光照与纹理下会不会乱报」。
2) inject（注入已知缺陷）：在真实照片上注入铜增 / 铜减缺陷（位置与尺寸已知），以原图
   为参考检测，统计检出率与定位误差，回答「真实背景上能否检出已知变化」。

两种结论都要如实写进论文：它们证明的是流程在真实图像上的可用性边界，不是真实缺陷
的检测性能（后者需要同一块板的成对实拍图，本课题没有）。

用法
----
    python tools/real_photo_eval.py --mode canary --per-class 6
    python tools/real_photo_eval.py --mode inject --per-class 6
    python tools/real_photo_eval.py --mode both  --per-class 8 --out data/real_photo
    python tools/real_photo_eval.py --mode both  --per-class 1 --limit 2      # 冒烟

输出
----
    <out>/canary/  <out>/inject/   结果图 / 清单
    <out>/summary.json             逐例数据与汇总
    <out>/summary.md               中文报表（论文可直接改写）
    <out>/overview.png             注入实验拼图（参考 | 待检 | 结果）
"""

from __future__ import annotations

import argparse
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pcb import paths  # noqa: E402

from pcb.config import Config, default_config  # noqa: E402
from pcb.io_utils import imread, imwrite, save_json  # noqa: E402
from pcb.photo import board_mask, otsu_threshold  # noqa: E402
from pcb.pipeline import run_pair  # noqa: E402

# PKU / HRIPCB 的英文类目 -> 本课题中文类目
CLASS_MAP: Dict[str, str] = {
    "Missing_hole": "针孔",
    "Mouse_bite": "鼠咬",
    "Open_circuit": "断路",
    "Short": "短路",
    "Spur": "毛刺",
    "Spurious_copper": "残铜",
}

# VOC 标注里的类名是小写下划线（missing_hole / mouse_bite / ...），与目录名大小写不同
CLASS_MAP_XML: Dict[str, str] = {
    "missing_hole": "针孔",
    "mouse_bite": "鼠咬",
    "open_circuit": "断路",
    "short": "短路",
    "spur": "毛刺",
    "spurious_copper": "残铜",
}

ADD_RADII = (6, 10)      # 铜增（残铜类）注入半径
REMOVE_RADIUS = 6        # 铜减（针孔类）注入半径


# ----------------------------------------------------------------------------- 数据
def load_voc_boxes(xml_path: Path) -> List[Dict[str, Any]]:
    """解析 VOC 标注（PKU 数据集每个 jpg 对应一个 xml）。"""
    boxes: List[Dict[str, Any]] = []
    if not xml_path.exists():
        return boxes
    root = ET.parse(xml_path).getroot()
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if bb is None:
            continue
        x1 = int(float(bb.findtext("xmin") or 0))
        y1 = int(float(bb.findtext("ymin") or 0))
        x2 = int(float(bb.findtext("xmax") or 0))
        y2 = int(float(bb.findtext("ymax") or 0))
        zh = CLASS_MAP.get(name) or CLASS_MAP_XML.get(name.lower()) or name
        boxes.append({"type": zh, "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return boxes


def iterate_photos(root: Path, per_class: int, limit: int = 0) -> List[Dict[str, Any]]:
    """按类目抽样真实照片（每类前 per_class 张）。"""
    cases: List[Dict[str, Any]] = []
    for en, zh in CLASS_MAP.items():
        img_dir = root / "images" / en
        ann_dir = root / "Annotations" / en
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.glob("*.jpg"))[:per_class]:
            cases.append({
                "class_en": en, "class_zh": zh, "image": img,
                "annotation": ann_dir / (img.stem + ".xml"),
            })
    if limit:
        cases = cases[:limit]
    return cases


# ----------------------------------------------------------------------------- 图像工具
def otsu_threshold(gray: np.ndarray) -> int:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(thr)


def conductor_mask(gray: np.ndarray, thresh: int) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return (blur > thresh).astype(np.uint8)


def sample_colors(img: np.ndarray, mask: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    flat, sel = img.reshape(-1, 3).astype(np.float32), mask.reshape(-1).astype(bool)
    if sel.sum() < 200 or (~sel).sum() < 200:
        return None
    return np.median(flat[sel], axis=0), np.median(flat[~sel], axis=0)


def blob_polygon(cx: float, cy: float, r: float, rng: np.random.Generator, n: int = 9) -> np.ndarray:
    """不规则块状轮廓（比正圆更接近真实残铜/针孔形态）。"""
    angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, n))
    pts = [[cx + r * rng.uniform(0.72, 1.18) * np.cos(a),
            cy + r * rng.uniform(0.72, 1.18) * np.sin(a)] for a in angles]
    return np.round(np.array(pts)).astype(np.int32)


def paint_blob(img: np.ndarray, poly: np.ndarray, color: np.ndarray, rng: np.random.Generator) -> None:
    """把一块带纹理的颜色填进多边形（先画掩膜，再按颜色+噪声填充，边缘轻微羽化）。"""
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    mask = cv2.GaussianBlur(mask, (3, 3), 0)
    patch = np.clip(color[None, None, :] + rng.normal(0.0, 7.0, (img.shape[0], img.shape[1], 3)), 0, 255)
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    img[:] = np.clip(img.astype(np.float32) * (1 - alpha) + patch * alpha, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- 两种实验
def make_canary_test(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    """自比对测试图：同一张照片 + 旋转/平移/缩放/亮度/噪声扰动。"""
    h, w = img.shape[:2]
    angle = float(rng.uniform(-1.5, 1.5))
    scale = float(1.0 + rng.uniform(-0.004, 0.004))
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    dx, dy = float(rng.uniform(-3, 3)), float(rng.uniform(-3, 3))
    m[0, 2] += dx
    m[1, 2] += dy
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gain = float(rng.uniform(0.90, 1.10))
    out = np.clip(out.astype(np.float32) * gain + rng.normal(0.0, 2.0, out.shape), 0, 255).astype(np.uint8)
    return out, {"angle": round(angle, 3), "scale": round(scale, 4),
                 "dx": round(dx, 2), "dy": round(dy, 2), "gain": round(gain, 4)}


def make_injection(
    img: np.ndarray, rng: np.random.Generator, kind: str, radius: int,
    conductor: np.ndarray, colors: Tuple[np.ndarray, np.ndarray], margin: int = 28,
    board: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """在真实照片的**板面内**注入一块已知缺陷，返回测试图与真值框。

    board（板面掩膜）必须传入：照片里背景常常也是亮的，若只在“导体掩膜”上找位置，
    会把缺陷注入到板外背景上（检测流程会正确地忽略板外区域，导致“漏检”的假象）。
    """
    on_board = (board > 0) if board is not None else np.ones(img.shape[:2], np.uint8)
    h, w = img.shape[:2]
    copper_color, board_color = colors
    max_r = radius

    if kind == "add":      # 铜增：空白板面上多一块铜（对应「残铜」）
        cand = cv2.distanceTransform((1 - conductor).astype(np.uint8), cv2.DIST_L2, 5)
        ok = (cand > radius + 4) & (cand < 80) & on_board
        ok[: margin + max_r, :] = False
        ok[-margin - max_r:, :] = False
        ok[:, : margin + max_r] = False
        ok[:, -margin - max_r:] = False
        if not ok.any():
            return None
        ys, xs = np.nonzero(ok)
        idx = int(rng.integers(0, len(xs)))
        cx, cy = float(xs[idx]), float(ys[idx])
        poly = blob_polygon(cx, cy, radius, rng)
        out = img.copy()
        paint_blob(out, poly, copper_color, rng)
    elif kind == "remove":  # 铜减：导体上缺一块（对应「针孔 / 断路」）
        cand = cv2.distanceTransform(conductor.astype(np.uint8), cv2.DIST_L2, 5)
        ok = (cand > radius + 2) & on_board
        if not ok.any():
            return None
        ys, xs = np.nonzero(ok)
        idx = int(rng.integers(0, len(xs)))
        cx, cy = float(xs[idx]), float(ys[idx])
        poly = blob_polygon(cx, cy, radius, rng)
        out = img.copy()
        paint_blob(out, poly, board_color, rng)
    else:
        return None

    pts = poly.reshape(-1, 2)
    x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
    x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
    return {"image": out, "bbox": [x1, y1, max(2, x2 - x1), max(2, y2 - y1)],
            "kind": kind, "radius": radius, "center": [int(cx), int(cy)]}


# ----------------------------------------------------------------------------- 报表
def summarize_canary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    fp_total = sum(r["defects"] for r in rows if r["defects"] >= 0)
    bad = [r for r in rows if r["defects"] > 0]
    ncc = [r["ncc"] for r in rows if r.get("ncc") is not None]
    per_class: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        d = per_class.setdefault(r["class_zh"], {"n": 0, "defects": 0, "images_with_fp": 0})
        d["n"] += 1
        d["defects"] += max(0, r["defects"])
        d["images_with_fp"] += 1 if r["defects"] > 0 else 0
    return {
        "images": n,
        "defects_total": fp_total,
        "images_with_defects": len(bad),
        "false_positive_rate": round(len(bad) / n, 4) if n else None,
        "defects_per_image": round(fp_total / n, 3) if n else None,
        "ncc_mean": round(float(np.mean(ncc)), 4) if ncc else None,
        "ncc_min": round(float(np.min(ncc)), 4) if ncc else None,
        "per_class": per_class,
    }


def summarize_inject(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [r for r in rows if not r.get("skipped")]
    n = len(valid)
    hit = sum(1 for r in valid if r.get("loc_tp"))
    per_kind: Dict[str, Dict[str, Any]] = {}
    for r in valid:
        key = f"{'铜增' if r['kind'] == 'add' else '铜减'}-r{r['radius']}"
        d = per_kind.setdefault(key, {"n": 0, "hit": 0, "fp": 0})
        d["n"] += 1
        d["hit"] += 1 if r.get("loc_tp") else 0
        d["fp"] += int(r.get("fp") or 0)
    for d in per_kind.values():
        d["detect_rate"] = round(d["hit"] / d["n"], 4) if d["n"] else None
    errs = [r["center_error"] for r in valid if r.get("center_error") is not None]
    return {
        "cases": n,
        "detected": hit,
        "detect_rate": round(hit / n, 4) if n else None,
        "false_positives_total": sum(int(r.get("fp") or 0) for r in valid),
        "center_error_mean_px": round(float(np.mean(errs)), 2) if errs else None,
        "per_kind": per_kind,
        "skipped_no_room": sum(1 for r in rows if r.get("skipped")),
    }


def write_markdown(out: Path, canary: Optional[Dict[str, Any]], inject: Optional[Dict[str, Any]],
                   cfg_used: Dict[str, Any]) -> Path:
    lines = [
        "# 真实照片验证结果（PKU / HRIPCB 数据集）",
        "",
        "> 由 tools/real_photo_eval.py 生成。两条实验分别回答「真实照片上会不会乱报」",
        "> 与「真实背景上能不能检出已知变化」，都不是真实缺陷的检测性能（真实缺陷需要",
        "> 同一块板的无缺陷参考图，公开数据集没有）。",
        "",
        f"- 数据集：{paths.real_photo_dir()}（693 张真实照片，6 类缺陷，VOC 标注）",
        f"- 参数：容差门 {cfg_used['edge_tolerance_px']} px、阈值下限 {cfg_used['threshold_floor']}、"
        f"最小面积 {cfg_used['min_area']}、导体阈值（每图 Otsu）",
        "",
    ]
    if canary:
        lines += [
            "## 一、自比对 + 扰动（canary）",
            "",
            f"- 测试图像：{canary['images']} 张；扰动：旋转 ±1.5°、平移 ±3 px、缩放 ±0.4%、亮度 ×0.9–1.1、噪声 σ=2",
            f"- 检出缺陷总数：{canary['defects_total']}（理想为 0）",
            f"- 出现误检的图像：{canary['images_with_defects']} / {canary['images']}"
            f"（误检率 {canary['false_positive_rate']}）",
            f"- 平均每图误检：{canary['defects_per_image']} 个；配准 NCC 均值 {canary['ncc_mean']}、最低 {canary['ncc_min']}",
            "",
            "| 真实照片类别 | 图像数 | 检出缺陷 | 有误检图像 |",
            "|---|---|---|---|",
        ]
        for cls, d in canary["per_class"].items():
            lines.append(f"| {cls} | {d['n']} | {d['defects']} | {d['images_with_fp']} |")
        lines.append("")
    if inject:
        lines += [
            "## 二、注入已知缺陷（inject）",
            "",
            f"- 注入次数：{inject['cases']}（铜增 r=6/10 px、铜减 r=6 px，位置随机但保证在板面/导体上）",
            f"- 定位检出：{inject['detected']} / {inject['cases']}（{inject['detect_rate']}）",
            f"- 平均定位误差：{inject['center_error_mean_px']} px；额外误检 {inject['false_positives_total']} 个",
            "",
            "| 注入类型 | 次数 | 检出 | 检出率 | 额外误检 |",
            "|---|---|---|---|---|",
        ]
        for kind, d in inject["per_kind"].items():
            lines.append(f"| {kind} | {d['n']} | {d['hit']} | {d['detect_rate']} | {d['fp']} |")
        lines.append("")
    p = out / "summary.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


# ----------------------------------------------------------------------------- 主流程
def make_config(args: argparse.Namespace) -> Config:
    """照片的导体阈值由流水线按每图 Otsu 自动处理（pcb/photo.py），这里只做基础配置。"""
    cfg = default_config()
    cfg.save_debug = False
    cfg.eval_iou_thresh = 0.3
    cfg.override(**dict(kv.split("=", 1) for kv in args.set if "=" in kv))
    return cfg


def build_overview(items: List[Dict[str, np.ndarray]], out: Path, width: int = 380) -> Optional[Path]:
    """拼图：每行「参考图 | 待检图 | 检测结果」。"""
    if not items:
        return None
    rows = []
    for it in items:
        thumbs = []
        for key in ("ref", "test", "result"):
            im = it[key]
            scale = width / im.shape[1]
            thumbs.append(cv2.resize(im, (width, max(1, int(im.shape[0] * scale))), interpolation=cv2.INTER_AREA))
        h = max(t.shape[0] for t in thumbs)
        row = []
        for t in thumbs:
            if t.shape[0] < h:
                t = cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
            row.append(t)
            row.append(cv2.copyMakeBorder(t, 0, 0, 0, 4, cv2.BORDER_CONSTANT, value=(30, 30, 30)))
        rows.append(np.hstack(row[:-1]))
    grid = np.vstack(rows + [np.full((6, rows[0].shape[1], 3), 30, np.uint8)])
    p = out / "overview.png"
    imwrite(p, grid)
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description="真实照片验证（canary 误检 / inject 注入检出）")
    ap.add_argument("--mode", choices=["canary", "inject", "both"], default="both")
    ap.add_argument("--per-class", type=int, default=6, help="每个缺陷类取几张照片")
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 张（冒烟用）")
    ap.add_argument("--out", default=None, help="输出目录（默认 data/real_photo）")
    ap.add_argument("--save-images", type=int, default=9, help="最多保存多少例结果图")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="覆盖参数")
    ap.add_argument("--seed", type=int, default=20261021)
    args = ap.parse_args()

    root = paths.real_photo_dir()
    out = Path(args.out) if args.out else paths.PROJECT_DIR / "data" / "real_photo"
    (out / "canary").mkdir(parents=True, exist_ok=True)
    (out / "inject").mkdir(parents=True, exist_ok=True)

    cases = iterate_photos(root, args.per_class, args.limit)
    if not cases:
        raise SystemExit(f"未找到真实照片：{root / 'images'}（先按 数据集/说明.md 下载）")
    print(f"数据: {root} | 照片: {len(cases)} 张 | 输出: {out}")

    rng = np.random.default_rng(args.seed)
    canary_rows: List[Dict[str, Any]] = []
    inject_rows: List[Dict[str, Any]] = []
    overview_items: List[Dict[str, np.ndarray]] = []
    saved = 0
    t0 = time.time()
    base_cfg = make_config(args)

    for i, case in enumerate(cases):
        img = imread(case["image"])
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thresh = otsu_threshold(gray)          # 仅用于本工具「注入缺陷」时定位板面/导体
        cfg = make_config(args)                # 检测流程内部会再按每图 Otsu 自适应
        conductor = conductor_mask(gray, thresh)
        board = board_mask(img)                    # 注入只允许落在板面内
        conductor = conductor & board
        colors = sample_colors(img, conductor)
        tag_base = f"{case['class_en']}_{case['image'].stem}"

        if args.mode in ("canary", "both"):
            test, meta = make_canary_test(img, rng)
            test_path = out / "canary" / f"{tag_base}_perturbed.png"
            imwrite(test_path, test)
            try:
                res = run_pair(case["image"], test_path, out / "canary", cfg=cfg, tag=tag_base,
                               save=False, save_images=False)
                row = {"case": tag_base, "class_zh": case["class_zh"], "defects": len(res["defects"]),
                       "ncc": res["registration"]["ncc_after"], **meta}
            except Exception as exc:  # noqa: BLE001
                row = {"case": tag_base, "class_zh": case["class_zh"], "defects": -1, "error": str(exc)}
            finally:
                if i >= 3:   # 只留前 3 张扰动图供查看，其余用完即删
                    test_path.unlink(missing_ok=True)
            canary_rows.append(row)

        if args.mode in ("inject", "both") and colors is not None:
            plans = [("add", r) for r in ADD_RADII] + [("remove", REMOVE_RADIUS)]
            for kind, radius in plans:
                inj = make_injection(img, rng, kind, radius, conductor, colors, board=board)
                if inj is None:
                    inject_rows.append({"case": tag_base, "class_zh": case["class_zh"],
                                        "kind": kind, "radius": radius, "skipped": True})
                    continue
                tag = f"{tag_base}_{kind}_r{radius}"
                test_path = out / "inject" / f"{tag}_test.png"
                imwrite(test_path, inj["image"])
                gt_path = out / "inject" / f"{tag}_gt.json"
                save_json(gt_path, {"defects": [{"type": "未分类", "bbox": inj["bbox"]}]})
                do_save = saved < args.save_images
                try:
                    res = run_pair(case["image"], test_path, out / "inject", cfg=cfg, gt_path=gt_path,
                                   tag=tag, save=do_save, save_images=do_save)
                    loc = res.get("metrics_loc") or {}
                    row = {"case": tag_base, "class_zh": case["class_zh"], "kind": kind, "radius": radius,
                           "bbox": inj["bbox"], "ncc": res["registration"]["ncc_after"],
                           "defects": len(res["defects"]),
                           "loc_tp": bool(loc.get("tp")), "fp": loc.get("fp"),
                           "center_error": (loc.get("mean_center_error_px") if loc.get("tp") else None),
                           "pred_types": [d["type"] for d in res["defects"]]}
                    if do_save:
                        overview_items.append({"ref": img, "test": inj["image"],
                                               "result": res["result_image"]})
                        saved += 1
                    else:
                        # 没保存结果图的用例：待检图与真值文件用完即删（可凭 --seed 复现）
                        test_path.unlink(missing_ok=True)
                        gt_path.unlink(missing_ok=True)
                except Exception as exc:  # noqa: BLE001
                    row = {"case": tag_base, "class_zh": case["class_zh"], "kind": kind,
                           "radius": radius, "skipped": True, "error": str(exc)}
                inject_rows.append(row)

        if (i + 1) % 5 == 0:
            print(f"  进度 {i + 1}/{len(cases)}  用时 {time.time() - t0:.1f}s")

    cfg_used = {
        "edge_tolerance_px": base_cfg.extract.edge_tolerance_px,
        "threshold_floor": base_cfg.extract.threshold_floor,
        "min_area": base_cfg.postprocess.min_area,
    }
    summary_canary = summarize_canary(canary_rows) if canary_rows else None
    summary_inject = summarize_inject(inject_rows) if inject_rows else None
    save_json(out / "summary.json", {
        "dataset": str(root), "seed": args.seed,
        "canary": {"summary": summary_canary, "rows": canary_rows},
        "inject": {"summary": summary_inject, "rows": inject_rows},
        "config": cfg_used,
    })
    write_markdown(out, summary_canary, summary_inject, cfg_used)
    build_overview(overview_items, out)

    print("\n===== 结果 =====")
    if summary_canary:
        print(f"canary: {summary_canary['images']} 张照片，检出缺陷 {summary_canary['defects_total']} 个，"
              f"误检率 {summary_canary['false_positive_rate']}，NCC 均值 {summary_canary['ncc_mean']}")
    if summary_inject:
        print(f"inject: 注入 {summary_inject['cases']} 次，检出 {summary_inject['detected']} 次"
              f"（{summary_inject['detect_rate']}），定位误差 {summary_inject['center_error_mean_px']} px")
    print(f"输出: {out}（summary.md / summary.json / overview.png）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())