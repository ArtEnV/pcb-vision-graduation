"""模块三（前半）：几何特征提取与规则分类。

特征（对应开题报告的“六维几何特征”）：
    面积、周长、外接矩形、长宽比、圆形度、位置
形态判据（把 PCB 布线规则翻译成可计算的量）：
    与参考图导体的重合比例 overlap_ratio、环带被导体包围比例 ring_ratio、
    主轴两端是否搭在导体上 end_touch、是否接触导体 touches_conductor

规则表（按顺序命中，第 1 条优先）：
    规则1 针孔：完全落在导体内部、四周被导体包围、近似圆形、面积小
    规则2 断路：缺陷位于原导体之上，且把导体彻底切断（局部连通性判据 cut_count>=2）
    规则2b 鼠咬：缺陷位于原导体之上，但导体仍连通（边缘被啃掉一个缺口）
    规则3 短路：缺陷位于两条导体之间的间隙、细长、主轴两端均搭在导体上
    规则4 毛刺：与导体相接但大部分凸出于导体外、面积小
    规则5 残铜：完全落在空白区、不接触任何导体
    规则6 未分类：不满足上述判据（保留输出而不强行归类，交人工复核）

类别命名与公开数据集 DeepPCB 的对应关系（open/short/mousebite/spur/copper/pin-hole）
见 tools/deeppcb_to_dataset.py 的类别映射表。
"""

import math
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from .config import ClassifyConfig

DEFECT_TYPES = ("短路", "断路", "鼠咬", "毛刺", "针孔", "残铜", "未分类")
# 绘图降级用 ASCII 代号（cv2.putText 无法渲染中文时的兜底）
ASCII_CODE = {
    "短路": "SHORT",
    "断路": "OPEN",
    "鼠咬": "MOUSEBITE",
    "毛刺": "SPUR",
    "针孔": "PINHOLE",
    "残铜": "RESIDUE",
    "未分类": "UNKNOWN",
}


def build_conductor(ref_gray: np.ndarray, cfg: ClassifyConfig) -> np.ndarray:
    """参考图导体（铜）二值掩膜：导体=1，基板=0。"""
    k = cfg.ref_blur_ksize | 1
    blurred = cv2.GaussianBlur(ref_gray, (k, k), 0) if k >= 3 else ref_gray
    _lvl, binary = cv2.threshold(blurred, cfg.ref_conductor_thresh, 1, cv2.THRESH_BINARY)
    return binary.astype(np.uint8)


def reference_stats(ref_gray: np.ndarray, conductor: np.ndarray) -> Dict[str, float]:
    """参考图统计量：导体均值、基板均值、两者对比度（用于差分强度归一化）。"""
    copper = float(ref_gray[conductor > 0].mean()) if int(conductor.sum()) else 0.0
    substrate = float(ref_gray[conductor == 0].mean()) if int((conductor == 0).sum()) else 0.0
    return {"copper": round(copper, 2), "substrate": round(substrate, 2),
            "contrast": round(max(1.0, copper - substrate), 2)}


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    k = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    return cv2.dilate(mask, k, iterations=1)


def component_features(comp: Dict[str, Any], conductor: np.ndarray, cfg: ClassifyConfig,
                       ref_stats: Dict[str, float] | None = None) -> Dict[str, Any]:
    """单个候选连通域的几何特征与形态判据特征。

    contrast_ratio = 连通域平均差分强度 / 参考图的「导体-基板对比度」：
        铜被真正增减时接近 1；仅由配准残差在边缘挤出的细条明显偏低。
        用参考图自身统计量做归一化，换数据集/换成像条件时无需手工设灰度阈值。
    """
    contrast = float((ref_stats or {}).get("contrast", 0.0)) or 1.0
    mask = comp["mask"].astype(np.uint8)
    area = int(comp["area"])

    contours, _hier = cv2.findContours(mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea) if contours else None
    perimeter = float(cv2.arcLength(cnt, True)) if cnt is not None else 0.0
    contour_area = float(cv2.contourArea(cnt)) if cnt is not None else float(area)
    circularity = 4.0 * math.pi * contour_area / (perimeter ** 2) if perimeter > 1e-6 else 0.0
    circularity = float(min(circularity, 1.0))

    # 主轴（PCA，不依赖 minAreaRect 角度约定的版本差异）
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    major_dir = eigvecs[:, order[0]]
    minor_dir = eigvecs[:, order[1]]
    proj_major = centered @ major_dir
    proj_minor = centered @ minor_dir
    major_len = float(proj_major.max() - proj_major.min()) + 1.0
    minor_len = float(proj_minor.max() - proj_minor.min()) + 1.0
    aspect = major_len / max(1e-3, minor_len)
    half_len = major_len / 2.0

    w, h = max(1, int(comp["w"])), max(1, int(comp["h"]))
    overlap_ratio = float(conductor[mask > 0].mean()) if area else 0.0

    ring = _dilate(mask, cfg.ring_radius) & (1 - mask)
    ring_ratio = float(conductor[ring > 0].mean()) if int(ring.sum()) else 0.0

    touches_conductor = bool((_dilate(mask, cfg.ring_radius) & conductor).any())

    conductor_tol = _dilate(conductor, 1)
    end_touch = 0
    for sign in (-1.0, 1.0):
        end = mean + major_dir * (sign * (half_len + cfg.ring_radius))
        ex, ey = int(round(float(end[0]))), int(round(float(end[1])))
        if 0 <= ey < conductor_tol.shape[0] and 0 <= ex < conductor_tol.shape[1]:
            if conductor_tol[ey, ex]:
                end_touch += 1

    cut_count = _conductor_cut_count(comp, mask, conductor, cfg)
    penetration = _penetration_ratio(comp, mask, conductor)

    return {
        "area": area,
        "perimeter": round(perimeter, 2),
        "w": w, "h": h,
        "aspect": round(float(aspect), 3),
        "circularity": round(circularity, 3),
        "extent": round(area / float(w * h), 3),
        "cx": round(float(comp["cx"]), 2),
        "cy": round(float(comp["cy"]), 2),
        "overlap_ratio": round(overlap_ratio, 3),
        "ring_ratio": round(ring_ratio, 3),
        "end_touch": int(end_touch),
        "touches_conductor": touches_conductor,
        "cut_count": int(cut_count),
        "penetration": round(float(penetration), 3),
        "mean_diff": float(comp.get("mean_diff", 0.0)),
        "max_diff": float(comp.get("max_diff", 0.0)),
        "contrast_ratio": round(float(comp.get("mean_diff", 0.0)) / contrast, 3),
    }


def _penetration_ratio(comp: Dict[str, Any], mask: np.ndarray, conductor: np.ndarray,
                       win: int = 24) -> float:
    """贯穿度：缺陷在导体内部的最大深度 / 该局部导体的脊线深度（半宽度）。

    距离变换给出每个导体像素到最近背景的距离：导体中心线上最大（≈半宽度），边缘处最小。
    - 断路：铜被整条切断，缺陷像素必然穿过中心线 → 贯穿度 ≈ 1
    - 鼠咬/缺口：只在导体边缘啃掉一块 → 缺陷像素始终靠近边缘 → 贯穿度明显小于 1

    之所以不用「挖掉缺陷后导体是否分成两块」的连通性判据：差分掩膜受阈值与形态学影响，
    未必严丝合缝覆盖整条切口，残留 1–2 像素的桥就会让连通性判据失效（实测在合成样本上
    就是把断路误判成鼠咬）。贯穿度只依赖距离变换，对掩膜边缘的像素级误差稳健得多。
    """
    h, w = conductor.shape[:2]
    x0 = max(0, int(comp["x"]) - win)
    y0 = max(0, int(comp["y"]) - win)
    x1 = min(w, int(comp["x"]) + int(comp["w"]) + win)
    y1 = min(h, int(comp["y"]) + int(comp["h"]) + win)
    cond_win = conductor[y0:y1, x0:x1]
    defect_win = mask[y0:y1, x0:x1]
    overlap = defect_win & cond_win
    if cond_win.size == 0 or int(overlap.sum()) == 0:
        return 0.0
    n_labels, labels = cv2.connectedComponents(cond_win, connectivity=8)
    touched = sorted(set(np.unique(labels[overlap > 0]).tolist()) - {0})
    if not touched:
        return 0.0
    local = np.isin(labels, touched).astype(np.uint8)
    dist = cv2.distanceTransform(local * 255, cv2.DIST_L2, 3)
    ridge = float(dist[local > 0].max()) if int(local.sum()) else 0.0
    if ridge <= 0:
        return 0.0
    depth = float(dist[overlap > 0].max())
    return float(min(depth / ridge, 1.0))


def _conductor_cut_count(comp: Dict[str, Any], mask: np.ndarray, conductor: np.ndarray,
                         cfg: ClassifyConfig, win: int = 24) -> int:
    """局部连通性判据：把缺陷区域从参考导体中挖掉后，与之相邻的导体分成几块。

    语义：导体的铜被去除时——若缺陷把导体彻底切断（断路），两侧导体彼此分离，
    相邻导体至少分成 2 块；若只是导体边缘被啃掉一个缺口（鼠咬/缺口），
    导体仍然连通，相邻导体只有 1 块。

    这是把「断路 = 导体被切断」这条物理定义直接翻译成可计算量的做法，
    比单纯用长宽比更贴近缺陷的物理本质（长宽比对近似方形的切断区域会失效）。
    """
    h, w = conductor.shape[:2]
    x0 = max(0, int(comp["x"]) - win)
    y0 = max(0, int(comp["y"]) - win)
    x1 = min(w, int(comp["x"]) + int(comp["w"]) + win)
    y1 = min(h, int(comp["y"]) + int(comp["h"]) + win)
    cond_win = conductor[y0:y1, x0:x1]
    defect_win = mask[y0:y1, x0:x1]
    if cond_win.size == 0 or int(cond_win.sum()) == 0:
        return 0
    seeds = (_dilate(defect_win, cfg.ring_radius) & cond_win) & (1 - defect_win)
    if int(seeds.sum()) == 0:
        return 0
    remaining = cond_win & (1 - defect_win)
    _n, labels = cv2.connectedComponents(remaining, connectivity=8)
    return len(set(np.unique(labels[seeds > 0]).tolist()) - {0})


def classify_features(feats: Dict[str, Any], cfg: ClassifyConfig) -> Tuple[str, str]:
    """规则分类，返回 (缺陷类型, 命中规则)。"""
    if (
        feats["overlap_ratio"] >= cfg.hole_overlap_min
        and feats["ring_ratio"] >= cfg.hole_ring_ratio_min
        and feats["circularity"] >= cfg.hole_circularity_min
        and feats["aspect"] <= cfg.hole_aspect_max
        and feats["area"] <= cfg.hole_area_max
    ):
        return "针孔", "规则1-导体内部小圆孔"
    if feats["overlap_ratio"] >= cfg.break_overlap_min and feats["penetration"] >= cfg.break_penetration_min:
        return "断路", "规则2-导体被整条切断(贯穿度判据)"
    if feats["overlap_ratio"] >= cfg.break_overlap_min:
        return "鼠咬", "规则2b-导体边缘缺口(铜被啃掉但未贯穿)"
    if (
        feats["overlap_ratio"] <= cfg.short_overlap_max
        and feats["aspect"] >= cfg.short_aspect_min
        and feats["end_touch"] >= cfg.short_end_touch
    ):
        return "短路", "规则3-间隙桥接两条导体"
    if (
        feats["touches_conductor"]
        and feats["overlap_ratio"] <= cfg.spur_overlap_max
        and feats["area"] <= cfg.spur_area_max
    ):
        return "毛刺", "规则4-导体边缘凸出"
    if (not feats["touches_conductor"]) and feats["overlap_ratio"] <= cfg.residue_overlap_max:
        return "残铜", "规则5-空白区残留铜"
    return "未分类", "规则6-形态不满足上述判据"


def classify_components(
    comps: List[Dict[str, Any]], conductor: np.ndarray, cfg: ClassifyConfig,
    ref_stats: Dict[str, float] | None = None
) -> List[Dict[str, Any]]:
    """对所有候选连通域提取特征并分类。"""
    defects: List[Dict[str, Any]] = []
    for idx, comp in enumerate(comps, start=1):
        feats = component_features(comp, conductor, cfg, ref_stats=ref_stats)
        dtype, rule = classify_features(feats, cfg)
        item: Dict[str, Any] = {
            "id": idx,
            "type": dtype,
            "rule": rule,
            "x": int(comp["x"]),
            "y": int(comp["y"]),
            "mask": comp["mask"],
            "label": comp["label"],
        }
        item.update(feats)
        defects.append(item)
    return defects
