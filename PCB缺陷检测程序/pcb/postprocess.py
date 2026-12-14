"""模块三（后半）：后处理。

面积过滤（剔除过小噪声、异常大面积区域）、重叠合并（同一缺陷被分割成多块时合并）、
边缘伪影标记（配准无效带残留，仅标记不删除，交人工复核）。
"""

from typing import Any, Dict, List, Tuple

from .config import PostprocessConfig


def bbox_iou(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
    bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return float(inter) / float(union) if union > 0 else 0.0


def filter_by_area(defects: List[Dict[str, Any]], cfg: PostprocessConfig, image_shape: Tuple[int, int]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    h, w = image_shape[:2]
    max_area = cfg.max_area_ratio * h * w
    kept, dropped = [], []
    for d in defects:
        if d["area"] < cfg.min_area or d["area"] > max_area:
            dropped.append({**d, "drop_reason": "面积过滤"})
        else:
            kept.append(d)
    return kept, dropped


def merge_overlapping(defects: List[Dict[str, Any]], cfg: PostprocessConfig) -> Tuple[List[Dict[str, Any]], int]:
    """按 IoU 合并重叠连通域（保留面积较大者的类别，采用面积加权投票）。"""
    ordered = sorted(defects, key=lambda d: d["area"], reverse=True)
    kept: List[Dict[str, Any]] = []
    merged_count = 0
    for d in ordered:
        hit = None
        for k in kept:
            if bbox_iou(d, k) >= cfg.iou_merge:
                hit = k
                break
        if hit is None:
            kept.append(dict(d))
            continue
        merged_count += 1
        x1 = min(hit["x"], d["x"])
        y1 = min(hit["y"], d["y"])
        x2 = max(hit["x"] + hit["w"], d["x"] + d["w"])
        y2 = max(hit["y"] + hit["h"], d["y"] + d["h"])
        total = hit["area"] + d["area"] or 1
        hit["x"], hit["y"], hit["w"], hit["h"] = x1, y1, x2 - x1, y2 - y1
        hit["area"] = hit["area"] + d["area"]
        if d["area"] > hit["area"] - d["area"]:      # 面积更大者主导类别
            hit["type"], hit["rule"] = d["type"], d["rule"] + "(合并)"
        hit["merged_from"] = hit.get("merged_from", 1) + 1
    kept.sort(key=lambda d: (d["y"], d["x"]))
    for i, d in enumerate(kept, start=1):
        d["id"] = i
    return kept, merged_count


def mark_border_artifacts(defects: List[Dict[str, Any]], cfg: PostprocessConfig, image_shape: Tuple[int, int]) -> None:
    """与图幅边界相连的区域标记为疑似边缘伪影（仅标记）。"""
    if not cfg.pad_touching:
        return
    h, w = image_shape[:2]
    for d in defects:
        if d["x"] <= 1 or d["y"] <= 1 or d["x"] + d["w"] >= w - 1 or d["y"] + d["h"] >= h - 1:
            d["border_artifact"] = True


def postprocess(defects: List[Dict[str, Any]], cfg: PostprocessConfig, image_shape: Tuple[int, int]) -> Dict[str, Any]:
    merged, merged_count = merge_overlapping(defects, cfg)
    kept, dropped = filter_by_area(merged, cfg, image_shape)
    mark_border_artifacts(kept, cfg, image_shape)
    return {"defects": kept, "dropped": dropped, "merged_count": merged_count}
