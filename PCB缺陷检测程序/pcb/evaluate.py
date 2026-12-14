"""检测结果评估：与真值（标注）比对，给出准确率 / 误检 / 漏检指标。

匹配规则：检测框与真值框 IoU 不小于阈值，且类别一致时判为命中（TP）。
    TP 命中、FP 误检（检测到但真值没有 / 类别不符）、FN 漏检（真值有但没检测到）。
"""

from typing import Any, Dict, List, Sequence, Tuple

import math


def iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def _box(item: Dict[str, Any]) -> List[float]:
    if "bbox" in item:
        return [float(v) for v in item["bbox"]]
    return [float(item["x"]), float(item["y"]), float(item["w"]), float(item["h"])]


def match_defects(
    gt: List[Dict[str, Any]],
    det: List[Dict[str, Any]],
    iou_thresh: float = 0.3,
    require_type: bool = True,
    match_center: bool = False,
) -> Dict[str, Any]:
    """贪心匹配：按 IoU 从大到小匹配，类别不一致不算命中（计入误检与漏检）。

    match_center=True 时改用「检测框中心落进真值框」作为命中条件（仍按 IoU 排序）。
    为什么需要这个口径：DeepPCB 的人工真值框比「实际铜变化区域」大约大 3 倍线性尺度
    （实测框内铜变化只占框面积的 12% 左右），而差值类方法只能输出铜变化的范围，
    因此用 IoU≥0.33 会系统性低估定位能力；两个口径都给出来，才是诚实的报告方式。
    """
    pairs: List[Tuple[float, int, int, bool]] = []
    for gi, g in enumerate(gt):
        gb = _box(g)
        gcx, gcy = gb[0] + gb[2] / 2.0, gb[1] + gb[3] / 2.0
        for di, d in enumerate(det):
            db = _box(d)
            score = iou_xywh(gb, db)
            if match_center:
                dcx, dcy = db[0] + db[2] / 2.0, db[1] + db[3] / 2.0
                inside = (gb[0] <= dcx <= gb[0] + gb[2]) and (gb[1] <= dcy <= gb[1] + gb[3])
                if not inside:
                    continue
            elif score < iou_thresh:
                continue
            type_ok = str(g.get("type", "")) == str(d.get("type", ""))
            pairs.append((score, gi, di, type_ok))
    pairs.sort(key=lambda p: p[0], reverse=True)
    used_gt, used_det = set(), set()
    matches: List[Dict[str, Any]] = []
    for score, gi, di, type_ok in pairs:
        if gi in used_gt or di in used_det:
            continue
        if require_type and not type_ok:
            continue
        used_gt.add(gi)
        used_det.add(di)
        g, d = gt[gi], det[di]
        gc, dc = _box(g), _box(d)
        dist = math.hypot((gc[0] + gc[2] / 2) - (dc[0] + dc[2] / 2),
                          (gc[1] + gc[3] / 2) - (dc[1] + dc[3] / 2))
        matches.append({
            "gt_index": gi, "det_index": di, "iou": round(score, 4),
            "gt_type": g.get("type"), "det_type": d.get("type"), "type_ok": type_ok,
            "center_error_px": round(dist, 2),
        })
    false_positive = [{"det_index": i, "type": det[i].get("type"), "bbox": _box(det[i])}
                      for i in range(len(det)) if i not in used_det]
    false_negative = [{"gt_index": i, "type": gt[i].get("type"), "bbox": _box(gt[i])}
                      for i in range(len(gt)) if i not in used_gt]
    return {"matches": matches, "false_positive": false_positive, "false_negative": false_negative}


def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def evaluate(
    gt: List[Dict[str, Any]],
    det: List[Dict[str, Any]],
    iou_thresh: float = 0.3,
    require_type: bool = True,
    match_center: bool = False,
) -> Dict[str, Any]:
    """返回整体与逐类指标。"""
    res = match_defects(gt, det, iou_thresh, require_type, match_center)
    tp = len(res["matches"])
    fp = len(res["false_positive"])
    fn = len(res["false_negative"])
    classes = sorted({str(g.get("type", "")) for g in gt} | {str(d.get("type", "")) for d in det})
    per_class: Dict[str, Any] = {}
    for cls in classes:
        cls_tp = sum(1 for m in res["matches"] if str(m["gt_type"]) == cls)
        cls_fp = sum(1 for f in res["false_positive"] if str(f["type"]) == cls)
        cls_fn = sum(1 for f in res["false_negative"] if str(f["type"]) == cls)
        per_class[cls] = {
            "gt": sum(1 for g in gt if str(g.get("type")) == cls),
            "det": sum(1 for d in det if str(d.get("type")) == cls),
            "tp": cls_tp, "fp": cls_fp, "fn": cls_fn,
            **_prf(cls_tp, cls_fp, cls_fn),
        }
    metrics = {
        "iou_thresh": iou_thresh,
        "require_type": require_type,
        "match_center": match_center,
        "gt_count": len(gt),
        "det_count": len(det),
        "tp": tp, "fp": fp, "fn": fn,
        **_prf(tp, fp, fn),
        "mean_center_error_px": round(
            sum(m["center_error_px"] for m in res["matches"]) / tp, 2) if tp else None,
        "per_class": per_class,
        "matches": res["matches"],
        "false_positive": res["false_positive"],
        "false_negative": res["false_negative"],
    }
    return metrics


def format_report(metrics: Dict[str, Any]) -> str:
    """控制台友好（ASCII 安全）的指标报表。"""
    lines = [
        "-" * 62,
        f"评估: 真值 {metrics['gt_count']} 个 / 检出 {metrics['det_count']} 个 "
        f"(IoU>={metrics['iou_thresh']}, 类别须一致={metrics['require_type']})",
        f"命中 TP={metrics['tp']}  误检 FP={metrics['fp']}  漏检 FN={metrics['fn']}",
        f"精确率 P={metrics['precision']:.3f}  召回率 R={metrics['recall']:.3f}  F1={metrics['f1']:.3f}",
    ]
    if metrics.get("mean_center_error_px") is not None:
        lines.append(f"平均定位误差 = {metrics['mean_center_error_px']} px")
    lines.append(f"{'类别':<8}{'真值':>5}{'检出':>6}{'TP':>5}{'FP':>5}{'FN':>5}{'P':>8}{'R':>8}{'F1':>8}")
    for cls, m in metrics["per_class"].items():
        lines.append(
            f"{cls:<8}{m['gt']:>5}{m['det']:>6}{m['tp']:>5}{m['fp']:>5}{m['fn']:>5}"
            f"{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}"
        )
    lines.append("-" * 62)
    return "\n".join(lines)
