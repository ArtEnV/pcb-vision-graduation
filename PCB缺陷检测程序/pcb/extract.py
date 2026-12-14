"""模块二：差分检测与形态学处理。

流程：配准后差分 -> 平滑 -> 阈值分割（Otsu / 自适应）-> 形态学开闭运算
      -> 连通域分析，得到候选缺陷连通域。
"""

from typing import Any, Dict, List

import cv2
import numpy as np

from .config import ExtractConfig


def diff_image(ref: np.ndarray, test: np.ndarray, cfg: ExtractConfig) -> np.ndarray:
    """像素级差分（配准后的参考图与待检图）。"""
    diff = cv2.absdiff(test, ref)
    k = cfg.diff_blur_ksize | 1
    if k >= 3:
        diff = cv2.GaussianBlur(diff, (k, k), 0)
    return diff


def threshold_diff(diff: np.ndarray, cfg: ExtractConfig) -> np.ndarray:
    """阈值分割。Otsu 自适应选取阈值，并用阈值下限抑制近零差分图上的噪声过分割。"""
    if cfg.threshold_mode == "adaptive":
        block = cfg.adaptive_block | 1
        mask = cv2.adaptiveThreshold(
            diff, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, cfg.adaptive_c
        )
        return mask
    level, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if level < cfg.threshold_floor:
        _l2, mask = cv2.threshold(diff, cfg.threshold_floor, 255, cv2.THRESH_BINARY)
    return mask


def morphology(mask: np.ndarray, cfg: ExtractConfig) -> np.ndarray:
    """形态学开运算去细噪、闭运算填补断裂。"""
    out = mask
    if cfg.open_ksize >= 2:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.open_ksize, cfg.open_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k_open, iterations=cfg.open_iters)
    if cfg.close_ksize >= 2:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.close_ksize, cfg.close_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k_close, iterations=cfg.close_iters)
    return out


def connected_components(mask: np.ndarray, min_area: int, diff: np.ndarray | None = None) -> List[Dict[str, Any]]:
    """连通域分析，返回候选缺陷连通域列表（含掩膜与差分强度统计）。

    mean_diff / max_diff：连通域在差分图上的平均与最大灰度差。真实缺陷（铜被增减）
    的差分幅度接近「导体-基板对比度」；配准残差只在导体边缘挤出细条，差分幅度明显偏低，
    这一对统计量因此可以量化区分真缺陷与边缘伪影。
    """
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps: List[Dict[str, Any]] = []
    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        comp_mask = (labels == label).astype(np.uint8)
        mean_diff = max_diff = 0.0
        if diff is not None:
            vals = diff[comp_mask > 0]
            if vals.size:
                mean_diff = float(vals.mean())
                max_diff = float(vals.max())
        comps.append(
            {
                "label": label,
                "x": x, "y": y, "w": w, "h": h,
                "area": area,
                "cx": float(centroids[label][0]), "cy": float(centroids[label][1]),
                "mean_diff": round(mean_diff, 2), "max_diff": round(max_diff, 2),
                "mask": comp_mask,
            }
        )
    comps.sort(key=lambda c: c["area"], reverse=True)
    return comps


def tolerance_gate(ref_bin: np.ndarray, test_bin: np.ndarray, k: int) -> np.ndarray | None:
    """形态学容差门：把 ±k 像素以内的配准残差解释掉。

    原理（针对高对比度/已二值化的图像，例如 DeepPCB）：
        miss  = erode(参考导体, k) & ~dilate(待检导体, k)   -> 确定「铜消失」
        extra = erode(待检导体, k) & ~dilate(参考导体, k)   -> 确定「多出铜」
        gate  = miss | extra
    只有在容差带之外仍然成立的铜增减，才算真实缺陷。1–2 像素的配准残差会在
    dilate 步骤中被吸收，因此走线边缘不会整条变成伪缺陷——这正是二值图像上用
    绝对差分做检测时误检爆炸的根因（NCC 0.98 在二值图上仍意味着上万像素的边缘错位）。

    代价：比容差带更细的缺陷会被吸收（可用 edge_tolerance_px 调节，0 表示关闭）。
    """
    if k <= 0:
        return None
    kernel = np.ones((2 * k + 1, 2 * k + 1), np.uint8)
    ref_eroded = cv2.erode(ref_bin, kernel)
    test_dilated = cv2.dilate(test_bin, kernel)
    test_eroded = cv2.erode(test_bin, kernel)
    ref_dilated = cv2.dilate(ref_bin, kernel)
    missing = ref_eroded & (1 - test_dilated)
    extra = test_eroded & (1 - ref_dilated)
    return ((missing | extra) > 0).astype(np.uint8)


def extract(ref: np.ndarray, test: np.ndarray, valid_mask: np.ndarray, cfg: ExtractConfig,
            gate: np.ndarray | None = None) -> Dict[str, Any]:
    """差分检测总入口。

    gate 不为空时用它拦截「可由配准残差解释」的差分像素（见 tolerance_gate）。
    """
    diff = diff_image(ref, test, cfg)
    diff[valid_mask == 0] = 0                      # 丢弃配准边界无效带
    raw = threshold_diff(diff, cfg)
    if gate is not None and int(gate.sum()) >= 0:
        gate_expanded = gate
        if cfg.edge_tolerance_px > 0:
            k = 2 * cfg.edge_tolerance_px + 1
            gate_expanded = cv2.dilate(gate, np.ones((k, k), np.uint8))
        raw = raw & (gate_expanded * 255)
    raw[valid_mask == 0] = 0
    mask = morphology(raw, cfg)
    mask[valid_mask == 0] = 0
    comps = connected_components(mask, cfg.min_area, diff=diff)
    return {"diff": diff, "mask_raw": raw, "mask": mask, "components": comps, "gate": gate}
