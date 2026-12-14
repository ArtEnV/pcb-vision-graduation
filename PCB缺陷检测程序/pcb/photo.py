# -*- coding: utf-8 -*-
"""真实照片（彩色/灰度实拍图）专用的小工具：类型判定与自适应阈值。

**为什么要区分「照片」和「二值化数据集图」**：
DeepPCB 这类数据集的图像是真实板扫描后二值化过的（灰度只有 0/255），
导体阈值 110 就是为它定的；而产线上是彩色实拍照片（绿油、焊盘反光、光照不均），
灰度分布是连续的，固定 110 会把背景/丝印也当成导体，导致配准容差门失效、
边缘残差被当成缺陷（实测同一张真实照片、同一扰动：固定阈值 11 个误报，
每图自适应 0 个）。因此照片走「自适应阈值」这条分支，二值图保持原有参数不变。
"""

from __future__ import annotations

import cv2
import numpy as np


def is_photographic(img: np.ndarray, binary_coverage: float = 0.50) -> bool:
    """判断输入是「照片」还是二值化数据集图。

    判据：直方图前两个灰度级覆盖的像素比例。
    - DeepPCB 这类二值图：即使由 JPG 转存、边缘带压缩伪影，黑白两级仍覆盖 77%~98%
      （实测 150 例抽样下限 0.772）；
    - 真实照片：灰度连续分布，实测 693 张的前两级覆盖率只有 0.10~0.14。
    两者差距很大，阈值取 0.5 即可稳定区分。

    不用「灰度级个数」判据的原因：JPG 转存的二值图边缘会有几十个过渡灰度级，
    按个数会误判成照片（实测 150 例里有 81 例被误判），进而让论文指标发生漂移。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    top2 = np.sort(hist)[-2:]
    coverage = float(top2.sum()) / float(gray.size or 1)
    return coverage < binary_coverage


def otsu_threshold(gray: np.ndarray) -> int:
    """对单张图做 Otsu 二值化阈值（先轻微平滑，抑制噪点对直方图的影响）。"""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(thr)

def board_mask(
    img_bgr: np.ndarray,
    sat_thresh: int = 60,
    min_area_ratio: float = 0.005,
    dilate: int = 5,
    margin_ratio: float = 0.004,
) -> np.ndarray:
    """估计「板面」区域（1=板面，0=背景/夹具），用于把背景差异排除出检测范围。

    做法：PCB 主体（绿油、铜皮）在照片里通常有颜色/纹理，而背景多是低饱和度的
    均匀区域（白色背板、黑绒布、台面）。因此：
      1) 低饱和像素作为「背景候选」，只保留**与图像边界连通且面积较大**的连通域
         （避免把板上的白色丝印、焊盘也当背景）；
      2) 反相后取最大连通域并填洞，得到板面；
      3) 最后按比例腐蚀一圈，避开板边与背景交界的配准残差带。
    若整幅图都是板面（没有成片背景），返回全 1，等同于不启用。
    """
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    cand = ((sat < sat_thresh) & (val > 40)).astype(np.uint8)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    border_labels = set(labels[0]) | set(labels[-1]) | set(labels[:, 0]) | set(labels[:, -1])
    bg = np.zeros((h, w), np.uint8)
    for lbl in border_labels:
        if lbl == 0:
            continue
        if stats[lbl, cv2.CC_STAT_AREA] > h * w * min_area_ratio:
            bg[labels == lbl] = 1
    if int(bg.sum()) == 0:
        return np.ones((h, w), np.uint8)

    if dilate > 0:
        bg = cv2.dilate(bg, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    board = (1 - bg).astype(np.uint8)

    num2, labels2, stats2, _ = cv2.connectedComponentsWithStats(board, connectivity=8)
    if num2 > 1:
        idx = 1 + int(np.argmax(stats2[1:, cv2.CC_STAT_AREA]))
        board = (labels2 == idx).astype(np.uint8)

    board = cv2.morphologyEx(board, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    # 填洞（板内的丝印、焊盘等低饱和区域）
    flood = board.copy()
    fmask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, fmask, (0, 0), 1)
    holes = (flood == 0).astype(np.uint8)
    board = np.clip(board + holes, 0, 1).astype(np.uint8)

    margin = max(3, int(margin_ratio * min(h, w)))
    board = cv2.erode(board, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    return board