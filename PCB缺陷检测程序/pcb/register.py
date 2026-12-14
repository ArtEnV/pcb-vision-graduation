"""模块一（后半）：图像配准。

设计思路（自校验式配准）：
    1) 生成候选变换：恒等、相位相关平移（含两种符号约定）、模板匹配平移、
       ECC 欧氏精配准、ORB + 单应矩阵；
    2) 每个候选都把参考图变换到待检图坐标系，用「有效掩膜内的归一化互相关 NCC」评分；
    3) 取 NCC 最高者为最终配准结果，并记录全部候选得分。

原因：单一配准算法在实拍图像上各有失败模式（相位相关的符号约定、ECC 不收敛、
ORB 特征不足），把候选列出来打分择优，可以把「配准失败」变成可量化的比较结果，
配准精度直接决定差分效果，因此这一层必须有可观测的指标。
"""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import RegisterConfig

Candidate = Dict[str, Any]


def _ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """掩膜内归一化互相关（-1..1，越接近 1 越对齐）。"""
    m = mask.astype(bool)
    if m.sum() < 64:
        return -1.0
    av = a[m].astype(np.float32)
    bv = b[m].astype(np.float32)
    av = av - av.mean()
    bv = bv - bv.mean()
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    if denom < 1e-6:
        return -1.0
    return float(np.dot(av, bv) / denom)


def _warp(ref: np.ndarray, matrix: np.ndarray, size: Tuple[int, int], inverse: bool) -> np.ndarray:
    """把参考图按 matrix 变换到待检图坐标系。"""
    flag = cv2.INTER_LINEAR + (cv2.WARP_INVERSE_MAP if inverse else 0)
    return cv2.warpAffine(ref, matrix, size, flags=flag, borderMode=cv2.BORDER_REPLICATE)


def _warp_h(ref: np.ndarray, h_mat: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    return cv2.warpPerspective(ref, h_mat, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _valid_mask(size: Tuple[int, int], warp_fn, margin: int) -> np.ndarray:
    ones = np.full((size[1], size[0]), 255, np.uint8)
    m = warp_fn(ones)
    if margin > 0:
        k = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
        m = cv2.erode(m, k, iterations=1)
    return (m > 127).astype(np.uint8)


def _phase_correlation(ref: np.ndarray, test: np.ndarray) -> Optional[Tuple[float, float]]:
    try:
        (dx, dy), _resp = cv2.phaseCorrelate(ref.astype(np.float32), test.astype(np.float32))
    except cv2.error:
        return None
    if not np.isfinite(dx) or not np.isfinite(dy):
        return None
    return float(dx), float(dy)


def _template_shift(ref: np.ndarray, test: np.ndarray, search: int = 32) -> Optional[Tuple[float, float]]:
    """边界填充后模板匹配求平移（等尺寸图像无法直接 matchTemplate，故先填充待检图）。"""
    pad = max(8, search)
    padded = cv2.copyMakeBorder(test, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(padded, ref, cv2.TM_CCOEFF_NORMED)
    _min_v, _max_v, _min_l, max_l = cv2.minMaxLoc(res)
    return float(pad - max_l[0]) * -1.0, float(pad - max_l[1]) * -1.0


def _orb_homography(ref: np.ndarray, test: np.ndarray, cfg: RegisterConfig) -> Optional[np.ndarray]:
    orb = cv2.ORB_create(nfeatures=cfg.orb_features)
    kp1, des1 = orb.detectAndCompute(ref, None)
    kp2, des2 = orb.detectAndCompute(test, None)
    if des1 is None or des2 is None or len(kp1) < cfg.orb_min_matches or len(kp2) < cfg.orb_min_matches:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    try:
        raw = matcher.knnMatch(des1, des2, k=2)
    except cv2.error:
        return None
    good = [m for m, n in (p for p in raw if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < cfg.orb_min_matches:
        return None
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    h_mat, _mask = cv2.findHomography(src, dst, cv2.RANSAC, cfg.ransac_thresh)
    return h_mat


def register(ref: np.ndarray, test: np.ndarray, cfg: RegisterConfig) -> Dict[str, Any]:
    """把参考图配准到待检图坐标系。

    返回：warped_ref / valid_mask / method / 得分表。
    """
    if ref.shape[:2] != test.shape[:2]:
        ref = cv2.resize(ref, (test.shape[1], test.shape[0]), interpolation=cv2.INTER_AREA)
    size = (test.shape[1], test.shape[0])
    h, w = test.shape[:2]

    candidates: List[Tuple[str, str, np.ndarray, Tuple[int, int]]] = []  # (name, kind, matrix, size)
    candidates.append(("identity", "affine", np.array([[1, 0, 0], [0, 1, 0]], np.float32), size))

    shift = _phase_correlation(ref, test)
    if shift is not None:
        dx, dy = shift
        for sign, tag in ((1.0, "phase_+"), (-1.0, "phase_-")):
            candidates.append(
                (tag, "affine", np.array([[1, 0, sign * dx], [0, 1, sign * dy]], np.float32), size)
            )

    tshift = _template_shift(ref, test)
    if tshift is not None:
        candidates.append(
            ("template", "affine", np.array([[1, 0, tshift[0]], [0, 1, tshift[1]]], np.float32), size)
        )

    h_mat = _orb_homography(ref, test, cfg)
    if h_mat is not None:
        candidates.append(("orb_h", "homography", h_mat, size))

    # 先用粗配准结果挑一个最优者作为 ECC 初值
    coarse_scores: List[Tuple[float, Candidate]] = []
    for name, kind, matrix, sz in list(candidates):
        for inverse in (False, True):
            if kind == "homography":
                warped = _warp_h(ref, matrix, sz)
            else:
                warped = _warp(ref, matrix, sz, inverse)
            vm = _valid_mask(sz, lambda x, m=matrix, k=kind, inv=inverse: (
                _warp_h(x, m, sz) if k == "homography" else _warp(x, m, sz, inv)
            ), cfg.border_margin)
            score = _ncc(warped, test, vm)
            coarse_scores.append((score, {"name": f"{name}{'(inv)' if inverse else ''}",
                                          "kind": kind, "matrix": matrix,
                                          "warped": warped, "valid": vm, "score": score}))

    coarse_scores.sort(key=lambda x: x[0], reverse=True)
    candidates_scored: List[Candidate] = [c for _s, c in coarse_scores]

    # ECC 精配准：以最优粗配准为初值，生成欧氏变换候选。
    # 注意 1：ECC 的 warpMatrix 是仿射（2x3）；若最优粗配准是单应矩阵，必须先归一化再取前两行做仿射近似，
    #         否则初值被退化成单位矩阵，ECC 会收敛到错误局部解（实测 NCC 从 0.98 掉到 0.02）。
    # 注意 2：ECC 的初值约定（template->input 还是反方向）各版本说法不一，这里两种初值都试，
    #         最终统一由有效掩膜内 NCC 择优，不依赖文档约定。
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.ecc_max_iter, cfg.ecc_eps)
    init_list: List[Tuple[str, np.ndarray]] = []
    if coarse_scores and coarse_scores[0][0] > 0.05:
        m0 = np.asarray(coarse_scores[0][1]["matrix"], np.float32)
        if m0.shape == (3, 3):
            if abs(float(m0[2, 2])) > 1e-9:
                m0 = m0 / m0[2, 2]
            m0 = m0[:2, :]
        if m0.shape == (2, 3) and np.isfinite(m0).all():
            init_list.append(("ecc_euclid", m0.copy()))
            try:
                init_list.append(("ecc_euclid_invinit", cv2.invertAffineTransform(m0)))
            except cv2.error:
                pass
    for init_tag, init in init_list:
        warp_init = init.astype(np.float32).copy()
        try:
            _cc, m_ecc = cv2.findTransformECC(
                test.astype(np.float32), ref.astype(np.float32), warp_init,
                cv2.MOTION_EUCLIDEAN, criteria, None, cfg.ecc_gauss_win,
            )
        except cv2.error:
            continue  # ECC 不收敛时保留粗配准结果
        for inverse, suffix in ((True, ""), (False, "_rev")):
            warped = _warp(ref, m_ecc, size, inverse)
            vm = _valid_mask(size, lambda x: _warp(x, m_ecc, size, inverse), cfg.border_margin)
            score = _ncc(warped, test, vm)
            candidates_scored.append({"name": init_tag + suffix, "kind": "affine", "matrix": m_ecc,
                                      "warped": warped, "valid": vm, "score": score})

    best = max(candidates_scored, key=lambda c: c["score"])
    identity_score = next((c["score"] for c in candidates_scored if c["name"] == "identity"), -1.0)
    return {
        "warped_ref": best["warped"],
        "valid_mask": best["valid"],
        "method": best["name"],
        "matrix": best["matrix"],
        "kind": best["kind"],
        "ncc_before": float(identity_score),
        "ncc_after": float(best["score"]),
        "scores": [{"name": c["name"], "ncc": round(float(c["score"]), 4)} for c in candidates_scored],
    }
