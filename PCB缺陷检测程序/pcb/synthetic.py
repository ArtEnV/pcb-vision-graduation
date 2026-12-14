"""合成样本生成器。

作用：在尚未下载公开数据集（DeepPCB / PCB Defect Dataset）的情况下，
先构造一批「带真值标注」的仿真 PCB 图像对，使整条流水线可以端到端跑通并给出
可量化的准确率 / 误检 / 漏检指标；公开数据集到位后，只需替换 data/ 下的图像与标注即可。

仿真方式：
    1) 用矩形描迹 + 焊盘画出标准参考板（导体亮、基板暗）；
    2) 按 5 类缺陷的物理形态注入缺陷（切铜=断路、搭桥=短路、凸出=毛刺、
       焊盘小孔=针孔、空白区残留=残铜），同时生成缺陷标号图（label map）；
    3) 把带缺陷的板做旋转 + 平移 + 光照变化 + 噪声 + 轻微模糊，得到「待检图」；
    4) 标号图用同一变换矩阵（最近邻）同步变换，取其外接矩形作为真值框，
       保证真值与待检图在同一坐标系下。

注意：真值框是「缺陷注画区域」，与差分可见区域略有差异（如短路桥搭在导体上的部分不产生差分），
因此评估时 IoU 阈值取 0.3，这也是差分检测类方法的常用取值。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .io_utils import imwrite, save_json

CANVAS_W, CANVAS_H = 720, 540
COPPER, SUBSTRATE = 205.0, 60.0

TRACES = [
    (40, 78, 680, 90),
    (40, 180, 680, 192),
    (40, 206, 680, 218),
    (40, 300, 680, 312),
    (40, 400, 680, 412),
]
VERTICALS = [(150, 90, 162, 180), (500, 218, 512, 300), (300, 312, 312, 400)]
PADS = [(60, 430, 108, 478), (180, 430, 228, 478), (300, 430, 348, 478)]
BIG_PAD = (560, 440, 650, 500)

# 5 类缺陷的注画几何（坐标基于 720x540 画布）
DEFECT_SPECS: List[Dict[str, Any]] = [
    {"type": "断路", "op": "erase", "geom": ("rect", 420, 70, 428, 98)},          # 切断第 1 条走线
    {"type": "短路", "op": "draw", "geom": ("rect", 300, 186, 306, 212)},         # 搭桥连接第 2、3 条走线
    {"type": "毛刺", "op": "draw", "geom": ("poly", [(250, 300), (262, 300), (256, 282)])},
    {"type": "针孔", "op": "erase", "geom": ("circle", (600, 470), 6)},           # 大焊盘上的小孔
    {"type": "残铜", "op": "draw", "geom": ("poly", [
        (600, 240), (614, 236), (628, 242), (630, 252), (622, 262), (608, 262), (598, 254), (600, 246),
    ])},
]


def _draw_geometry(canvas: np.ndarray, geom: Sequence[Any], value: float) -> None:
    kind = geom[0]
    if kind == "rect":
        _k, x1, y1, x2, y2 = geom
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), float(value), -1)
    elif kind == "circle":
        _k, (cx, cy), r = geom
        cv2.circle(canvas, (int(cx), int(cy)), int(r), float(value), -1)
    elif kind == "poly":
        pts = np.array(geom[1], np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(canvas, [pts], float(value))


def draw_board(with_defects: bool) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (板面灰度图 float32, 缺陷标号图 uint8)。"""
    board = np.full((CANVAS_H, CANVAS_W), SUBSTRATE, np.float32)
    for x1, y1, x2, y2 in TRACES + VERTICALS + PADS:
        cv2.rectangle(board, (x1, y1), (x2, y2), COPPER, -1)
    cv2.rectangle(board, (BIG_PAD[0], BIG_PAD[1]), (BIG_PAD[2], BIG_PAD[3]), COPPER, -1)

    label_map = np.zeros((CANVAS_H, CANVAS_W), np.uint8)
    if not with_defects:
        return board, label_map

    for idx, spec in enumerate(DEFECT_SPECS, start=1):
        geom = spec["geom"]
        value = COPPER if spec["op"] == "draw" else SUBSTRATE
        _draw_geometry(board, geom, value)
        _draw_geometry(label_map, geom, idx)
    return board, label_map


def _illumination(shape: Tuple[int, int], center_frac: Tuple[float, float], strength: float,
                  base: float = 0.90) -> np.ndarray:
    """平滑光照场（模拟镜头暗角 / 光源偏心）。"""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = center_frac[0] * w, center_frac[1] * h
    r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (0.55 * w * w)
    return (base + strength * np.exp(-r2)).astype(np.float32)


def _add_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return img + rng.normal(0.0, sigma, img.shape).astype(np.float32)


def _transform_matrix(rotation_deg: float, dx: float, dy: float) -> np.ndarray:
    m = cv2.getRotationMatrix2D((CANVAS_W / 2.0, CANVAS_H / 2.0), rotation_deg, 1.0)
    m[0, 2] += dx
    m[1, 2] += dy
    return m


def _to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0, 255).astype(np.uint8)


def generate_samples(
    out_root: str | Path,
    seed: int = 20260920,
    rotations: Sequence[float] = (0.0, 1.2, 2.0),
    include_clean: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """生成合成样本集：data/reference、data/test、data/annotations。"""
    root = Path(out_root)
    ref_dir, test_dir, ann_dir = root / "reference", root / "test", root / "annotations"
    for d in (ref_dir, test_dir, ann_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    clean_board, _empty = draw_board(with_defects=False)
    bad_board, label_map = draw_board(with_defects=True)

    illum_ref = _illumination((CANVAS_H, CANVAS_W), (0.30, 0.25), 0.18)
    illum_test = _illumination((CANVAS_H, CANVAS_W), (0.74, 0.80), 0.26)

    # 参考图：干净板（不同光照 + 噪声，模拟"标准参考板照片"）
    ref_img = _to_uint8(_add_noise(clean_board * illum_ref, 4.0, rng))

    cases: List[Dict[str, Any]] = []
    for i, rot in enumerate(rotations, start=1):
        dx, dy = 13.0 + 3.0 * i, -9.0 - 2.0 * i
        m = _transform_matrix(rot, dx, dy)

        rays = _to_uint8(_add_noise(bad_board * illum_test, 5.0, rng))
        rays = cv2.warpAffine(rays, m, (CANVAS_W, CANVAS_H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        rays = cv2.GaussianBlur(rays, (0, 0), 0.6)          # 轻微离焦

        rays_lbl = cv2.warpAffine(label_map, m, (CANVAS_W, CANVAS_H), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        defects: List[Dict[str, Any]] = []
        for idx, spec in enumerate(DEFECT_SPECS, start=1):
            ys, xs = np.nonzero(rays_lbl == idx)
            if xs.size == 0:
                continue
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            defects.append({
                "id": idx,
                "type": spec["type"],
                "bbox": [x0, y0, x1 - x0 + 1, y1 - y0 + 1],
                "area": int(xs.size),
            })

        cases.append({
            "case": f"{i:02d}",
            "rotation_deg": rot,
            "translation": [dx, dy],
            "defects": defects,
            "test": rays,
            "ref": ref_img,
        })

    if include_clean:
        rot = 1.0
        m = _transform_matrix(rot, 18.0, -11.0)
        rays = _to_uint8(_add_noise(clean_board * illum_test, 5.0, rng))
        rays = cv2.warpAffine(rays, m, (CANVAS_W, CANVAS_H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        rays = cv2.GaussianBlur(rays, (0, 0), 0.6)
        cases.append({
            "case": f"{len(cases) + 1:02d}",
            "rotation_deg": rot,
            "translation": [18.0, -11.0],
            "defects": [],                                  # 合格板：用于统计误检
            "test": rays,
            "ref": ref_img,
        })

    manifest: List[Dict[str, Any]] = []
    for case in cases:
        cid = case["case"]
        ref_path = ref_dir / f"ref_{cid}.png"
        test_path = test_dir / f"test_{cid}.png"
        ann_path = ann_dir / f"test_{cid}.json"
        imwrite(ref_path, case["ref"])
        imwrite(test_path, case["test"])
        save_json(ann_path, {
            "image": f"test_{cid}.png",
            "reference": f"ref_{cid}.png",
            "size": [CANVAS_W, CANVAS_H],
            "rotation_deg": case["rotation_deg"],
            "translation": case["translation"],
            "note": "合成样本；bbox 为缺陷注画区域在待检图坐标系下的外接矩形",
            "defects": case["defects"],
        })
        manifest.append({
            "case": cid,
            "reference": str(ref_path),
            "test": str(test_path),
            "annotation": str(ann_path),
            "defect_count": len(case["defects"]),
            "rotation_deg": case["rotation_deg"],
        })
        if verbose:
            print(f"[合成] {cid}: 缺陷 {len(case['defects'])} 个, 旋转 {case['rotation_deg']} 度 -> {test_path.name}")

    save_json(root / "manifest.json", {"seed": seed, "cases": manifest})
    if verbose:
        total = sum(c["defect_count"] for c in manifest)
        print(f"[合成] 完成: {len(manifest)} 对样本, 缺陷总数 {total}, 输出目录 {root}")
    return {"root": str(root), "cases": manifest}
