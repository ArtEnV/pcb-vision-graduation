"""缺陷标注可视化与统计输出。

中文标注优先使用 Pillow + 微软雅黑渲染；若环境缺少 Pillow 则自动降级为
cv2.putText 的 ASCII 类别代号（SHORT / OPEN / SPUR / PINHOLE / RESIDUE），
保证在最小依赖下仍能出图。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .classify import ASCII_CODE
from .io_utils import imwrite, save_json

try:  # 可选依赖
    from PIL import Image, ImageDraw, ImageFont

    _PIL_OK = True
except Exception:  # pragma: no cover
    _PIL_OK = False

# BGR 配色：每类缺陷一色，与论文插图一致
COLORS: Dict[str, Tuple[int, int, int]] = {
    "短路": (60, 60, 230),
    "断路": (230, 130, 30),
    "鼠咬": (0, 145, 255),
    "毛刺": (40, 190, 40),
    "针孔": (200, 60, 200),
    "残铜": (30, 190, 230),
    "未分类": (140, 140, 140),
}

_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyh.ttf",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
)


def _load_font(size: int):
    if not _PIL_OK:
        return None
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return None


def draw_result(image_bgr: np.ndarray, defects: List[Dict[str, Any]], meta: Optional[Dict[str, Any]] = None,
                panel: bool = True) -> np.ndarray:
    """在待检图上标注缺陷类别、编号与位置，并可选绘制统计面板。"""
    canvas = image_bgr.copy()
    for d in defects:
        color = COLORS.get(d["type"], (150, 150, 150))
        x, y, w, h = int(d["x"]), int(d["y"]), int(d["w"]), int(d["h"])
        pad = 3
        cv2.rectangle(canvas, (x - pad, y - pad), (x + w + pad, y + h + pad), color, 2)

    if _PIL_OK:
        font = _load_font(16)
        canvas = _draw_labels_pil(canvas, defects, font)
    else:
        for d in defects:
            color = COLORS.get(d["type"], (150, 150, 150))
            label = f"{ASCII_CODE.get(d['type'], d['type'])}#{d['id']}"
            cv2.putText(canvas, label, (int(d["x"]), max(12, int(d["y"]) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    if panel:
        canvas = _draw_panel(canvas, defects, meta or {})
    return canvas


def _draw_labels_pil(canvas: np.ndarray, defects: List[Dict[str, Any]], font) -> np.ndarray:
    img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    for d in defects:
        color = COLORS.get(d["type"], (150, 150, 150))
        rgb = (int(color[2]), int(color[1]), int(color[0]))
        label = f"{d['type']} #{d['id']}"
        tx, ty = int(d["x"]), max(2, int(d["y"]) - 20)
        if font is not None:
            box = draw.textbbox((tx, ty), label, font=font)
            draw.rectangle([box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1], fill=(255, 255, 255))
            draw.text((tx, ty), label, fill=rgb, font=font)
        else:
            draw.text((tx, ty), label, fill=rgb)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _draw_panel(canvas: np.ndarray, defects: List[Dict[str, Any]], meta: Dict[str, Any]) -> np.ndarray:
    """左上角统计面板：缺陷计数（每类一格，格内数字即数量）。"""
    counts: Dict[str, int] = {}
    for d in defects:
        counts[d["type"]] = counts.get(d["type"], 0) + 1
    order = [t for t in ("短路", "断路", "鼠咬", "毛刺", "针孔", "残铜", "未分类") if counts.get(t)]
    line_h = 26
    panel_h = 18 + line_h * max(1, len(order) + 1)
    panel_w = 210
    overlay = canvas.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (255, 255, 255), -1)
    cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0, canvas)
    cv2.rectangle(canvas, (8, 8), (8 + panel_w, 8 + panel_h), (120, 120, 120), 1)
    y = 14
    if _PIL_OK:
        font = _load_font(15)
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        head = f"缺陷总数 {len(defects)}"
        if meta.get("method"):
            head = f"{head} | {meta['method']}"
        if font is not None:
            draw.text((16, y), head, fill=(40, 40, 40), font=font)
        else:
            draw.text((16, y), head, fill=(40, 40, 40))
        y += line_h
        for t in order:
            if font is not None:
                draw.text((16, y), f"{t}  x{counts[t]}", fill=(20, 20, 20), font=font)
            else:
                draw.text((16, y), f"{t}  x{counts[t]}", fill=(20, 20, 20))
            y += line_h
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    cv2.putText(canvas, f"defects={len(defects)}", (16, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
    y += line_h
    for t in order:
        cv2.putText(canvas, f"{ASCII_CODE.get(t, t)} x{counts[t]}", (16, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
        y += line_h
    return canvas


def render_diff(diff: np.ndarray) -> np.ndarray:
    """差分图伪彩色（论文插图层)"""
    norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_JET)


def save_outputs(out_dir: str | Path, tag: str, test_img: np.ndarray, result_img: np.ndarray,
                 diff: np.ndarray, mask: np.ndarray, defects: List[Dict[str, Any]],
                 report: Dict[str, Any], debug: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, str]:
    """保存结果图、差分图、掩膜图、缺陷清单与报告。"""
    out = Path(out_dir)
    paths: Dict[str, str] = {}
    paths["result"] = str(imwrite(out / f"{tag}_result.png", result_img))
    paths["diff"] = str(imwrite(out / f"{tag}_diff.png", render_diff(diff)))
    paths["mask"] = str(imwrite(out / f"{tag}_mask.png", mask))
    paths["defects_json"] = str(save_json(out / f"{tag}_defects.json",
                                          [{k: v for k, v in d.items() if k != "mask"} for d in defects]))
    paths["report"] = str(save_json(out / f"{tag}_report.json", report))
    if debug:
        for name, img in debug.items():
            paths[f"debug_{name}"] = str(imwrite(out / f"{tag}_{name}.png", img))
    return paths
