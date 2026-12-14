"""图像与文件读写工具。

注意：Windows 下 cv2.imread / imwrite 无法处理含中文的路径（本项目工作区路径即含中文），
因此统一使用 imdecode / imencode 走二进制流读写。
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """读取图像（支持中文路径）。"""
    p = Path(path)
    data = np.fromfile(str(p), dtype=np.uint8)
    if data.size == 0:
        raise FileNotFoundError(f"图像为空或不存在: {p}")
    img = cv2.imdecode(data, flags)
    if img is None:
        raise ValueError(f"无法解码图像: {p}")
    return img


def imwrite(path: str | Path, img: np.ndarray) -> Path:
    """写出图像（支持中文路径）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix if p.suffix else ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError(f"图像编码失败: {p}")
    buf.tofile(str(p))
    return p


def list_images(folder: str | Path) -> List[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(
        [p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS and p.is_file()]
    )


def pair_by_name(ref_dir: str | Path, test_dir: str | Path) -> List[Tuple[Path, Path]]:
    """按文件名主干配对参考图与待检图（ref_01.png <-> test_01.png 或同名）。"""
    refs = {p.stem: p for p in list_images(ref_dir)}
    tests = {p.stem: p for p in list_images(test_dir)}
    pairs: List[Tuple[Path, Path]] = []
    for stem, tpath in sorted(tests.items()):
        key = stem.replace("test", "ref") if stem.replace("test", "ref") in refs else stem
        if key in refs:
            pairs.append((refs[key], tpath))
    return pairs


def save_json(path: str | Path, obj: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_defects_csv(path: str | Path, defects: Sequence[Dict[str, Any]]) -> Path:
    """缺陷清单落盘（供统计分析 / 质量管控调用）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "id", "type", "x", "y", "w", "h", "area", "perimeter",
        "aspect", "circularity", "extent", "cx", "cy",
        "overlap_ratio", "ring_ratio", "end_touch", "touches_conductor", "cut_count", "penetration",
        "mean_diff", "contrast_ratio", "rule",
    ]
    with p.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for d in defects:
            writer.writerow({c: d.get(c, "") for c in cols})
    return p


def summarize(defects: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    """按类别统计缺陷数量。"""
    counts: Dict[str, int] = {}
    for d in defects:
        counts[str(d.get("type", "未分类"))] = counts.get(str(d.get("type", "未分类")), 0) + 1
    return counts
