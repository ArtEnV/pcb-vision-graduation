#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 DeepPCB 转成 YOLO 检测格式（供「学习型方法」对照实验使用）。

为什么要单独一份数据集
----------------------
差分法只要「同板型的参考图 + 待检图」，不需要训练；YOLO 需要标注好的训练集。
为了让两套方法**在同一批图上比较**，本脚本：

1. 训练/验证：官方 ``PCBData/trainval.txt``（1000 例）按固定种子切成 900 / 100；
2. 测试：官方 ``test.txt``（500 例）——与差分法评估用的是**同一批图**（即
   ``数据集/DeepPCB测试集/test/test_XXXXXXX.png``），真值也用同一份标注；
3. 类别顺序与差分法一致：open(断路)/short(短路)/mousebite(鼠咬)/spur(毛刺)/
   copper(残铜)/pin-hole(针孔) → YOLO 的 0..5。

输出::

    训练对比/yolo/
    ├─ data.yaml            # ultralytics 数据集描述
    ├─ meta.json            # 划分、类别统计、来源与校验信息
    ├─ images/{train,val,test}/*.{jpg,png}
    └─ labels/{train,val,test}/*.txt    # class cx cy w h（归一化）

用法::

    python prepare_dataset.py                 # 默认 900/100 划分，seed=0
    python prepare_dataset.py --val 150 --seed 1
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent          # 训练对比/
WS = ROOT.parent                                # 工作区：毕业设计/
RAW = WS / "数据集" / "DeepPCB原始"
CONV = WS / "数据集" / "DeepPCB测试集"
OUT = ROOT / "yolo"

# DeepPCB type(1..6) -> 本课题类别（与 PCB缺陷检测程序/pcb/classify.py 一致）
CLASS_ZH = {1: "断路", 2: "短路", 3: "鼠咬", 4: "毛刺", 5: "残铜", 6: "针孔"}
CLASS_EN = {1: "open", 2: "short", 3: "mousebite", 4: "spur", 5: "copper", 6: "pin-hole"}
NAMES = [CLASS_EN[i] for i in range(1, 7)]      # YOLO 类别名（ASCII，避免画图中文字体缺失）


# --------------------------------------------------------------------------- 解析
def parse_ann(path: Path) -> list[tuple[float, float, float, float, int]]:
    """解析 DeepPCB 标注：实际是空格分隔 ``x1 y1 x2 y2 type``（README 写逗号，不对）。"""
    rows: list[tuple[float, float, float, float, int]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) < 5:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in parts[:4])
            cls = int(float(parts[4]))
        except ValueError:
            continue
        if cls not in CLASS_ZH:
            continue
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        rows.append((x1, y1, x2, y2, cls))
    return rows


def read_split_list(path: Path) -> list[tuple[Path, Path]]:
    """读取 trainval.txt / test.txt：每行「图像相对路径 标注相对路径」。"""
    pairs: list[tuple[Path, Path]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        pairs.append((RAW / "PCBData" / parts[0], RAW / "PCBData" / parts[1]))
    return pairs


def image_path(p: Path) -> Path:
    """列表里写的是 ``XXXX.jpg``，磁盘上实际是 ``XXXX_test.jpg``（待检图，含缺陷）。"""
    return p.with_name(p.stem + "_test.jpg")


def to_yolo(rows, width: int, height: int) -> list[str]:
    lines: list[str] = []
    for x1, y1, x2, y2, cls in rows:
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        # 越界框裁到图像内（DeepPCB 有少量标注略超边界）
        x1c, y1c = max(0.0, x1), max(0.0, y1)
        x2c, y2c = min(float(width - 1), x2), min(float(height - 1), y2)
        bw, bh = x2c - x1c, y2c - y1c
        if bw <= 0 or bh <= 0:
            continue
        cx, cy = (x1c + x2c) / 2.0 / width, (y1c + y2c) / 2.0 / height
        lines.append(f"{cls - 1} {cx:.6f} {cy:.6f} {bw / width:.6f} {bh / height:.6f}")
    return lines


# --------------------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="DeepPCB -> YOLO 格式")
    ap.add_argument("--val", type=int, default=100, help="从 trainval 中留出的验证集数量（默认 100）")
    ap.add_argument("--seed", type=int, default=0, help="划分随机种子（默认 0）")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的输出目录")
    args = ap.parse_args()

    if OUT.exists():
        if not args.force:
            raise SystemExit(f"输出目录已存在：{OUT}\n如需重建请加 --force")
        shutil.rmtree(OUT)

    trainval = read_split_list(RAW / "PCBData" / "trainval.txt")
    tests = read_split_list(RAW / "PCBData" / "test.txt")
    if not trainval or not tests:
        raise SystemExit(f"读取划分失败：trainval={len(trainval)} test={len(tests)}")

    rng = random.Random(args.seed)
    idx = list(range(len(trainval)))
    rng.shuffle(idx)
    val_idx = set(idx[: args.val])
    splits = {
        "train": [trainval[i] for i in idx if i not in val_idx],
        "val": [trainval[i] for i in idx if i in val_idx],
    }

    for sub in ("images", "labels"):
        for split in ("train", "val", "test"):
            (OUT / sub / split).mkdir(parents=True, exist_ok=True)

    meta: dict = {
        "source_raw": str(RAW),
        "source_converted_test": str(CONV),
        "seed": args.seed,
        "class_names": NAMES,
        "class_zh": CLASS_ZH,
        "splits": {},
    }
    all_ids: dict[str, set] = defaultdict(set)

    # ---- train / val：从官方 trainval 切 ----
    for split, items in splits.items():
        cls_counter: Counter = Counter()
        sizes: Counter = Counter()
        empty = 0
        bad = 0
        for img_rel, ann_rel in items:
            src_img = image_path(img_rel)
            if not src_img.exists():
                bad += 1
                continue
            with Image.open(src_img) as im:
                w, h = im.size
            sizes[f"{w}x{h}"] += 1
            rows = parse_ann(ann_rel)
            if not rows:
                empty += 1
            cls_counter.update(CLASS_ZH[c] for *_, c in rows)
            stem = src_img.stem.replace("_test", "")
            shutil.copy2(src_img, OUT / "images" / split / f"{stem}.jpg")
            (OUT / "labels" / split / f"{stem}.txt").write_text(
                "\n".join(to_yolo(rows, w, h)), encoding="utf-8")
            all_ids[split].add(stem)
        meta["splits"][split] = {
            "images": len(all_ids[split]), "empty_label": empty, "missing": bad,
            "sizes": dict(sizes), "defects": sum(cls_counter.values()),
            "defects_by_class": dict(cls_counter),
        }

    # ---- test：用与差分法完全相同的 500 张图 + 同一份原始标注 ----
    conv_ann = CONV / "annotations"
    conv_img = CONV / "test"
    cls_counter = Counter()
    sizes = Counter()
    empty = 0
    bad = 0
    for img_rel, ann_rel in tests:
        stem = img_rel.stem
        png = conv_img / f"test_{stem}.png"
        if not png.exists():
            bad += 1
            continue
        with Image.open(png) as im:
            w, h = im.size
        sizes[f"{w}x{h}"] += 1
        rows = parse_ann(ann_rel)
        if not rows:
            empty += 1
        cls_counter.update(CLASS_ZH[c] for *_, c in rows)
        shutil.copy2(png, OUT / "images" / "test" / f"test_{stem}.png")
        (OUT / "labels" / "test" / f"test_{stem}.txt").write_text(
            "\n".join(to_yolo(rows, w, h)), encoding="utf-8")
        all_ids["test"].add(stem)
    meta["splits"]["test"] = {
        "images": len(all_ids["test"]), "empty_label": empty, "missing": bad,
        "sizes": dict(sizes), "defects": sum(cls_counter.values()),
        "defects_by_class": dict(cls_counter),
        "annotation_source": str(conv_ann),
    }

    # ---- 泄漏检查：train/val 与 test 不能有交集 ----
    leak = (all_ids["train"] | all_ids["val"]) & all_ids["test"]
    meta["leak"] = sorted(leak)

    data_yaml = OUT / "data.yaml"
    data_yaml.write_text(
        f"# DeepPCB -> YOLO，由 训练对比/prepare_dataset.py 生成（seed={args.seed}）\n"
        f"path: {OUT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)),
        encoding="utf-8")

    meta["data_yaml"] = str(data_yaml)
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 66)
    print(f"YOLO 数据集已生成: {OUT}")
    for split in ("train", "val", "test"):
        s = meta["splits"][split]
        print(f"  {split:<5} 图像 {s['images']:>4}  缺陷 {s['defects']:>4}  "
              f"空标注 {s['empty_label']:>2}  尺寸 {s['sizes']}")
        print(f"        类别分布 {s['defects_by_class']}")
    print(f"  泄漏检查（train/val ∩ test）= {len(meta['leak'])} 例")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
