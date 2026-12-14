#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在**与差分法完全相同的 500 例测试集**上评估 YOLO，并按两套口径给出可比指标。

口径（与 PCB缺陷检测程序/pcb/evaluate.py 完全一致，直接 import 复用）
----------------------------------------------------------------
* 严格口径：IoU > 0.33 且类别一致（DeepPCB 官方口径）→ 对应差分法 README 第 8.1 节
* 定位口径：检测框中心落入真值框，不看类别      → 对应差分法 0.882 的那个口径

另外统计：
* 类别一致率 = 严格命中 / 定位命中（差分法在 DeepPCB 上是 0，这是本对照实验的核心结论之一）
* 逐类 P/R/F1、GT→DET 混淆矩阵
* 推理速度（GPU 批量 / CPU 单图）与训练耗时

置信度阈值的选择：**只在验证集（100 例）上选**，选完再一次性用于测试集，
避免"在测试集上调参"的作弊嫌疑；同时报告 conf=0.25 的固定点。

用法::

    python eval_yolo.py --weights runs/yolov8n_deeppcb/weights/best.pt
    python eval_yolo.py --weights runs/yolov8n_deeppcb/weights/best.pt --cpu-reps 50
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WS = ROOT.parent
PROG = WS / "PCB缺陷检测程序"
sys.path.insert(0, str(PROG))
from pcb.evaluate import match_defects  # noqa: E402  同一套匹配口径

CLASS_ZH = {1: "断路", 2: "短路", 3: "鼠咬", 4: "毛刺", 5: "残铜", 6: "针孔"}
NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
CLASSES = [CLASS_ZH[i] for i in range(1, 7)]

YOLO_DIR = ROOT / "yolo"
TEST_IMG = YOLO_DIR / "images" / "test"
VAL_IMG = YOLO_DIR / "images" / "val"
VAL_LBL = YOLO_DIR / "labels" / "val"
CONV_ANN = WS / "数据集" / "DeepPCB测试集" / "annotations"
RESULTS = ROOT / "results"


# --------------------------------------------------------------------------- 真值
def load_gt_from_yolo(img_dir: Path, lbl_dir: Path) -> dict[str, list[dict]]:
    """从 YOLO 标签反解像素真值（验证集用）。"""
    from PIL import Image

    gts: dict[str, list[dict]] = {}
    for img in sorted(img_dir.iterdir()):
        with Image.open(img) as im:
            w, h = im.size
        items: list[dict] = []
        lbl = lbl_dir / f"{img.stem}.txt"
        if lbl.exists():
            for i, line in enumerate(lbl.read_text(encoding="utf-8").splitlines()):
                parts = line.split()
                if len(parts) < 5:
                    continue
                c = int(parts[0])
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
                items.append({
                    "id": i + 1, "type": CLASS_ZH[c + 1],
                    "bbox": [round((cx - bw / 2) * w, 2), round((cy - bh / 2) * h, 2),
                             round(bw * w, 2), round(bh * h, 2)],
                })
        gts[img.stem] = items
    return gts


def load_gt_from_json(img_dir: Path, ann_dir: Path) -> dict[str, list[dict]]:
    """从差分法用的同一份 JSON 真值读（测试集用，保证两套方法真值一模一样）。"""
    gts: dict[str, list[dict]] = {}
    for img in sorted(img_dir.iterdir()):
        ann = ann_dir / f"{img.stem}.json"
        if not ann.exists():
            raise SystemExit(f"缺少标注：{ann}")
        data = json.loads(ann.read_text(encoding="utf-8"))
        gts[img.stem] = [
            {"id": d["id"], "type": d["type"], "bbox": [float(v) for v in d["bbox"]]}
            for d in data["defects"]
        ]
    return gts


# --------------------------------------------------------------------------- 推理缓存
def predict_cache(model, img_dir: Path, imgsz: int, device: str, batch: int,
                  conf: float = 0.001, max_det: int = 300) -> tuple[dict, float, int]:
    """一次性推理并把结果缓存下来，之后可在任意 conf 阈值下离线算指标。"""
    t0 = time.time()
    cache: dict[str, list[dict]] = {}
    n = 0
    results = model.predict(
        source=str(img_dir), conf=conf, iou=0.7, max_det=max_det,
        imgsz=imgsz, device=device, batch=batch, verbose=False, stream=True, save=False,
    )
    for r in results:
        stem = Path(r.path).stem
        items: list[dict] = []
        boxes = getattr(r, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for b, c, k in zip(xyxy, confs, clss):
                x1, y1, x2, y2 = (float(v) for v in b)
                items.append({
                    "type": CLASS_ZH[int(k) + 1],
                    "conf": round(float(c), 4),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                })
        cache[stem] = items
        n += 1
    return cache, time.time() - t0, n


# --------------------------------------------------------------------------- 指标
def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def aggregate(cache: dict, gts: dict, conf: float, *, iou_thresh: float = 0.33,
              require_type: bool = True, match_center: bool = False) -> dict:
    """按图像汇总 TP/FP/FN、逐类指标；可选输出混淆矩阵（只在定位匹配时统计）。"""
    tp = fp = fn = det_total = gt_total = 0
    per: dict[str, dict[str, int]] = defaultdict(lambda: {"gt": 0, "det": 0, "tp": 0, "fp": 0, "fn": 0})
    confusion: dict[tuple[str, str], int] = Counter()
    center_err: list[float] = []
    for stem, gt in gts.items():
        det = [d for d in cache.get(stem, []) if d["conf"] >= conf]
        det_total += len(det)
        gt_total += len(gt)
        for g in gt:
            per[g["type"]]["gt"] += 1
        for d in det:
            per[d["type"]]["det"] += 1
        res = match_defects(gt, det, iou_thresh=iou_thresh,
                            require_type=require_type, match_center=match_center)
        tp += len(res["matches"])
        fp += len(res["false_positive"])
        fn += len(res["false_negative"])
        for m in res["matches"]:
            center_err.append(float(m["center_error_px"]))
        for f in res["false_positive"]:
            per[str(f["type"])]["fp"] += 1
        for g in res["false_negative"]:
            per[str(g["type"])]["fn"] += 1
        for m in res["matches"]:
            per[str(m["gt_type"])]["tp"] += 1
            confusion[(str(m["gt_type"]), str(m["det_type"]))] += 1
    per_class = {}
    for cls in CLASSES:
        d = per[cls]
        per_class[cls] = {**d, **_prf(int(d["tp"]), int(d["fp"]), int(d["fn"]))}
    return {
        "conf": round(conf, 4),
        "iou_thresh": iou_thresh,
        "require_type": require_type,
        "match_center": match_center,
        "gt_count": gt_total,
        "det_count": det_total,
        "tp": tp, "fp": fp, "fn": fn,
        **_prf(tp, fp, fn),
        "mean_center_error_px": round(sum(center_err) / len(center_err), 2) if center_err else None,
        "per_class": per_class,
        "confusion": {f"{g}->{d}": int(c) for (g, d), c in sorted(confusion.items())},
        "matched_pair_count": int(sum(confusion.values())),
        "class_consistent": int(sum(c for (g, d), c in confusion.items() if g == d)),
    }


def sweep(cache: dict, gts: dict, confs: list[float], *, iou_thresh: float,
          require_type: bool, match_center: bool) -> list[dict]:
    rows = []
    for conf in confs:
        m = aggregate(cache, gts, conf, iou_thresh=iou_thresh,
                      require_type=require_type, match_center=match_center)
        rows.append({"conf": conf, "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
                     "precision": m["precision"], "recall": m["recall"], "f1": m["f1"]})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="YOLO 在 DeepPCB 500 例测试集上的评估")
    ap.add_argument("--weights", default=str(ROOT / "runs" / "yolov8n_deeppcb" / "weights" / "best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--cpu-reps", type=int, default=50, help="CPU 速度测试的图像数")
    ap.add_argument("--iou", type=float, default=0.33, help="严格口径 IoU 阈值（DeepPCB 官方 0.33）")
    args = ap.parse_args()

    import sandbox_compat
    sandbox_compat.patch()                     # 沙箱禁管道：先把 ThreadPool 串行化
    from ultralytics import YOLO

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"未找到权重：{weights}（先训练或指定 --weights）")
    RESULTS.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights))
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print("=" * 70)
    print(f"权重 {weights} | 设备 {args.device} | GPU {gpu}")

    val_gt = load_gt_from_yolo(VAL_IMG, VAL_LBL)
    test_gt = load_gt_from_json(TEST_IMG, CONV_ANN)
    print(f"验证 {len(val_gt)} 例（{sum(len(v) for v in val_gt.values())} 缺陷） | "
          f"测试 {len(test_gt)} 例（{sum(len(v) for v in test_gt.values())} 缺陷）")

    # ---- 1) 推理并计时（GPU 批量） ----
    t0 = time.time()
    val_cache, val_sec, val_n = predict_cache(model, VAL_IMG, args.imgsz, args.device, args.batch)
    test_cache, test_sec, test_n = predict_cache(model, TEST_IMG, args.imgsz, args.device, args.batch)
    print(f"推理完成：验证 {val_n} 例 {val_sec:.1f}s | 测试 {test_n} 例 {test_sec:.1f}s "
          f"({test_sec / test_n * 1000:.1f} ms/图, GPU 批量 {args.batch})")

    # ---- 2) 验证集上选置信度阈值（最大化严格 F1） ----
    confs = [round(0.01 + 0.02 * i, 2) for i in range(45)]  # 0.01..0.89
    val_rows = sweep(val_cache, val_gt, confs, iou_thresh=args.iou, require_type=True, match_center=False)
    best = max(val_rows, key=lambda r: (r["f1"], r["precision"]))
    best_conf = best["conf"]
    print(f"验证集选定 conf={best_conf}（验证集严格 F1={best['f1']}）")

    val_loc_rows = sweep(val_cache, val_gt, confs, iou_thresh=args.iou,
                         require_type=False, match_center=True)
    best_loc = max(val_loc_rows, key=lambda r: (r["f1"], r["precision"]))
    best_loc_conf = best_loc["conf"]
    print(f"验证集选定（定位口径）conf={best_loc_conf}（验证集定位 F1={best_loc['f1']}）")

    # ---- 3) 测试集：两套口径 ----
    strict = aggregate(test_cache, test_gt, best_conf, iou_thresh=args.iou,
                       require_type=True, match_center=False)
    strict_025 = aggregate(test_cache, test_gt, 0.25, iou_thresh=args.iou,
                           require_type=True, match_center=False)
    localization = aggregate(test_cache, test_gt, best_loc_conf, iou_thresh=args.iou,
                             require_type=False, match_center=True)
    class_rate = (localization["class_consistent"] / localization["matched_pair_count"]
                  if localization["matched_pair_count"] else 0.0)

    # ---- 4) CPU 速度 ----
    cpu_imgs = sorted(TEST_IMG.iterdir())[: max(1, args.cpu_reps)]
    cpu_sec = None
    if torch.cuda.is_available() and args.device != "cpu":
        t0 = time.time()
        model.predict(source=[str(p) for p in cpu_imgs], conf=0.001, iou=0.7, max_det=300,
                      imgsz=args.imgsz, device="cpu", batch=1, verbose=False, save=False)
        cpu_sec = time.time() - t0

    # ---- 5) 汇总输出 ----
    train_meta = {}
    train_meta_path = weights.parent.parent / "train_meta.json"
    if train_meta_path.exists():
        train_meta = json.loads(train_meta_path.read_text(encoding="utf-8"))

    payload = {
        "weights": str(weights),
        "gpu": gpu,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "torch": torch.__version__,
        "class_order": CLASSES,
        "split": {"val_images": len(val_gt), "test_images": len(test_gt)},
        "conf_selection": {
            "method": "在验证集上最大化 F1；测试集只报告，不参与调参",
            "strict_conf": best_conf, "strict_val_f1": best["f1"],
            "loc_conf": best_loc_conf, "loc_val_f1": best_loc["f1"],
        },
        "test_strict": strict,
        "test_strict_conf025": strict_025,
        "test_localization": localization,
        "class_consistency_rate": round(class_rate, 4),
        "speed": {
            "gpu_ms_per_image_batch": round(test_sec / test_n * 1000, 1),
            "cpu_ms_per_image_batch1": round(cpu_sec / len(cpu_imgs) * 1000, 1) if cpu_sec else None,
            "gpu_batch": args.batch,
            "cpu_images": len(cpu_imgs) if cpu_sec else 0,
        },
        "training": train_meta,
        "conf_sweep_val_strict": val_rows,
        "conf_sweep_val_loc": val_loc_rows,
    }
    (RESULTS / "yolo_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "yolo_test_predictions.json").write_text(
        json.dumps({k: [d for d in v if d["conf"] >= 0.01] for k, v in test_cache.items()},
                   ensure_ascii=False), encoding="utf-8")

    # conf 扫描 CSV（论文画 P-R 曲线用）
    with (RESULTS / "yolo_conf_sweep.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["split", "metric", "conf", "tp", "fp", "fn", "precision", "recall", "f1"])
        for name, rows in (("val_strict", val_rows), ("val_loc", val_loc_rows)):
            for r in rows:
                writer.writerow([name.split("_")[0], name.split("_")[1], f"{r['conf']:.2f}",
                                 r["tp"], r["fp"], r["fn"], f"{r['precision']:.4f}",
                                 f"{r['recall']:.4f}", f"{r['f1']:.4f}"])

    md = _render_md(payload)
    (RESULTS / "yolo_metrics.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"结果已写入 {RESULTS}")
    return 0


def _render_md(p: dict) -> str:
    strict, loc = p["test_strict"], p["test_localization"]
    lines = [
        "# YOLO 在 DeepPCB 500 例测试集上的评估",
        "",
        f"- 权重：`{p['weights']}`",
        f"- 设备：{p['gpu']}（imgsz {p['imgsz']}，batch {p['batch']}，torch {p['torch']}）",
        f"- 测试集：{p['split']['test_images']} 例 / {strict['gt_count']} 个缺陷（与差分法同一批图、同一份真值）",
        f"- 置信度阈值：严格口径 conf={p['conf_selection']['strict_conf']}"
        f"（验证集选优），定位口径 conf={p['conf_selection']['loc_conf']}",
        "",
        "## 两套口径",
        "",
        "| 口径 | 命中条件 | TP | FP | FN | P | R | F1 | 平均误差(px) |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| 严格（官方） | IoU>{strict['iou_thresh']} 且类别一致 | {strict['tp']} | {strict['fp']} | "
        f"{strict['fn']} | {strict['precision']:.3f} | {strict['recall']:.3f} | {strict['f1']:.3f} | "
        f"{strict['mean_center_error_px']} |",
        f"| 定位 | 中心落入真值框，不看类别 | {loc['tp']} | {loc['fp']} | {loc['fn']} | "
        f"{loc['precision']:.3f} | {loc['recall']:.3f} | {loc['f1']:.3f} | {loc['mean_center_error_px']} |",
        "",
        f"**类别一致率**（严格命中 / 定位命中）= {p['class_consistency_rate']:.1%}",
        "",
        "## 逐类（严格口径）",
        "",
        "| 类别 | 真值 | 检出 | TP | FP | FN | P | R | F1 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cls, m in strict["per_class"].items():
        lines.append(f"| {cls} | {m['gt']} | {m['det']} | {m['tp']} | {m['fp']} | {m['fn']} | "
                     f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |")
    lines += ["", "## 速度与训练成本", "",
              f"- GPU 推理：{p['speed']['gpu_ms_per_image_batch']} ms/图（batch {p['speed']['gpu_batch']}）",
              f"- CPU 推理：{p['speed']['cpu_ms_per_image_batch1']} ms/图（batch 1）",
              f"- 训练：{p['training'].get('wall_minutes')} 分钟 / {p['training'].get('epochs')} epochs，"
              f"训练集 {p['training'].get('train_images')} 例，权重 {p['training'].get('weights_used')}",
              ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
