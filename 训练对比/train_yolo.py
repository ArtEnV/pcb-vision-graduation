#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""训练 YOLO 基线（「学习型方法」对照实验用）。

设计要点
--------
* 模型：YOLOv8n（YOLO 系列里最小的检测器，和现有文献的"轻量基线"同档；
  选小模型是为了让对照实验在本科算力（RTX 4050 Laptop 6 GB）上可复现）。
* 初始化：COCO 预训练权重 ``yolov8n.pt`` 微调；取不到权重时自动退化为
  ``yolov8n.yaml`` 从零训练，并在 meta 里记明（论文里要如实写）。
* 训练/验证划分由 ``prepare_dataset.py`` 固定（seed=0，900/100）。
* 测试集不参与训练与调参；置信度阈值只在验证集上选（见 ``eval_yolo.py``）。

用法::

    python train_yolo.py                       # 默认 100 epochs, imgsz 640, batch 16
    python train_yolo.py --epochs 60 --batch 8
    python train_yolo.py --from-scratch        # 强制从零训练（消融/对照）
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "yolo" / "data.yaml"
RUNS = ROOT / "runs"


def _version(mod_name: str) -> str:
    try:
        mod = __import__(mod_name)
        return getattr(mod, "__version__", "unknown")
    except Exception as exc:  # pragma: no cover
        return f"not-available ({exc.__class__.__name__})"


def main() -> int:
    ap = argparse.ArgumentParser(description="训练 YOLO 基线")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0", help="0=第一块 GPU，cpu=CPU")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--name", default="yolov8n_deeppcb")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--from-scratch", action="store_true", help="不用预训练权重")
    args = ap.parse_args()

    import torch

    import sandbox_compat
    sandbox_compat.patch()                     # 沙箱禁管道：先把 ThreadPool 串行化
    from ultralytics import YOLO

    if not DATA.exists():
        raise SystemExit(f"未找到 {DATA}，请先运行 prepare_dataset.py")

    RUNS.mkdir(parents=True, exist_ok=True)
    cuda_ok = torch.cuda.is_available()
    print("=" * 66)
    print(f"torch {torch.__version__} | CUDA 可用: {cuda_ok} | "
          f"设备: {torch.cuda.get_device_name(0) if cuda_ok else 'CPU'}")
    print(f"ultralytics {_version('ultralytics')} | 数据: {DATA}")
    print("=" * 66)

    # 优先用 COCO 预训练权重；下载失败则退化为随机初始化
    weights_used = "scratch"
    model = None
    if not args.from_scratch:
        try:
            model = YOLO(args.model)          # 首次会从 GitHub 下载 ~6 MB 权重
            weights_used = args.model
        except Exception as exc:
            print(f"[警告] 预训练权重不可用（{exc.__class__.__name__}: {exc}），改为从零训练")
    if model is None:
        model = YOLO("yolov8n.yaml")
        weights_used = "scratch(yolov8n.yaml)"

    t0 = time.time()
    model.train(
        data=str(DATA),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(RUNS),
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        plots=True,
        val=True,
        verbose=True,
        amp=cuda_ok,
    )
    wall = time.time() - t0

    run_dir = RUNS / args.name
    weights = run_dir / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"
    results_csv = run_dir / "results.csv"

    # 取最后一轮的训练期验证指标（论文里通常报这套）
    final_metrics: dict = {}
    if results_csv.exists():
        with results_csv.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            row = rows[-1]
            for key in ("epoch", "metrics/precision(B)", "metrics/recall(B)",
                        "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
                if key in row:
                    final_metrics[key.strip()] = row[key].strip()

    meta = {
        "model": "YOLOv8n",
        "weights_used": weights_used,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if cuda_ok else None,
        "torch": torch.__version__,
        "ultralytics": _version("ultralytics"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "wall_seconds": round(wall, 1),
        "wall_minutes": round(wall / 60, 1),
        "train_images": 900,
        "final_val_metrics": final_metrics,
        "run_dir": str(run_dir),
        "best_weights": str(weights),
        "last_weights": str(last),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time())),
    }
    (run_dir / "train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 66)
    print(f"训练完成，用时 {meta['wall_minutes']} 分钟（{args.epochs} epochs）")
    print(f"best.pt: {weights}")
    print(f"训练期验证指标（最后一轮）: {final_metrics}")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
