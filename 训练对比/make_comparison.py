#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把「差分法（本课题）」与「YOLO 基线」的结果合成一张可直接写进论文的对比表 + 图。

前置：
    训练对比/baseline_diff/batch_summary.json   ← 差分法在 500 例上的批量结果
    训练对比/results/yolo_metrics.json          ← eval_yolo.py 产出

输出：
    训练对比/results/对比表.md / 对比表.csv
    训练对比/results/fig1_口径对比.png
    训练对比/results/fig2_逐类F1.png
    训练对比/results/fig3_类别一致率.png

用法::

    python make_comparison.py
    python make_comparison.py --diff-ms 780      # 差分法单板耗时（ms），默认用产线实测 0.78 s
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "baseline_diff" / "batch_summary.json"
YOLO = ROOT / "results" / "yolo_metrics.json"
OUT = ROOT / "results"

CLASSES = ["断路", "短路", "鼠咬", "毛刺", "残铜", "针孔"]


def _fmt(v, nd=3):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _set_cjk_font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ("Microsoft YaHei", "SimHei", "DengXian"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff-ms", type=float, default=780.0,
                    help="差分法单板耗时（ms/板，默认用产线仿真实测 0.78 s）")
    args = ap.parse_args()

    if not BASE.exists():
        raise SystemExit(f"缺少 {BASE}（先跑 差分法 500 例：见 README）")
    if not YOLO.exists():
        raise SystemExit(f"缺少 {YOLO}（先跑 eval_yolo.py）")
    OUT.mkdir(parents=True, exist_ok=True)

    base = json.loads(BASE.read_text(encoding="utf-8"))
    yolo = json.loads(YOLO.read_text(encoding="utf-8"))

    b_strict = base["overall"]
    b_loc = base["overall_localization"]
    y_strict = yolo["test_strict"]
    y_loc = yolo["test_localization"]
    y_rate = yolo["class_consistency_rate"]
    # 差分法：DeepPCB 上严格口径命中 0，类别一致率也是 0（README 第 8.2 节）
    b_rate = (b_strict["tp"] / b_loc["tp"]) if b_loc.get("tp") else 0.0

    train = yolo.get("training", {})
    speed = yolo.get("speed", {})
    gt_total = sum(int(base.get("per_class", {}).get(c, {}).get("gt", 0)) for c in CLASSES)

    rows = [
        ("数据需求", "无需训练；每块板型 1 张无缺陷参考图",
         f"需标注训练集（本项目 {train.get('train_images', 900)} 例）"),
        ("算力需求", "CPU 即可（无显存要求）", f"GPU 训练（{train.get('gpu') or 'GPU'}）；CPU 推理可用"),
        ("训练成本", "无", f"{_fmt(train.get('wall_minutes'), 1)} 分钟 / {train.get('epochs')} epochs"),
        ("严格口径 P / R / F1", f"{_fmt(b_strict['precision'])} / {_fmt(b_strict['recall'])} / {_fmt(b_strict['f1'])}",
         f"{_fmt(y_strict['precision'])} / {_fmt(y_strict['recall'])} / {_fmt(y_strict['f1'])}"),
        ("定位口径 P / R / F1", f"{_fmt(b_loc['precision'])} / {_fmt(b_loc['recall'])} / {_fmt(b_loc['f1'])}",
         f"{_fmt(y_loc['precision'])} / {_fmt(y_loc['recall'])} / {_fmt(y_loc['f1'])}"),
        ("类别一致率", f"{b_rate:.1%}", f"{y_rate:.1%}"),
        ("平均定位误差 (px)", _fmt(b_loc.get("mean_center_error_px"), 2),
         _fmt(y_loc.get("mean_center_error_px"), 2)),
        ("单图耗时（CPU）", f"{args.diff_ms / 1000:.2f} s/板",
         f"{(speed.get('cpu_ms_per_image_batch1') or 0) / 1000:.3f} s/图" if speed.get("cpu_ms_per_image_batch1") else "—"),
        ("单图耗时（GPU）", "不适用", f"{(speed.get('gpu_ms_per_image_batch') or 0):.1f} ms/图"),
        ("是否需要参考图", "是（同板型无缺陷板）", "否（单张图即可检测）"),
        ("可解释性", "每个缺陷有命中规则可追溯", "输出由权重决定，无显式判据"),
        ("未见过的新形态", "输出「未分类」交人工复核", "只能输出训练过的 6 类，易误判为相似类"),
        ("换板型 / 换产线", "换参考图即可，零成本", "需重新采集、标注、重训"),
    ]

    md = [
        "# 差分法 vs YOLO 基线：DeepPCB 500 例对照实验",
        "",
        f"- 测试集：DeepPCB 官方 test 500 例 / {gt_total} 个缺陷（两套方法**同一批图、同一份真值**）",
        f"- 差分法：`PCB缺陷检测程序/main.py --batch`，参数为默认标定值（容差门 2、阈值下限 20、开运算核 3、最小面积 12）",
        f"- YOLO：{train.get('model', 'YOLOv8n')}，{train.get('weights_used')} 初始化，"
        f"imgsz {train.get('imgsz')}，{train.get('epochs')} epochs，训练集 {train.get('train_images')} 例；"
        f"置信度阈值在验证集（100 例）上选定后一次性用于测试集",
        "",
        "## 表 1 能力与成本对比",
        "",
        "| 维度 | 差分法（本课题） | YOLO 基线 |",
        "|---|---|---|",
    ]
    for name, a, b in rows:
        md.append(f"| {name} | {a} | {b} |")

    md += ["", "## 表 2 逐类 F1（两套方法都取定位口径，口径一致可比）", "",
           "| 类别 | 真值数 | 差分法 P | 差分法 R | 差分法 F1 | YOLO P | YOLO R | YOLO F1 |",
           "|---|---|---|---|---|---|---|---|"]
    csv_rows = [["类别", "真值数", "差分法_P", "差分法_R", "差分法_F1", "YOLO_P", "YOLO_R", "YOLO_F1"]]
    for cls in CLASSES:
        bm = base.get("per_class_localization", {}).get(cls, {})
        ym = y_loc["per_class"].get(cls, {})
        md.append(f"| {cls} | {bm.get('gt', ym.get('gt', '—'))} | {_fmt(bm.get('precision'))} | "
                  f"{_fmt(bm.get('recall'))} | {_fmt(bm.get('f1'))} | {_fmt(ym.get('precision'))} | "
                  f"{_fmt(ym.get('recall'))} | {_fmt(ym.get('f1'))} |")
        csv_rows.append([cls, bm.get("gt", ym.get("gt", "")), bm.get("precision"), bm.get("recall"),
                         bm.get("f1"), ym.get("precision"), ym.get("recall"), ym.get("f1")])
    md.append("")
    md.append("> 说明：两列都取「定位口径」（只看检测框中心是否落入真值框、不看类别），因此可以横向比。"
              "类别维度上的差别看表 1 的类别一致率与`yolo_metrics.md`里的 YOLO 严格口径逐类表。")
    md.append("")

    (OUT / "对比表.md").write_text("\n".join(md), encoding="utf-8")
    with (OUT / "对比表.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        csv.writer(fh).writerows(csv_rows)

    # ------------------------------------------------------------- 图
    plt = _set_cjk_font()
    import numpy as np

    # 图 1：两套口径 × 两套方法的 P/R/F1
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=160)
    labels = ["严格口径\n(差分法)", "严格口径\n(YOLO)", "定位口径\n(差分法)", "定位口径\n(YOLO)"]
    data = {k: [b_strict[k], y_strict[k], b_loc[k], y_loc[k]]
            for k in ("precision", "recall", "f1")}
    x = np.arange(len(labels))
    w = 0.26
    for i, (k, color, zh) in enumerate((("precision", "#4C72B0", "精确率 P"),
                                        ("recall", "#DD8452", "召回率 R"),
                                        ("f1", "#55A868", "F1"))):
        ax.bar(x + (i - 1) * w, data[k], w, label=zh, color=color)
        for xi, v in zip(x + (i - 1) * w, data[k]):
            ax.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("指标值")
    ax.set_title("同一 500 例测试集上差分法与 YOLO 的指标对比")
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_口径对比.png")
    plt.close(fig)

    # 图 2：逐类 F1
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=160)
    b_vals = [base.get("per_class_localization", {}).get(c, {}).get("f1", 0) for c in CLASSES]
    y_vals = [y_loc["per_class"].get(c, {}).get("f1", 0) for c in CLASSES]
    x = np.arange(len(CLASSES))
    ax.bar(x - 0.2, b_vals, 0.4, label="差分法（定位口径）", color="#4C72B0")
    ax.bar(x + 0.2, y_vals, 0.4, label="YOLO（定位口径）", color="#DD8452")
    for xi, v in zip(x - 0.2, b_vals):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    for xi, v in zip(x + 0.2, y_vals):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1")
    ax.set_title("逐类 F1：差分法 vs YOLO")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_逐类F1.png")
    plt.close(fig)

    # 图 3：类别一致率
    fig, ax = plt.subplots(figsize=(4.6, 3.6), dpi=160)
    bars = ax.bar(["差分法", "YOLO"], [b_rate * 100, y_rate * 100], color=["#4C72B0", "#DD8452"], width=0.5)
    for bar, v in zip(bars, [b_rate * 100, y_rate * 100]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel("类别一致率 (%)")
    ax.set_title("类别一致率：规则分类 vs 学习分类")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_类别一致率.png")
    plt.close(fig)

    # 图 4：YOLO 的 GT→DET 混淆矩阵（定位匹配、不看类别）
    conf = y_loc.get("confusion", {})
    mat = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for key, val in conf.items():
        g, d = key.split("->")
        if g in CLASSES and d in CLASSES:
            mat[CLASSES.index(g), CLASSES.index(d)] = int(val)
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=160)
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, fontsize=9)
    ax.set_yticklabels(CLASSES, fontsize=9)
    ax.set_xlabel("YOLO 判定类别")
    ax.set_ylabel("真值类别")
    ax.set_title("YOLO 混淆矩阵（定位匹配）")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if mat[i, j]:
                ax.text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if mat[i, j] > mat.max() * 0.55 else "black")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_YOLO混淆矩阵.png")
    plt.close(fig)

    print("对比表已生成：")
    print(f"  {OUT / '对比表.md'}")
    print(f"  {OUT / '对比表.csv'}")
    print(f"  {OUT / 'fig1_口径对比.png'}")
    print(f"  {OUT / 'fig2_逐类F1.png'}")
    print(f"  {OUT / 'fig3_类别一致率.png'}")
    print()
    print("\n".join(md[:8]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
