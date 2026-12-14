#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PCB 缺陷检测——算法入口。

数据集（PCB 缺陷图）放在工作区的 ``数据集\\`` 目录下，程序会自动找到，见 ``pcb/paths.py``：
``数据集\\DeepPCB测试集\\``（500 对，论文实验用）、``数据集\\合成样本\\``（4 对，自动生成）。

用法示例：
    # 1) 生成合成样本并跑通全流程（写入 数据集\合成样本\）
    python main.py --demo

    # 2) 处理单对图像
    python main.py --ref ..\数据集\合成样本\reference\ref_02.png \
                   --test ..\数据集\合成样本\test\test_02.png \
                   --gt ..\数据集\合成样本\annotations\test_02.json

    # 3) 批量跑 DeepPCB 测试集（默认数据集，500 对；--limit 可只跑前 N 对）
    python main.py --batch --limit 20

    # 4) 临时改参数做对比实验（参数实验法）
    python main.py --batch --limit 150 --set extract.min_area=20 --set postprocess.iou_merge=0.5

    # 5) 打印当前全部参数 / 查看数据集解析结果
    python main.py --show-config
    python pcb/paths.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from pcb import paths  # noqa: E402
from pcb.config import default_config  # noqa: E402
from pcb.evaluate import format_report  # noqa: E402
from pcb.io_utils import imwrite, pair_by_name, save_json, summarize  # noqa: E402
from pcb.pipeline import run_batch, run_pair  # noqa: E402
from pcb.synthetic import generate_samples  # noqa: E402

CODE_DIR = Path(__file__).resolve().parent


def _pairs_from_dirs(ref_dir: Path, test_dir: Path):
    pairs = pair_by_name(ref_dir, test_dir)
    if not pairs:
        raise SystemExit(f"未找到配对的图像：{ref_dir} <-> {test_dir}")
    return pairs


def _gt_lookup(ann_dir: Path):
    lookup = {}
    if ann_dir.is_dir():
        for p in sorted(ann_dir.glob("*.json")):
            lookup[p.stem] = p
    return lookup


def _save_grid(results, out_path: Path, cols: int = 2) -> Path:
    """把多张结果图拼成一张总览图（论文插图用）。"""
    import cv2

    imgs = [r["result_image"] for r in results]
    if not imgs:
        raise SystemExit("没有可拼接的结果图")
    h = max(i.shape[0] for i in imgs)
    w = max(i.shape[1] for i in imgs)
    rows = (len(imgs) + cols - 1) // cols
    canvas = np.full((rows * (h + 26), cols * w, 3), 255, np.uint8)
    for idx, (img, r) in enumerate(zip(imgs, results)):
        r_i, c_i = divmod(idx, cols)
        y0, x0 = r_i * (h + 26), c_i * w
        canvas[y0 + 26:y0 + 26 + img.shape[0], x0:x0 + img.shape[1]] = img
        label = f"{r['tag']}  defects={len(r['defects'])}"
        cv2.putText(canvas, label, (x0 + 10, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.line(canvas, (x0, y0 + 26), (x0 + w, y0 + 26), (200, 200, 200), 1)
    imwrite(out_path, canvas)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="基于机器视觉的 PCB 缺陷检测算法（参考图 + 配准 + 差分 + 形态学 + 规则分类）")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="生成合成样本并跑通全流程")
    mode.add_argument("--batch", action="store_true", help="批量处理 data/reference 与 data/test 的配对")
    mode.add_argument("--show-config", action="store_true", help="打印当前参数")
    mode.add_argument("--gen-samples", action="store_true", help="仅生成合成样本")
    p.add_argument("--ref", help="参考图路径")
    p.add_argument("--test", help="待检图路径")
    p.add_argument("--gt", help="真值标注 json（用于评估）")
    p.add_argument("--tag", help="输出文件名前缀，默认取待检图主干名")
    p.add_argument("--data", default=None,
                   help="数据根目录（默认：--batch 用 数据集\\DeepPCB测试集，--demo/--gen-samples 用 数据集\\合成样本）")
    p.add_argument("--out", default=None, help="结果输出目录（默认 <程序>/data/outputs，不会写进数据集目录）")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="覆盖参数，如 --set extract.min_area=20（可重复）")
    p.add_argument("--no-debug", action="store_true", help="不保存中间过程图")
    p.add_argument("--no-grid", action="store_true", help="不生成总览拼接图")
    p.add_argument("--limit", type=int, default=0, help="批量模式仅处理前 N 对（0=全部）")
    p.add_argument("--images-limit", type=int, default=0,
                   help="批量模式仅前 N 例保存结果图（0=自动：超过 40 例时取前 10 例）")
    p.add_argument("--brief", action="store_true", help="批量模式只打印汇总，不打印逐例明细")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    # 数据集按模式给默认值：演示/生成样本用合成样本，批量检测用 DeepPCB 测试集
    if args.data:
        data_dir = Path(args.data)
    else:
        data_dir = paths.synthetic_dir() if (args.demo or args.gen_samples) else paths.converted_dir()
    out_dir = Path(args.out) if args.out else paths.outputs_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = default_config()
    if args.set:
        cfg.override(**dict(kv.split("=", 1) for kv in args.set if "=" in kv))
    if args.no_debug:
        cfg.save_debug = False

    if args.show_config:
        print(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.gen_samples or args.demo:
        generate_samples(data_dir)

    if args.gen_samples:
        return 0

    if args.demo or args.batch:
        pairs = _pairs_from_dirs(data_dir / "reference", data_dir / "test")
        if args.limit > 0:
            pairs = pairs[: args.limit]
        images_limit = args.images_limit
        if images_limit == 0 and len(pairs) > 40:
            images_limit = 10                      # 大数据集自动限量存图
            if not args.no_debug:
                cfg.save_debug = False
        out = run_batch(pairs, out_dir, cfg=cfg, gt_lookup=_gt_lookup(data_dir / "annotations"),
                        images_limit=images_limit, keep_images=len(pairs) <= 12)
        results = out["results"]
        verbose = not args.brief and len(results) <= 20
        print(f"\n批量完成: {out['summary']['pairs']} 对图像, 检出缺陷 {out['summary']['total_defects']} 个")
        for item in out["summary"]["per_pair"]:
            if not verbose:
                break
            f1 = item["f1"]
            print(f"  {item['tag']}: 缺陷 {item['defects']} 个 | 配准 {item['registration']} "
                  f"| NCC {item['ncc']:.4f} | F1 {'-' if f1 is None else format(f1, '.3f')}")
        if "overall" in out["summary"]:
            ov = out["summary"]["overall"]
            print(f"\n总体指标: TP={ov['tp']} FP={ov['fp']} FN={ov['fn']} "
                  f"P={ov['precision']:.3f} R={ov['recall']:.3f} F1={ov['f1']:.3f}")
        if "per_class" in out["summary"]:
            print(f"{'类别':<8}{'真值':>6}{'检出':>6}{'TP':>6}{'FP':>6}{'FN':>6}{'P':>8}{'R':>8}{'F1':>8}")
            for cls, m in out["summary"]["per_class"].items():
                print(f"{cls:<8}{m['gt']:>6}{m['det']:>6}{m['tp']:>6}{m['fp']:>6}{m['fn']:>6}"
                      f"{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}")
        if "overall_localization" in out["summary"]:
            lv = out["summary"]["overall_localization"]
            print(f"\n定位口径（中心落入真值框、不看类别）: TP={lv['tp']} FP={lv['fp']} FN={lv['fn']} "
                  f"P={lv['precision']:.3f} R={lv['recall']:.3f} F1={lv['f1']:.3f}")
            print(f"{'类别':<8}{'真值':>6}{'检出':>6}{'TP':>6}{'FP':>6}{'FN':>6}{'P':>8}{'R':>8}{'F1':>8}")
            for cls, m in out["summary"]["per_class_localization"].items():
                print(f"{cls:<8}{m['gt']:>6}{m['det']:>6}{m['tp']:>6}{m['fp']:>6}{m['fn']:>6}"
                      f"{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}")
        if verbose:
            for r in results:
                if r.get("metrics"):
                    print(f"\n[{r['tag']}] " + format_report(r["metrics"]))
        save_json(out_dir / "batch_summary.json", out["summary"])
        if not args.no_grid and len(results) <= 12:
            grid = _save_grid(results, out_dir / "batch_overview.png")
            print(f"\n总览图: {grid}")
        elif len(results) > 12:
            print(f"\n（{len(results)} 例，跳过总览拼接图；前 {max(images_limit, 0) or len(results)} 例的结果图在 "
                  f"{out_dir}）")
        return 0

    if not (args.ref and args.test):
        build_parser().print_help()
        print("\n提示: 用 --demo 可一键生成合成样本并跑通全流程。")
        return 2

    gt = args.gt
    if gt is None:
        guess = data_dir / "annotations" / f"{Path(args.test).stem}.json"
        gt = str(guess) if guess.exists() else None

    r = run_pair(args.ref, args.test, out_dir, cfg=cfg, gt_path=gt, tag=args.tag)
    print(f"待检图: {args.test}")
    print(f"配准: {r['registration']['method']} | NCC {r['registration']['ncc_before']:.4f} -> "
          f"{r['registration']['ncc_after']:.4f}")
    print(f"候选连通域 {r['counts']['candidate_components']} -> 合并 {r['counts']['merged']} "
          f"-> 最终缺陷 {r['counts']['final']} 个")
    counts = summarize(r["defects"])
    print("分类统计: " + (", ".join(f"{k} {v}" for k, v in counts.items()) if counts else "无"))
    for d in r["defects"]:
        print(f"  #{d['id']} {d['type']} 位置=({d['x']},{d['y']}) 尺寸={d['w']}x{d['h']} "
              f"面积={d['area']} 圆形度={d['circularity']} 长宽比={d['aspect']} "
              f"差分强度比={d.get('contrast_ratio', 0):.3f} 规则={d['rule']}")
    if r.get("metrics"):
        print(format_report(r["metrics"]))
    for key, path in r["paths"].items():
        print(f"  {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
