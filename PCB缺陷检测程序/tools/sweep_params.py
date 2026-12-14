#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""参数扫掠实验：论文「参数实验法」的自动化。

一次只动一个参数（one-factor-at-a-time），与基线同数据对比，输出可核验的对比表——
这是论文里"通过量化数据确定最优参数组合"那一节的数据来源。

用法：
    # 单参数扫掠：容差门取 1/2/3
    python tools/sweep_params.py --limit 150 --sweep "extract.edge_tolerance_px=1;2;3"

    # 多个参数各自扫掠（串行，每个都与基线对比）
    python tools/sweep_params.py --limit 150 \
        --sweep "extract.threshold_floor=20;30;40" --sweep "extract.open_ksize=3;5"

    # 显式组合（逗号分隔多个 key=value）
    python tools/sweep_params.py --limit 300 \
        --combo "extract.edge_tolerance_px=3,extract.min_area=20"

    # 只跑基线
    python tools/sweep_params.py --limit 150

指标口径：定位口径 = 检测框中心落入真值框、不要求类别一致（见 pcb/evaluate.py 说明）；
          严格口径 = IoU 阈值 + 类别一致（DeepPCB 官方口径用 --iou 0.33）。
输出：控制台对比表 + <data>/sweep/sweep_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pcb import paths  # noqa: E402

from pcb.config import Config, default_config  # noqa: E402
from pcb.io_utils import pair_by_name, save_json  # noqa: E402
from pcb.pipeline import run_batch  # noqa: E402


def _build_cases(sweeps: List[str], combos: List[str]) -> List[Tuple[str, Dict[str, str]]]:
    """返回 [(标签, {参数: 值}), ...]，第一项固定为基线。"""
    cases: List[Tuple[str, Dict[str, str]]] = [("baseline", {})]
    for spec in sweeps:
        if "=" not in spec:
            continue
        key, values = spec.split("=", 1)
        key = key.strip()
        for value in [v.strip() for v in values.split(";") if v.strip()]:
            cases.append((f"{key}={value}", {key: value}))
    for spec in combos:
        pairs = [kv.strip() for kv in spec.split(",") if "=" in kv]
        if not pairs:
            continue
        delta = dict(kv.split("=", 1) for kv in pairs)
        cases.append(("combo:" + ",".join(f"{k}={v}" for k, v in delta.items()), delta))
    return cases


def main() -> int:
    ap = argparse.ArgumentParser(description="参数扫掠实验（一次只动一个参数，与基线对比）")
    ap.add_argument("--data", default=None, help="数据集目录（默认自动解析）")
    ap.add_argument("--limit", type=int, default=150, help="抽样例数（0=全部）")
    ap.add_argument("--sweep", action="append", default=[], metavar="KEY=v1;v2",
                    help="扫掠一个参数（可重复）")
    ap.add_argument("--combo", action="append", default=[], metavar="k1=v1,k2=v2",
                    help="显式组合（可重复）")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="基线参数覆盖（所有配置都生效）")
    ap.add_argument("--iou", type=float, default=0.33, help="严格口径 IoU 阈值（DeepPCB 官方为 0.33）")
    ap.add_argument("--out", default=None, help="结果目录（默认 <data>/sweep）")
    args = ap.parse_args()

    data_dir = Path(args.data) if args.data else paths.converted_dir()
    out_dir = Path(args.out) if args.out else paths.sweep_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = pair_by_name(data_dir / "reference", data_dir / "test")
    if not pairs:
        raise SystemExit(f"未找到配对图像：{data_dir}")
    if args.limit and args.limit > 0:
        pairs = pairs[: args.limit]

    gt_lookup = {}
    ann_dir = data_dir / "annotations"
    if ann_dir.is_dir():
        for p in sorted(ann_dir.glob("*.json")):
            gt_lookup[p.stem] = p

    base_sets = dict(kv.split("=", 1) for kv in args.set if "=" in kv)
    cases = _build_cases(args.sweep, args.combo)
    print(f"数据: {data_dir} | 用例: {len(pairs)} 例 | 配置: {len(cases)} 个 | IoU 阈值: {args.iou}\n")

    rows: List[Dict[str, Any]] = []
    for label, delta in cases:
        cfg: Config = default_config()
        cfg.override(**base_sets, **delta)
        cfg.eval_iou_thresh = args.iou
        cfg.save_debug = False
        started = time.time()
        out = run_batch(pairs, out_dir, cfg=cfg, gt_lookup=gt_lookup, save=False, keep_images=False)
        summary = out["summary"]
        loc = summary.get("overall_localization", {})
        strict = summary.get("overall", {})
        rows.append({
            "label": label,
            "params": delta,
            "seconds": round(time.time() - started, 1),
            "strict": {k: strict.get(k) for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
            "localization": {k: loc.get(k) for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
            "defects_detected": summary.get("total_defects"),
            "per_class_localization": summary.get("per_class_localization"),
        })
        print(f"[完成] {label:<46} 定位 F1={loc.get('f1', 0):.4f} "
              f"(P={loc.get('precision', 0):.3f} R={loc.get('recall', 0):.3f}) "
              f"| 严格 F1={strict.get('f1', 0):.4f} | {rows[-1]['seconds']}s", flush=True)

    base = rows[0]
    print("\n" + "=" * 96)
    print(f"{'配置':<48}{'P':>7}{'R':>7}{'F1':>8}{'ΔF1':>8}{'误检':>7}{'漏检':>7}")
    print("-" * 96)
    for r in rows:
        loc = r["localization"]
        d = (loc.get("f1") or 0) - (base["localization"].get("f1") or 0)
        print(f"{r['label']:<48}{loc.get('precision', 0):>7.3f}{loc.get('recall', 0):>7.3f}"
              f"{loc.get('f1', 0):>8.4f}{d:>+8.4f}{loc.get('fp', 0):>7}{loc.get('fn', 0):>7}")
    print("=" * 96)
    print("注：定位口径=检测框中心落入真值框（不看类别）；ΔF1 相对基线。")

    save_json(out_dir / "sweep_results.json", {
        "data": str(data_dir), "cases": len(pairs), "iou_thresh": args.iou,
        "base_sets": base_sets, "results": rows,
    })
    # 同时存一份带时间戳的副本：不同批次的扫掠各自留档，避免后一次覆盖前一次的记录
    stamp = time.strftime("%Y%m%d-%H%M%S")
    archived = save_json(out_dir / f"sweep_results_{stamp}.json", {
        "data": str(data_dir), "cases": len(pairs), "iou_thresh": args.iou,
        "base_sets": base_sets, "results": rows,
    })
    print(f"\n结果已存：{out_dir / 'sweep_results.json'}（最新）")
    print(f"本批次留档：{archived}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
