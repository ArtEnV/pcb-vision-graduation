"""端到端流水线：参考图 + 待检图 -> 缺陷类型 / 位置 / 可视化 / 指标。

对应开题报告技术路线：
    标准参考图 -> 图像配准 -> 差分图像 -> 阈值分割 -> 形态学处理
    -> 连通域分析 -> 缺陷分类 -> 可视化与评估
"""

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .classify import build_conductor, classify_components, reference_stats
from .config import Config, default_config
from .evaluate import evaluate
from .extract import extract, tolerance_gate
from .photo import board_mask, is_photographic, otsu_threshold
from .io_utils import imread, load_json, save_defects_csv, save_json
from .postprocess import postprocess
from .preprocess import preprocess
from .register import register
from .visualize import draw_result, save_outputs


def run_pair(
    ref_path: str | Path,
    test_path: str | Path,
    out_dir: str | Path,
    cfg: Optional[Config] = None,
    gt_path: Optional[str | Path] = None,
    tag: Optional[str] = None,
    save: bool = True,
    save_images: bool = True,
) -> Dict[str, Any]:
    """处理一对（参考图, 待检图）。"""
    cfg = cfg or default_config()
    tag = tag or Path(test_path).stem

    ref_img = imread(ref_path)
    test_img = imread(test_path)

    pre_ref = preprocess(ref_img, cfg.preprocess)
    pre_test = preprocess(test_img, cfg.preprocess)

    reg = register(pre_ref["corrected"], pre_test["corrected"], cfg.register)

    # 真实照片分支：固定导体阈值 110 是给二值化数据集（DeepPCB）定的，照片上会把背景/
    # 丝印也算成导体，导致配准容差门失效、边缘残差被当缺陷（实测同一张真实照片、同一扰动：
    # 固定阈值 11 个误报 vs 每图 Otsu 0 个）。因此照片改走自适应阈值，二值图路径完全不变。
    photo_mode = bool(cfg.photo.enabled and is_photographic(ref_img))
    if photo_mode:
        cfg = deepcopy(cfg)
        if cfg.photo.conductor_otsu:
            cfg.classify.ref_conductor_thresh = otsu_threshold(reg["warped_ref"])
        if cfg.photo.min_area > 0:
            cfg.postprocess.min_area = cfg.photo.min_area
        if cfg.photo.open_ksize > 0:
            cfg.extract.open_ksize = cfg.photo.open_ksize

    conductor = build_conductor(reg["warped_ref"], cfg.classify)
    ref_stats = reference_stats(reg["warped_ref"], conductor)
    # 配准容差门：用同一阈值把待检图也二值化，抑制 ±k 像素配准残差造成的边缘伪缺陷
    test_bin = build_conductor(pre_test["corrected"], cfg.classify) if cfg.extract.edge_tolerance_px > 0 else None
    gate = tolerance_gate(conductor, test_bin, cfg.extract.edge_tolerance_px) if test_bin is not None else None

    # 照片模式：把「板外背景」从有效区域里排除（实测误报里约 2/3 落在背景/板边）
    valid_mask = reg["valid_mask"]
    if photo_mode and cfg.photo.background_mask:
        board = board_mask(test_img)
        candidate = (valid_mask & board).astype(np.uint8)
        if int(candidate.sum()) >= 0.2 * candidate.size:   # 掩膜异常（几乎全空）时回退
            valid_mask = candidate

    ex = extract(reg["warped_ref"], pre_test["corrected"], valid_mask, cfg.extract, gate=gate)
    candidates = classify_components(ex["components"], conductor, cfg.classify, ref_stats=ref_stats)
    post = postprocess(candidates, cfg.postprocess, test_img.shape)
    defects: List[Dict[str, Any]] = post["defects"]

    # 照片模式的可选护栏：差分强度比过低的多为纹理/光照残差（实测误报集中在 0.24–0.28）
    dropped_by_contrast = 0
    if photo_mode and cfg.photo.contrast_min > 0:
        kept = [d for d in defects
                if float(d.get("contrast_ratio") if d.get("contrast_ratio") is not None else 1.0)
                >= cfg.photo.contrast_min]
        dropped_by_contrast = len(defects) - len(kept)
        defects = kept

    gt: Optional[List[Dict[str, Any]]] = None
    if gt_path is not None and Path(gt_path).exists():
        data = load_json(gt_path)
        gt = data.get("defects", data) if isinstance(data, dict) else data

    metrics = evaluate(gt, defects, iou_thresh=cfg.eval_iou_thresh,
                       require_type=cfg.eval_require_type) if gt else None
    # 第二口径：只评定位（中心落入真值框、不要求类别一致）——用于区分「没找到位置」
    # 与「找到了但类别判断不同」两类失败，避免把分类口径问题误读成检测能力问题。
    metrics_loc = evaluate(gt, defects, iou_thresh=cfg.eval_iou_thresh,
                           require_type=False, match_center=True) if gt else None

    meta = {
        "tag": tag,
        "method": reg["method"],
        "ncc": round(reg["ncc_after"], 4),
        "candidates": len(ex["components"]),
        "merged": post["merged_count"],
    }
    result_img = draw_result(test_img, defects, meta)

    report: Dict[str, Any] = {
        "tag": tag,
        "ref": str(ref_path),
        "test": str(test_path),
        "config": cfg.to_dict(),
        "registration": {
            "method": reg["method"],
            "kind": reg["kind"],
            "ncc_before": round(reg["ncc_before"], 4),
            "ncc_after": round(reg["ncc_after"], 4),
            "matrix": np.asarray(reg["matrix"]).round(4).tolist(),
            "candidate_scores": reg["scores"],
        },
        "reference_stats": ref_stats,
        "photo_mode": photo_mode,
        "conductor_thresh": int(cfg.classify.ref_conductor_thresh),
        "photo_valid_ratio": round(float(valid_mask.mean()), 4),
        "dropped_by_contrast": dropped_by_contrast,
        "counts": {
            "candidate_components": len(ex["components"]),
            "after_merge": len(candidates) - post["merged_count"],
            "merged": post["merged_count"],
            "dropped_by_area": len(post["dropped"]),
            "final": len(defects),
        },
        "defects": [{k: v for k, v in d.items() if k != "mask"} for d in defects],
        "metrics": metrics,
        "metrics_localization": metrics_loc,
    }

    paths: Dict[str, str] = {}
    if save:
        debug = None
        if cfg.save_debug:
            debug = {
                "ref_corrected": pre_ref["corrected"],
                "test_corrected": pre_test["corrected"],
                "ref_warped": reg["warped_ref"],
                "conductor": (conductor * 255).astype(np.uint8),
                "mask_raw": ex["mask_raw"],
            }
        if save_images:
            paths = save_outputs(out_dir, tag, test_img, result_img, ex["diff"], ex["mask"], defects, report, debug)
        else:
            # 大规模批量时只落清单与报告，不落图（500 例逐例存图约 500MB）
            outline = Path(out_dir)
            outline.mkdir(parents=True, exist_ok=True)
            paths = {
                "defects_json": str(save_json(outline / f"{tag}_defects.json",
                                              [{k: v for k, v in d.items() if k != "mask"} for d in defects])),
                "report": str(save_json(outline / f"{tag}_report.json", report)),
            }
        paths["defects_csv"] = str(save_defects_csv(Path(out_dir) / f"{tag}_defects.csv", defects))

    return {
        "tag": tag,
        "defects": defects,
        "metrics": metrics,
        "metrics_loc": metrics_loc,
        "registration": report["registration"],
        "counts": report["counts"],
        "report": report,
        "result_image": result_img,
        "paths": paths,
    }


def run_batch(
    pairs: List[Tuple[str | Path, str | Path]],
    out_dir: str | Path,
    cfg: Optional[Config] = None,
    gt_lookup: Optional[Dict[str, str | Path]] = None,
    save: bool = True,
    images_limit: int = 0,
    keep_images: bool = True,
) -> Dict[str, Any]:
    """批量处理多对图像，汇总指标。

    images_limit > 0 时只对前 N 例保存结果图/差分图/掩膜图，其余仅存缺陷清单与报告，
    避免在大数据集（如 DeepPCB 官方测试集 500 例）上产生数百 MB 图片。

    keep_images=False 时不再把「结果图 ndarray」和「每个缺陷的掩膜」留在返回值里——
    大规模批量（尤其参数扫掠要跑几十个配置）时这些中间量会累积到 GB 级内存。
    """
    cfg = cfg or default_config()
    results = []
    for idx, (ref_p, test_p) in enumerate(pairs):
        tag = Path(test_p).stem
        gt = (gt_lookup or {}).get(tag)
        save_images = images_limit <= 0 or idx < images_limit
        res = run_pair(ref_p, test_p, out_dir, cfg=cfg, gt_path=gt, tag=tag,
                       save=save, save_images=save_images)
        if not keep_images:
            res["result_image"] = None
            res["defects"] = [{k: v for k, v in d.items() if k != "mask"} for d in res["defects"]]
        results.append(res)

    with_metrics = [r for r in results if r.get("metrics")]
    summary: Dict[str, Any] = {
        "pairs": len(results),
        "total_defects": sum(len(r["defects"]) for r in results),
        "per_pair": [
            {
                "tag": r["tag"],
                "defects": len(r["defects"]),
                "registration": r["registration"]["method"],
                "ncc": r["registration"]["ncc_after"],
                "f1": (r["metrics"] or {}).get("f1"),
            }
            for r in results
        ],
    }
    if with_metrics:
        def _agg(key: str) -> Dict[str, Any]:
            """跨图汇总某一口径的指标（key = metrics / metrics_loc）。"""
            per_class: Dict[str, Dict[str, int]] = {}
            tp_s = fp_s = fn_s = 0
            err = 0.0
            for r in with_metrics:
                m = r.get(key)
                if not m:
                    continue
                tp_s += m["tp"]; fp_s += m["fp"]; fn_s += m["fn"]
                err += (m.get("mean_center_error_px") or 0.0) * m["tp"]
                for cls, mc in m["per_class"].items():
                    agg = per_class.setdefault(cls, {"gt": 0, "det": 0, "tp": 0, "fp": 0, "fn": 0})
                    for k in ("gt", "det", "tp", "fp", "fn"):
                        agg[k] += int(mc.get(k, 0))
            for cls, agg in per_class.items():
                p = agg["tp"] / (agg["tp"] + agg["fp"]) if (agg["tp"] + agg["fp"]) else 0.0
                rc = agg["tp"] / (agg["tp"] + agg["fn"]) if (agg["tp"] + agg["fn"]) else 0.0
                agg.update({
                    "precision": round(p, 4),
                    "recall": round(rc, 4),
                    "f1": round(2 * p * rc / (p + rc), 4) if (p + rc) else 0.0,
                })
            p_all = tp_s / (tp_s + fp_s) if (tp_s + fp_s) else 0.0
            r_all = tp_s / (tp_s + fn_s) if (tp_s + fn_s) else 0.0
            return {
                "tp": tp_s, "fp": fp_s, "fn": fn_s,
                "precision": round(p_all, 4),
                "recall": round(r_all, 4),
                "f1": round(2 * p_all * r_all / (p_all + r_all), 4) if (p_all + r_all) else 0.0,
                "mean_center_error_px": round(err / max(1, tp_s), 2),
                "per_class": dict(sorted(per_class.items(), key=lambda kv: -kv[1]["gt"])),
            }

        main_agg = _agg("metrics")
        summary["overall"] = {k: v for k, v in main_agg.items() if k != "per_class"}
        summary["per_class"] = main_agg["per_class"]
        summary["mean_center_error_px"] = main_agg["mean_center_error_px"]
        loc_agg = _agg("metrics_loc")
        summary["overall_localization"] = {k: v for k, v in loc_agg.items() if k != "per_class"}
        summary["per_class_localization"] = loc_agg["per_class"]
    return {"summary": summary, "results": results}