# -*- coding: utf-8 -*-
"""数据集与输出目录的路径解析（唯一来源）。

**为什么要有这个模块**：PCB 缺陷图（数据集）与程序代码是分开放的——数据集统一放在
工作区的 ``数据集\\`` 目录下，程序按下面的顺序去**找**它，而不是把路径写死在一堆文件里。
换机器、换目录、单独把程序拷走时，只要满足下面任一条件就能跑起来：

查找顺序（先命中先用）：

1. 环境变量 ``PCB_DATASET_DIR`` / ``PCB_SYNTHETIC_DIR`` / ``PCB_RAW_DIR``
   （显式指定；指定了但不存在会直接报错，避免静默跑空）
2. 程序目录内自带一份：``<程序>/data_deeppcb``、``<程序>/data``
   （把数据集连同程序一起拷走时走这条）
3. 本工作区布局：``<工作区>/数据集/DeepPCB测试集``、``<工作区>/数据集/合成样本``

**输出不写进数据集目录**：结果图、缺陷清单、报告、参数扫描结果一律写在程序目录内
（``<程序>/data/outputs``、``<程序>/data/gui_output``、``<程序>/data/sweep``），
这样数据集目录始终是干净的原始数据。
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]        # …\PCB缺陷检测程序
WORKSPACE_DIR = PROJECT_DIR.parent                       # …\工作区：毕业设计
DATASET_DIR = WORKSPACE_DIR / "数据集"

CONVERTED_NAME = "DeepPCB测试集"      # 程序实际跑的 500 对（reference/test/annotations）
SYNTHETIC_NAME = "合成样本"           # 程序自带的 4 对小样本，可重新生成
RAW_NAME = "DeepPCB原始"             # 官方仓库克隆（含 PCBData 原图与原始标注）
REAL_PHOTO_NAME = "真实照片"          # PKU/HRIPCB 真实照片（单张，无配对参考图）


def _pick(env: str, candidates, probe: str, label: str) -> Path:
    """按 环境变量 → 本地自带 → 工作区数据集 的顺序挑一个存在的目录。"""
    forced = os.environ.get(env)
    if forced:
        path = Path(forced)
        if not (path / probe).exists():
            raise FileNotFoundError(f"{env}={path} 里找不到 {probe}\\，不是有效的数据集目录")
        return path
    for base in candidates:
        if (base / probe).exists():
            return base
    tried = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"{label}：以下位置都没有找到（判断依据是存在 {probe}\\）：\n  {tried}\n"
        f"可以用环境变量 {env} 直接指定，或用命令行 --data 覆盖。")


def converted_dir() -> Path:
    """DeepPCB 转换后的测试集：``reference/ test/ annotations/``。"""
    return _pick("PCB_DATASET_DIR",
                 (PROJECT_DIR / "data_deeppcb", DATASET_DIR / CONVERTED_NAME),
                 "test", "找不到 DeepPCB 测试集")


def synthetic_dir() -> Path:
    """程序自带的合成样本：``reference/ test/ annotations/``（由 tools 生成）。"""
    return _pick("PCB_SYNTHETIC_DIR",
                 (PROJECT_DIR / "data", DATASET_DIR / SYNTHETIC_NAME),
                 "test", "找不到合成样本")


def raw_deeppcb_dir() -> Path:
    """DeepPCB 官方仓库克隆（用于重新转换数据集）。"""
    return _pick("PCB_RAW_DIR",
                 (PROJECT_DIR / "datasets" / "DeepPCB", DATASET_DIR / RAW_NAME),
                 "PCBData", "找不到 DeepPCB 原始仓库")


def real_photo_dir() -> Path:
    """真实 PCB 照片数据集（PKU / HRIPCB：images/ + Annotations/，693 张 6 类）。

    注意：这是单张缺陷照片，没有同一块板的无缺陷参考图，只能用于
    tools/real_photo_eval.py 的 canary / inject 两类验证，不能做成对评估。
    """
    return _pick("PCB_REAL_PHOTO_DIR", (DATASET_DIR / REAL_PHOTO_NAME,),
                 "images", "找不到真实照片数据集（见 数据集/说明.md 的下载说明）")


def outputs_dir() -> Path:
    """批量检测的输出目录（结果图 / 清单 / 报告 / 汇总）。"""
    return PROJECT_DIR / "data" / "outputs"


def gui_output_dir() -> Path:
    """图形界面的输出目录（点「打开结果目录」打开的就是这里）。"""
    return PROJECT_DIR / "data" / "gui_output"


def sweep_dir() -> Path:
    """参数扫描的输出目录。"""
    return PROJECT_DIR / "data" / "sweep"


def describe() -> str:
    """把当前解析结果拼成一段可读文本（诊断用）。"""
    lines = [f"工作区   : {WORKSPACE_DIR}", f"程序目录 : {PROJECT_DIR}"]
    for label, fn in (("DeepPCB测试集", converted_dir), ("合成样本", synthetic_dir),
                      ("DeepPCB原始", raw_deeppcb_dir)):
        try:
            path = fn()
            n = len(list((path / "test").glob("*.png"))) if (path / "test").is_dir() else "-"
            lines.append(f"{label} : {path}（test 下 {n} 张）")
        except Exception as exc:                       # noqa: BLE001
            lines.append(f"{label} : 不可用（{exc}）")
    try:
        rp = real_photo_dir()
        n = len(list((rp / "images").rglob("*.jpg")))
        lines.append(f"真实照片 : {rp}（images 下 {n} 张）")
    except Exception as exc:                       # noqa: BLE001
        lines.append(f"真实照片 : 不可用（{exc}）")
    lines.append(f"输出目录 : {outputs_dir()}")
    return "\n".join(lines)


if __name__ == "__main__":                             # 直接运行本文件可自检路径
    print(describe())
