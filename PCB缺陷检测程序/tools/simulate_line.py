#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""产线仿真器：没有真实产线也能把"无人值守流程"整条走一遍。

做法：从 DeepPCB 原始仓库里挑一个 **group**（一个 group = 同一板型的上百对图，
这正是产线上"一个料号"的情形），按节拍把板子写进进料目录，并用同组的 `_temp.jpg`
当金标准参考图；干净板用 temp 图冒充"待检的合格板"，不良板用 `_test.jpg`（带真值标注）。

还可注入真实产线会遇到的故障，用来验证工位控制器的自愈与告警：

    --inject missing_ref:3   第 3 块不给参考图        → 期望 REVIEW（失败安全，不放行）
    --inject corrupt:5       第 5 块写坏文件          → 期望 REVIEW/ERROR，且不停机
    --inject drift:8         第 8 块模拟相机漂移      → 期望 NCC 下降并触发告警
    --inject slow:11         第 11 块分两次写入        → 验证"文件写完才处理"的判定

同时写一份场景化真值（如 ``gt_product20085000_20.jsonl``），供核对工位判决的正确率；
按场景命名是为了避免多次仿真互相覆盖（否则核对工具会拿错真值）。

用法：
    python tools/simulate_line.py --boards 20 --interval 0.4 \\
        --inject missing_ref:3 --inject corrupt:5 --inject drift:8 --inject slow:11
"""

from __future__ import annotations

import argparse
import json
import random
import shutil

import numpy as np
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pcb import paths  # noqa: E402

try:
    from PIL import Image, ImageFilter
except Exception:                                       # pragma: no cover
    Image = None


def find_group(raw: Path, group: str = "") -> Path:
    """在原始仓库里挑一个分组目录（默认挑图像最多的那个）。"""
    data = raw / "PCBData"
    groups = sorted(p for p in data.iterdir() if p.is_dir())
    if not groups:
        raise SystemExit(f"没找到分组：{data}")
    if group:
        hit = [g for g in groups if g.name == group]
        if not hit:
            raise SystemExit(f"没有分组 {group}，可选：{[g.name for g in groups]}")
        group_dir = hit[0]
    else:
        group_dir = max(groups, key=lambda g: sum(1 for _ in g.rglob("*_test.jpg")))
    subs = [p for p in group_dir.iterdir() if p.is_dir() and not p.name.endswith("_not")]
    if not subs:
        raise SystemExit(f"分组里没有图像子目录：{group_dir}")
    return subs[0]


def gt_count(not_dir: Path, stem: str) -> int:
    """读真值标注（空格分隔的 x1 y1 x2 y2 type 行）统计缺陷数。

    注意：官方仓库的标注文件在 ``<分组>_not/`` 目录下、文件名是 ``<ID>.txt``（**不带** _not 后缀），
    且字段是空格分隔——这两点官方 README 都没写对，转换器脚注里也记着同样的坑。
    """
    f = not_dir / f"{stem}.txt"
    if not f.exists():
        return 0
    n = 0
    for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
        if len(line.split()) >= 5:
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description="产线仿真器")
    ap.add_argument("--boards", type=int, default=20, help="灌多少块板")
    ap.add_argument("--interval", type=float, default=0.4, help="两块板之间的间隔（秒）")
    ap.add_argument("--defect-rate", type=float, default=0.4, help="不良板比例")
    ap.add_argument("--group", default="", help="指定分组（默认取最大的一组）")
    ap.add_argument("--frames", default=str(paths.PROJECT_DIR / "data" / "line_sim" / "frames"),
                    help="进料目录（工位的 --watch）")
    ap.add_argument("--ref-dir", default=str(paths.PROJECT_DIR / "data" / "line_sim" / "golden"),
                    help="金标准板目录（工位的 --ref-dir）")
    ap.add_argument("--seed", type=int, default=7, help="随机种子（保证可复现）")
    ap.add_argument("--clean", action="store_true", help="先清空进料目录")
    ap.add_argument("--golden-only", action="store_true",
                    help="不写逐板模板，只给一块金标准板（真实产线的典型做法：标定一次、长期使用）")
    ap.add_argument("--product", default="",
                    help="单一料号模式：所有板子都取自同一个 ID（temp/test 同板型），"
                         "这才是「一块金标准板管一条线」的真实场景。传给该模式一个 ID，如 20085000")
    ap.add_argument("--noise", type=float, default=6.0,
                    help="单一料号模式下给额外干净板加的噪声强度（让每块板有差异）")
    ap.add_argument("--drift-blur", type=float, default=12.0,
                    help="--inject drift 的离焦强度（半径）。实测：半径 0/4/8/12 对应配准 NCC "
                         "0.990/0.981/0.960/0.936，半径 ≥10 才会跌破 0.95 告警线")
    ap.add_argument("--product-boards", type=int, default=0, help="单一料号模式灌多少块板（默认取 --boards）")
    ap.add_argument("--inject", action="append", default=[], metavar="KIND:N",
                    help="注入故障，可重复：missing_ref:N / corrupt:N / drift:N / slow:N")
    args = ap.parse_args()

    raw = paths.raw_deeppcb_dir()
    group_dir = find_group(raw, args.group)
    not_dir = group_dir.parent / f"{group_dir.name}_not"
    temps = sorted(group_dir.glob("*_temp.jpg"))
    tests = sorted(group_dir.glob("*_test.jpg"))
    if not temps:
        raise SystemExit(f"分组里没有模板图：{group_dir}")

    frames, ref_dir = Path(args.frames), Path(args.ref_dir)
    if args.clean:
        shutil.rmtree(frames, ignore_errors=True)
        shutil.rmtree(ref_dir, ignore_errors=True)
    frames.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    golden_src = temps[0]
    shutil.copy2(golden_src, ref_dir / "golden_ref.jpg")     # 金标准板（标定一次）

    inj = {}
    for item in args.inject:
        kind, _, num = item.partition(":")
        nums = set()
        for part in num.split(","):
            if "-" in part:                                  # 支持区间：drift:6-20
                lo, _, hi = part.partition("-")
                nums.update(range(int(lo), int(hi) + 1))
            elif part.strip():
                nums.add(int(part))
        inj.setdefault(kind, set()).update(nums)

    rng = random.Random(args.seed)
    gt_rows = []
    n_ng = 0

    # —— 单一料号模式：一块金标准板 + 同一板型的多块板（真实产线场景）
    if args.product:
        pid = args.product
        temp = group_dir / f"{pid}_temp.jpg"
        test = group_dir / f"{pid}_test.jpg"
        if not temp.exists():
            raise SystemExit(f"料号 {pid} 没有模板图：{temp}")
        shutil.copy2(temp, ref_dir / "golden_ref.jpg")
        n_boards = args.product_boards or args.boards
        print(f"单一料号模式：板型 {pid}，金标准板 {temp.name}，灌 {n_boards} 块板")
        for i in range(1, n_boards + 1):
            board = f"board_{i:04d}"
            dst = frames / f"{board}.png"
            # 前两块：干净板（用模板图，模拟产线正常来料）；之后每 3 块夹一块不良板
            use_defect = test.exists() and i > 2 and i % 3 == 0
            if use_defect:
                src = test
                n_gt = gt_count(not_dir, pid)
            else:
                src = temp
                n_gt = 0
            if i in inj.get("corrupt", set()):
                dst.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
            elif i in inj.get("slow", set()):
                data = src.read_bytes()
                dst.write_bytes(data[: len(data) // 2])
                time.sleep(1.2)
                dst.write_bytes(data)
            elif i in inj.get("drift", set()) and Image is not None:
                im = Image.open(src).convert("L").filter(ImageFilter.GaussianBlur(args.drift_blur))
                im.convert("RGB").save(dst)
            elif n_gt == 0 and args.noise > 0 and Image is not None:
                # 干净但每块略有差异（噪声），模拟真实来料的个体差异
                arr = np.asarray(Image.open(src).convert("L"), float)
                arr += rng.gauss(0, args.noise)
                Image.fromarray(np.clip(arr, 0, 255).astype("uint8")).convert("RGB").save(dst)
            else:
                shutil.copy2(src, dst)
            gt_rows.append({"board": board, "defects_gt": n_gt,
                            "expect": "NG" if n_gt > 0 else "OK",
                            "note": ",".join(k for k, v in inj.items() if i in v),
                            "src": src.name})
            n_ng += 1 if n_gt > 0 else 0
            print(f"  #{i:>3} {board} ← {src.name}  真值 {n_gt} 个 → 期望 "
                  f"{'NG' if n_gt > 0 else 'OK'}")
            if i < n_boards and args.interval > 0:
                time.sleep(args.interval)
        gt_path = frames.parent / f"gt_product{pid}_{n_boards}.jsonl"
        with gt_path.open("w", encoding="utf-8") as fh:
            for row in gt_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"\n仿真完成：{n_boards} 块板（其中不良 {n_ng} 块），进料目录 {frames}")
        print(f"金标准板 {ref_dir / 'golden_ref.jpg'}；真值 {gt_path}")
        return 0

    print(f"分组 {group_dir.name}：{len(temps)} 块模板 + {len(tests)} 块不良图；金标准板 {golden_src.name}")
    for i in range(1, args.boards + 1):
        board = f"board_{i:04d}"
        dst = frames / f"{board}.png"
        use_defect = rng.random() < args.defect_rate and tests
        src = rng.choice(tests) if use_defect else rng.choice(temps)
        # 注意：Path.stem 只去掉最后一个扩展名，`20085000_test.jpg` 的 stem 是 `20085000_test`，
        # 而标注文件名是 `20085000.txt`，所以这里要把 _test/_temp 也去掉。
        src_id = src.stem.replace("_test", "").replace("_temp", "")
        n_gt = gt_count(not_dir, src_id) if use_defect else 0
        if i in inj.get("missing_ref", set()):
            print(f"  （board {i} 故意不给参考图）")

        # 逐板模板：必须是**同一 ID** 的 temp（同板型！不同 ID 是不同板子，配错会得到 NCC≈0.05 的垃圾结果）
        # missing_ref 注入时故意不给；--golden-only 时一律不给
        if not args.golden_only and i not in inj.get("missing_ref", set()):
            shutil.copy2(group_dir / f"{src_id}_temp.jpg", frames / f"{board}_ref.png")

        if i in inj.get("corrupt", set()):
            dst.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)      # 头部像 PNG、内容损坏
        elif i in inj.get("slow", set()):
            data = src.read_bytes()                                 # 分两次写：先一半（文件"未写完"）
            dst.write_bytes(data[: len(data) // 2])
            time.sleep(1.2)
            dst.write_bytes(data)
        elif i in inj.get("drift", set()) and Image is not None:
            # 相机漂移：离焦模糊 + 亮度梯度（照明/焦距变化的典型表现）
            im = Image.open(src).convert("L").filter(ImageFilter.GaussianBlur(args.drift_blur))
            arr = im.load()
            w, h = im.size
            for x in range(0, w, 4):
                for y in range(0, h, 4):
                    v = min(255, int(arr[x, y] * (0.72 + 0.5 * x / w)))
                    arr[x, y] = v
            im.convert("RGB").save(dst)
        else:
            shutil.copy2(src, dst)

        note = "drift" if i in inj.get("drift", set()) else ""
        gt_rows.append({"board": board, "defects_gt": n_gt,
                        "expect": "NG" if n_gt > 0 else "OK", "note": note,
                        "src": src.name})
        n_ng += 1 if n_gt > 0 else 0
        print(f"  #{i:>3} {board} ← {src.name}  真值 {n_gt} 个 → 期望 "
              f"{'NG' if n_gt > 0 else 'OK'}"
              f"{'（注入:' + ','.join(k for k, v in inj.items() if i in v) + '）' if any(i in v for v in inj.values()) else ''}")
        if i < args.boards and args.interval > 0:
            time.sleep(args.interval)

    gt_path = frames.parent / f"gt_group{group_dir.name}_{args.boards}.jsonl"
    with gt_path.open("w", encoding="utf-8") as fh:
        for row in gt_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\n仿真完成：{args.boards} 块板（其中不良 {n_ng} 块），进料目录 {frames}")
    print(f"金标准板 {ref_dir / 'golden_ref.jpg'}；真值 {gt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
