#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合成样本生成命令行入口。

    python tools/make_synthetic_samples.py --out ../data --rotations 0,1.2,2.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pcb import paths  # noqa: E402

from pcb.synthetic import generate_samples  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="生成合成 PCB 样本对（参考图 / 待检图 / 真值标注）")
    p.add_argument("--out", default=None, help="输出目录（默认 数据集\合成样本）")
    p.add_argument("--seed", type=int, default=20260920)
    p.add_argument("--rotations", default="0,1.2,2.0", help="逗号分隔的旋转角（度）")
    p.add_argument("--no-clean", action="store_true", help="不生成无缺陷（合格板）样本")
    args = p.parse_args()

    rotations = tuple(float(x) for x in args.rotations.split(",") if x.strip())
    generate_samples(args.out or paths.synthetic_dir(), seed=args.seed, rotations=rotations,
                     include_clean=not args.no_clean)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
