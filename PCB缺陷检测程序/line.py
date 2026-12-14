#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""产线无人值守入口（工位控制器命令行）。

与 main.py 的区别：main.py 是"人跑实验"的入口，本文件是"上产线长期无人值守"的入口——
轮询进料、四态判决、逐板记录、自愈、漂移告警、配方锁定。设计说明见 ``流水线模式.md``。

用法示例：
    # ① 上线前自检（目录/参考图/磁盘/配方/流水线冒烟，全 PASS 才开线）
    python line.py --self-check --watch D:\\line\\frames --ref-dir D:\\line\\golden

    # ② 标定：空板自己跟自己比，应检出 0 个缺陷，并把 NCC 记为基线
    python line.py --canary --watch D:\\line\\frames --ref-dir D:\\line\\golden

    # ③ 锁定配方（"调试一次"到此结束；运行时被改动会告警）
    python line.py --lock-recipe --out data\\line

    # ④ 正式运行（持续轮询；--max-boards/--seconds 用于试运行）
    python line.py --watch D:\\line\\frames --ref-dir D:\\line\\golden --out data\\line

    # ⑤ 查看统计与告警
    python line.py --stats --out data\\line
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pcb import paths  # noqa: E402
from pcb.config import default_config  # noqa: E402
from pcb.station import LineConfig, Station  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PCB 缺陷检测 · 产线无人值守工位")
    p.add_argument("--watch", help="进料目录（相机/上位机落图的位置）")
    p.add_argument("--ref-dir", default="", help="金标准板目录（标定一次、长期使用）")
    p.add_argument("--ref-pattern", default="{board}_ref.png",
                   help="逐板模板命名（含 {board}）；传空字符串表示只用金标准板")
    p.add_argument("--test-pattern", default="*.png", help="进料图匹配规则")
    p.add_argument("--out", default=str(paths.PROJECT_DIR / "data" / "line"), help="记录与结果目录")
    p.add_argument("--ng-defects", type=int, default=1, help="缺陷数 >= 此值判 NG（默认 1）")
    p.add_argument("--poll", type=float, default=0.5, help="进料轮询间隔（秒）")
    p.add_argument("--settle", type=float, default=0.8, help="文件写入稳定判定（秒）")
    p.add_argument("--window", type=int, default=50, help="滑动统计窗口（板数）")
    p.add_argument("--ncc-warn", type=float, default=0.95, help="配准 NCC 告警线")
    p.add_argument("--ng-rate-warn", type=float, default=0.6, help="NG 率告警线")
    p.add_argument("--disk-min-gb", type=float, default=2.0, help="磁盘余量下限（GB）")
    p.add_argument("--keep-days", type=int, default=14, help="结果保留天数")
    p.add_argument("--max-boards", type=int, default=0, help="处理 N 块后退出（0=不限）")
    p.add_argument("--seconds", type=float, default=0.0, help="运行 N 秒后退出（0=不限）")
    p.add_argument("--station-name", default="line-01", help="工位名（写进配方与日志）")

    act = p.add_argument_group("动作（不带则进入持续运行）")
    act.add_argument("--self-check", action="store_true", help="上线前自检")
    act.add_argument("--canary", action="store_true", help="空板自检并记录标定基线")
    act.add_argument("--lock-recipe", action="store_true", help="锁定配方")
    act.add_argument("--unlock-recipe", action="store_true", help="解锁配方")
    act.add_argument("--stats", action="store_true", help="打印统计与告警")
    act.add_argument("--reset", action="store_true",
                     help="换料号/重新开始统计：把 boards.jsonl 归档备份后清空（不删结果图）")

    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="覆盖检测参数（同 main.py，可重复）")
    p.add_argument("--no-images", action="store_true", help="不保存结果图（省磁盘）")
    p.add_argument("--quiet", action="store_true", help="不打印逐板日志")
    return p


def _line_config(args) -> LineConfig:
    kwargs = {f.name: getattr(args, f.name) for f in fields(LineConfig) if hasattr(args, f.name)}
    kwargs.update(
        name=args.station_name,
        watch_dir=args.watch or "",
        reference_dir=args.ref_dir or "",
        out_dir=args.out,
        poll_interval=args.poll,
        settle_seconds=args.settle,
        ng_rate_warn=args.ng_rate_warn,
        save_images=not args.no_images,
    )
    return LineConfig(**kwargs)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    params = default_config()
    if args.set:
        params.override(**dict(kv.split("=", 1) for kv in args.set if "=" in kv))

    cfg = _line_config(args)
    station = Station(cfg, params=params, verbose=not args.quiet)

    if args.reset:
        # 换料号/重新统计：归档旧日志后清空（同板号不会被重复质检，测试时也靠它隔离）
        import shutil
        from datetime import datetime

        station.out.mkdir(parents=True, exist_ok=True)
        if station.log_path.exists():
            bak = station.log_path.with_name(
                f"boards_{datetime.now():%Y%m%d_%H%M%S}.jsonl.bak")
            shutil.move(str(station.log_path), str(bak))
            print(f"旧记录已归档：{bak}")
        for extra in ("station_status.json",):
            p = station.out / extra
            if p.exists():
                p.unlink()
        print(f"统计已重置（结果图保留在 {station.out / 'results'}）")
        if not (args.watch or args.lock_recipe or args.unlock_recipe or args.stats):
            return 0                      # --reset 是独立动作，不需要进料目录

    station.prepare()

    # —— 配方管理（不需要进料目录）
    if args.lock_recipe or args.unlock_recipe:
        locked = bool(args.lock_recipe)
        rec = station.write_recipe(locked=locked, note="锁定配方" if locked else "解锁配方")
        print(f"配方 v{rec['version']} 已{'锁定' if locked else '解锁'}：{station.recipe_path}")
        return 0

    if args.stats:
        st = station.stats()
        alarms = station.check_alarms(st)
        print(json.dumps(st, ensure_ascii=False, indent=2))
        print("\n告警：" + ("\n  - ".join(alarms) if alarms else "无"))
        print(f"记录：{station.log_path}（共 {len(station.records)} 块板）")
        return 0

    if not args.watch:
        print("缺少 --watch（进料目录）。用 --stats/--lock-recipe 时可不带。", file=sys.stderr)
        return 2

    # —— 自检
    if args.self_check:
        checks = station.self_check()
        print(f"=== 上线前自检（{station.out}）===")
        ok_all = True
        for name, ok, detail in checks:
            ok_all = ok_all and ok
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        print("=== " + ("全部通过，可以开线" if ok_all else "存在未通过项，请先处理") + " ===")
        return 0 if ok_all else 1

    # —— 标定
    if args.canary:
        res = station.canary()
        print(f"=== 空板自检（canary）===\n{json.dumps(res, ensure_ascii=False, indent=2)}")
        if res.get("ok"):
            print("系统处于标定状态：基线已写入配方，可用 --lock-recipe 锁定。")
            return 0
        print("空板即检出缺陷 → 系统已偏离标定状态，先查参数/照明/夹具后再上线。")
        return 1

    # —— 正式运行
    st = station.run_forever(max_boards=args.max_boards, seconds=args.seconds)
    print("\n=== 工位统计（最近 %d 块）===" % st["n"])
    print(f"良率 {st['yield_rate']:.1%} | NG {st['ng_rate']:.1%} | 待复判 {st['review_rate']:.1%} "
          f"| 异常 {st['error_rate']:.1%}")
    print(f"平均配准 NCC {st['mean_ncc'] if st['mean_ncc'] is None else round(st['mean_ncc'], 4)} | "
          f"平均缺陷 {st['mean_defects']:.2f} | 平均耗时 {st['mean_elapsed'] or 0:.2f}s")
    if st.get("classes"):
        print("缺陷分布：" + "、".join(f"{k}×{v}" for k, v in st["classes"].items()))
    alarms = station.check_alarms(st)
    print("告警：" + ("\n  - ".join(alarms) if alarms else "无"))
    print(f"逐板记录：{station.log_path}")
    print(f"状态心跳：{station.status_path}")
    return 0 if station.state != "PAUSED" else 3


if __name__ == "__main__":
    raise SystemExit(main())
