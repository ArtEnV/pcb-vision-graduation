#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GUI 自检：不点鼠标也能验证「按钮 → 检测 → 界面更新」整条链路。

做法：构造真实的 App 窗口对象，直接驱动它的控件状态（相当于替你点了「载入示例数据」
和「开始检测」），然后检查：
    1) 检测是否完成（不是靠猜，而是等 worker 线程把结果放进队列）；
    2) 缺陷清单表格是否真的填进了行，且行数与检出缺陷数一致；
    3) 两张画布（结果图 / 差分图）是否真的画上了图；
    4) 状态栏与指标栏文字是否更新。

用法：
    python tools/verify_gui.py                # 跑完即关（CI 式自检）
    python tools/verify_gui.py --hold 30      # 结果展示 30 秒不关闭（人工看一眼）
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pcb import paths  # noqa: E402

CODE = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description="GUI 自检")
    ap.add_argument("--hold", type=float, default=0.0, help="检测完成后保持窗口打开的秒数")
    ap.add_argument("--timeout", type=float, default=180.0, help="等待检测完成的上限秒数")
    ap.add_argument("--data", default=None, help="示例数据目录（默认自动解析 数据集\\DeepPCB测试集）")
    args = ap.parse_args()

    from gui import App

    data = Path(args.data) if args.data else paths.converted_dir()
    pairs = sorted((data / "test").glob("*_test.png")) or sorted((data / "test").glob("*.png"))
    if not pairs:
        print(f"[SKIP] 数据集为空：{data}")
        return 2
    test = pairs[0]
    ref = data / "reference" / test.name.replace("test_", "ref_")
    gt = data / "annotations" / f"{test.stem}.json"

    app = App()
    app.update()
    checks = []

    # 1) 模拟用户操作：填路径 + 点「开始检测」
    app.var_ref.set(str(ref))
    app.var_test.set(str(test))
    app.var_gt.set(str(gt) if gt.exists() else "")
    app._start()
    app.update()

    # 2) 等待 worker 线程完成（驱动 Tk 事件循环，让 _poll 能取出结果）
    started = time.time()
    while app.busy and time.time() - started < args.timeout:
        app.update()
        time.sleep(0.05)
    checks.append(("检测完成", not app.busy and app.last is not None,
                   f"耗时 {getattr(app.last or {}, 'get', lambda *_: 0)('elapsed', 0):.2f}s"))

    res = app.last or {}
    defects = res.get("defects", [])
    rows = getattr(app, "_rows", [])                      # 表格已改为 Canvas 自绘，数据在 _rows
    checks.append(("缺陷清单行数=检出缺陷数", len(rows) == len(defects) and len(defects) > 0,
                   f"表格 {len(rows)} 行 / 检出 {len(defects)} 个"))
    checks.append(("表格已绘制到画布", len(app.table.find_all()) > 0,
                   f"表格画布 items={len(app.table.find_all())}"))
    checks.append(("结果图画布已渲染", len(app.canvases["result"].find_all()) > 0,
                   f"canvas items={len(app.canvases['result'].find_all())}"))
    checks.append(("差分图画布已渲染", len(app.canvases["diff"].find_all()) > 0,
                   f"canvas items={len(app.canvases['diff'].find_all())}"))
    checks.append(("状态栏已更新", "完成" in app.var_status.get(), app.var_status.get()[:60] + "…"))
    metrics = res.get("metrics")
    loc = res.get("metrics_loc")
    metric_text = app.var_metric.get()
    if metrics:
        # 指标栏必须同时给出「定位」与「严格」两套口径，且数值与流水线返回值一致
        # （不只是检查出现了 F1 三个字，防止只显示一套口径时误判为通过）。
        checks.append(("指标栏已更新",
                       "定位" in metric_text and "严格" in metric_text
                       and f"F1={metrics['f1']:.3f}" in metric_text
                       and (not loc or f"F1={loc['f1']:.3f}" in metric_text),
                       metric_text[:80]))
    else:
        checks.append(("指标栏已更新", "无真值" in metric_text,
                       metric_text[:80] + "（无标注时应提示未评估）"))
    paths_ok = all(Path((res.get("paths") or {}).get(k, "")).exists() for k in ("result", "diff", "defects_csv"))
    checks.append(("结果文件已落盘", paths_ok, str((res.get("paths") or {}).get("result", "—"))))

    # 窗框：已回退为 Windows 原生边框，靠 DWM 着色美化（不再是自绘无边框）
    try:
        checks.append(("使用系统原生窗框", not bool(app.overrideredirect()),
                       f"overrideredirect={bool(app.overrideredirect())}"))
        import ctypes

        dwm = ctypes.windll.dwmapi
        hwnd = app._hwnd()

        def _get(attr: int) -> int:
            v = ctypes.c_int()
            dwm.DwmGetWindowAttribute(hwnd, attr, ctypes.byref(v), ctypes.sizeof(v))
            return v.value

        h = app.T["header"].lstrip("#")
        colorref = (int(h[4:6], 16) << 16) | (int(h[2:4], 16) << 8) | int(h[0:2], 16)
        cv = ctypes.c_int(colorref)
        hr = dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(cv), ctypes.sizeof(cv))
        # 注意：DWMWA_CAPTION_COLOR(35) 是只写属性，回读会返回 E_INVALIDARG（0x80070057），
        # 所以这里只校验设置调用是否成功；深色模式与圆角属性可以回读校验。
        checks.append(("标题栏着色调用成功", hr == 0, f"DwmSetWindowAttribute(35) HRESULT={hr}（0=S_OK）"))
        checks.append(("深色标题栏生效", _get(20) == 1, f"DWMWA_USE_IMMERSIVE_DARK_MODE={_get(20)}"))
        checks.append(("窗口圆角生效", _get(33) == 2, f"DWMWA_WINDOW_CORNER_PREFERENCE={_get(33)}"))
    except Exception as exc:  # noqa: BLE001
        checks.append(("窗框检查", False, f"{type(exc).__name__}: {exc}"))

    print("\n=== GUI 自检 ===")
    ok_all = True
    for name, ok, detail in checks:
        ok_all = ok_all and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    print("=== " + ("全部通过" if ok_all else "存在未通过项") + " ===")

    if args.hold > 0:
        print(f"窗口保持 {args.hold:.0f} 秒供人工查看…")
        end = time.time() + args.hold
        while time.time() < end:
            app.update()
            time.sleep(0.05)

    app.destroy()
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
