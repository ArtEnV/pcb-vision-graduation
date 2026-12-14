#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PCB 缺陷检测系统 —— 图形界面。

技术选型：Tkinter（Python 自带）+ Pillow 显示图像，不引入任何额外依赖，
离线可跑、答辩现场可直接双击启动（见 启动检测界面.bat）。

界面结构：
    顶部标题栏
    ├─ 左侧「图像 / 检测参数」控制面板（可调参数与 CLI 的 --set 完全一致）
    └─ 右侧结果区：检测结果图 + 差分图（并排）+ 缺陷清单表格
    底部状态栏：配准方式与 NCC、耗时、准确率指标

启动：
    .venv\\Scripts\\python.exe gui.py
    或双击 启动检测界面.bat
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pcb.config import default_config  # noqa: E402
from pcb.io_utils import save_defects_csv  # noqa: E402
from pcb.pipeline import run_pair  # noqa: E402
from pcb import paths  # noqa: E402
from pcb.synthetic import generate_samples  # noqa: E402

APP_TITLE = "PCB 缺陷检测系统"
APP_SUB = "基于机器视觉 · 参考图 + 配准 + 差分 + 形态学 + 规则分类"
CODE_DIR = Path(__file__).resolve().parent


def _dataset_dirs() -> "tuple[Optional[Path], Optional[Path]]":
    """返回 (DeepPCB 测试集目录, 合成样本目录)；找不到时返回 None（由界面给提示）。

    数据集统一放在工作区的 数据集\\ 目录下，解析规则见 pcb/paths.py。
    """
    def _try(fn):
        try:
            return fn()
        except Exception:
            return None
    return _try(paths.converted_dir), _try(paths.synthetic_dir)


def _real_photo_demo() -> "Optional[tuple[Path, Path]]":
    """真实照片示例（数据集/真实照片/示例/）：干净参考板 + 真实待检板。

    参考板是同型号 25 张照片逐像素取中值合成的（各张缺陷位置不同，中值把局部缺陷抹掉），
    待检板是一张真实拍摄照片；找不到时返回 None，界面回退到 DeepPCB 二值图示例。
    """
    try:
        demo = paths.real_photo_dir() / "示例"
    except Exception:
        return None
    ref, test = demo / "参考_干净板.png", demo / "待检_01.jpg"
    if ref.exists() and test.exists():
        return ref, test
    return None

# ---- 主题令牌 --------------------------------------------------------------
# 参照现代桌面应用（VS Code / 本机 DSH 客户端实测取色：近黑底 #151517、提升面 #2E2E30、
# 纯白文字 #F3F2F3、蓝色强调 #586FAC 附近）设计一套令牌，深浅两套共用同一批键名，
# 切换主题时只需重建界面而不用逐控件记账。
# ---- 主题令牌（只保留深色一套；浅色版按要求删除）---------------------------
# 配色参照现代桌面应用（实测本机 DSH 客户端取色：近黑底 #151517、提升面 #2E2E30、
# 纯白文字 #F3F2F3、蓝色强调 #586FAC 附近）。
THEME: Dict[str, str] = {
    "mode": "dark",
    "bg": "#151517",
    "surface": "#1E1E21",
    "surface2": "#2A2A2E",
    "border": "#33333A",
    "text": "#F3F2F3",
    "muted": "#9A9BA2",
    "hint": "#7C7D85",
    "accent": "#586FAC",
    "accent_hover": "#6D86C6",
    "accent_text": "#FFFFFF",
    "header": "#111113",
    "canvas": "#1B1B1E",
    "zebra": "#232327",
    "status": "#1A1A1D",
    "sep": "#3A3A41",
}

# 缺陷类别文字色（结果图上的标注色仍由 pcb/visualize.py 决定，两者互不影响）
CLASS_COLORS: Dict[str, str] = {
    "短路": "#FF8A8A", "断路": "#7FA8FF", "鼠咬": "#FFB870", "毛刺": "#7BE08B",
    "针孔": "#E39BFF", "残铜": "#FFD166", "未分类": "#A9A9B2",
}

FONT = "Microsoft YaHei UI"
FONT_MONO = "Consolas"

# 兼容旧引用的深色默认值（新代码统一用 self.T[...]）
_DEF = THEME
BG = _DEF["bg"]
PANEL = _DEF["surface"]
PANEL_SOFT = _DEF["surface2"]
INK = _DEF["text"]
ACCENT = _DEF["accent"]
ACCENT_DARK = _DEF["accent_hover"]
MUTED = _DEF["muted"]
HINT = _DEF["hint"]
LINE = _DEF["border"]
TABLE_ALT = _DEF["zebra"]
STATUS_BG = _DEF["status"]
WHITE = "#FFFFFF"

PARAM_SPECS = [
    ("extract.edge_tolerance_px", "配准容差 (px)", 0, 6, "误检多就调大：容忍几像素的配准残差"),
    ("extract.threshold_floor", "阈值下限", 0, 120, "背景噪声多就调大"),
    ("extract.min_area", "最小面积 (px)", 1, 500, "过小的差异块按噪声丢掉"),
    ("extract.open_ksize", "开运算核", 2, 15, "去掉细碎噪点"),
    ("postprocess.iou_merge", "重叠合并 IoU", 0.05, 0.95, "同一缺陷被切成多块时调小"),
]


def _set_dpi_aware() -> None:
    """Windows 高 DPI 下让界面不发虚（非 Windows 平台静默跳过）。"""
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def _make_app_icon() -> Optional[Path]:
    """用 Pillow 现场生成程序图标（深蓝底 + 铜连线 + 缺陷标记），首次运行时落盘为 .ico。

    这样不依赖外部素材文件，换机器拷过去也能有图标（任务栏 / 窗口左上角 / 快捷方式）。
    """
    ico = CODE_DIR / "assets" / "app.ico"
    if ico.exists():
        return ico
    try:
        from PIL import Image, ImageDraw

        img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([8, 8, 248, 248], radius=54, fill=(11, 31, 75, 255))
        for y in (88, 130, 172):                       # 三条铜走线
            d.rounded_rectangle([48, y - 8, 208, y + 8], radius=8, fill=(216, 154, 74, 255))
        for cx in (76, 180):                           # 两个焊盘
            d.ellipse([cx - 15, 115, cx + 15, 145], fill=(243, 238, 230, 255))
        d.rectangle([118, 118, 138, 142], fill=(11, 31, 75, 255))   # 中间走线的断路缺口
        d.ellipse([146, 88, 180, 122], outline=(226, 74, 74, 255), width=7)  # 缺陷标记圈
        ico.parent.mkdir(parents=True, exist_ok=True)
        img.save(ico, format="ICO", sizes=[(256, 256), (64, 64), (48, 48), (32, 32), (16, 16)])
        return ico
    except Exception:
        return None


class App(tk.Tk):
    def __init__(self, auto_demo: bool = False) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1440x900")
        self.minsize(1024, 640)
        self.T = THEME
        self.configure(bg=self.T["bg"])

        self.out_dir = paths.gui_output_dir()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.queue: "queue.Queue[tuple]" = queue.Queue()
        self.busy = False
        self.last: Optional[Dict[str, Any]] = None
        self._photos: Dict[str, Any] = {}
        self._image_paths: Dict[str, str] = {}
        self._resize_job: Dict[str, Any] = {}
        self._zoom: Dict[str, float] = {"result": 1.0, "diff": 1.0}   # 画布缩放倍率
        self._pan: Dict[str, List[float]] = {"result": [0.0, 0.0], "diff": [0.0, 0.0]}  # 画布平移（像素）
        self._drag: Dict[str, Dict[str, float]] = {}                   # 拖动起点（画布平移用）
        self._img_cache: Dict[str, Any] = {}      # path -> (mtime, PIL.Image)：解码缓存
        self._render_cache: Dict[str, Any] = {}   # key -> ((path,w,h,zoom), PhotoImage)：绘制缓存
        self._photo_items: Dict[str, int] = {}    # key -> 画布上图像 item id（缩放期间隐藏它）
        self._rows: List[Dict[str, Any]] = []     # 缺陷清单行数据（Canvas 表格用）
        self._row_offset = 0                      # 表格滚动位置

        self.var_ref = tk.StringVar()
        self.var_test = tk.StringVar()
        self.var_gt = tk.StringVar()
        self.var_save_debug = tk.BooleanVar(value=False)
        self.var_status = tk.StringVar(value="就绪：选择两张图后点「开始检测」，或先点「载入示例」")
        self.var_reg = tk.StringVar(value="配准：—")
        self.var_metric = tk.StringVar(value="指标：—")
        self.param_vars: Dict[str, tk.StringVar] = {}

        self._build_style()
        self._build_header()
        self._build_status()          # 最底：状态栏
        self._build_action_bar()      # 状态栏之上：常驻动作栏（主按钮永远可见）
        self._build_body()            # 其余空间
        self._bind_shortcuts()
        self.auto_demo = auto_demo
        icon = _make_app_icon()
        if icon is not None:
            try:
                self.iconbitmap(str(icon))
            except Exception:
                pass
        self.after(60, self._apply_win11_chrome)
        self.after(200, self._bring_to_front)
        self.after(700, self._maybe_auto_demo)

    def _hwnd(self) -> int:
        """取本进程的顶层窗口句柄（DWM 标题栏着色用）。

        注意：Tk 里 winfo_id() 是 TkChild（客户区），真正的顶层窗口是它的父窗口 TkTopLevel。
        """
        try:
            import ctypes

            usr = ctypes.windll.user32
            hwnd = usr.GetParent(self.winfo_id()) or self.winfo_id()
            pid = ctypes.c_ulong()
            usr.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if not hwnd or pid.value != os.getpid():
                hwnd = self.winfo_id()
            return hwnd
        except Exception:
            return 0

    def _bind_shortcuts(self) -> None:
        """常用快捷键（现代桌面应用的基本礼貌）。"""
        for seq, fn in (
            ("<Control-o>", lambda e: self._pick("ref")),
            ("<Control-t>", lambda e: self._pick("test")),
            ("<Control-g>", lambda e: self._pick("gt")),
            ("<Control-r>", lambda e: self._start()),
            ("<Control-s>", lambda e: self._export_csv()),
            ("<Control-l>", lambda e: self._load_example()),
            ("<F1>", lambda e: self._show_help()),
        ):
            try:
                self.bind_all(seq, fn)
            except Exception:
                pass

    def _on_wheel(self, key: str, event) -> None:
        """画布滚轮缩放（按住 Ctrl 时按步进缩放，否则恢复 1.0）。"""
        step = 0.15 if getattr(event, "delta", 0) > 0 else -0.15
        self._zoom[key] = max(0.3, min(4.0, self._zoom.get(key, 1.0) + step))
        self._schedule_render(key, immediate=True)

    # ----------------------------------------------------- 画布拖动（图像平移）
    def _on_drag_start(self, key: str, event) -> None:
        """按住左键开始拖动：记住鼠标起点与当前平移量。"""
        self._drag[key] = {"x": float(event.x), "y": float(event.y),
                           "pan_x": float(self._pan.get(key, [0.0, 0.0])[0]),
                           "pan_y": float(self._pan.get(key, [0.0, 0.0])[1])}
        try:
            self.canvases[key].configure(cursor="fleur")
        except Exception:
            pass

    def _on_drag_move(self, key: str, event) -> None:
        """拖动中：只移动画布上的图像 item，不重绘（拖动才跟手）。"""
        drag = self._drag.get(key)
        item = self._photo_items.get(key)
        canvas = self.canvases.get(key)
        if drag is None or item is None or canvas is None:
            return
        pan = self._pan.setdefault(key, [0.0, 0.0])
        pan[0] = drag["pan_x"] + (float(event.x) - drag["x"])
        pan[1] = drag["pan_y"] + (float(event.y) - drag["y"])
        self._clamp_pan(key)
        canvas.coords(item, canvas.winfo_width() // 2 + pan[0],
                      canvas.winfo_height() // 2 + pan[1])

    def _on_drag_end(self, key: str, event) -> None:
        self._drag.pop(key, None)
        try:
            self.canvases[key].configure(cursor="")
        except Exception:
            pass

    def _clamp_pan(self, key: str) -> None:
        """限制平移范围：图像边缘最多拖到画布边缘，不允许整幅图被拖出视野。

        缩放到 1.0（整图刚好适配画布）时上限为 0，即自动回到居中——避免出现
        「拖走了却找不回来」的情况。
        """
        pan = self._pan.setdefault(key, [0.0, 0.0])
        photo = self._photos.get(key)
        canvas = self.canvases.get(key)
        if photo is None or canvas is None:
            pan[0] = pan[1] = 0.0
            return
        max_x = max(0.0, (photo.width() - canvas.winfo_width()) / 2.0)
        max_y = max(0.0, (photo.height() - canvas.winfo_height()) / 2.0)
        pan[0] = max(-max_x, min(max_x, pan[0]))
        pan[1] = max(-max_y, min(max_y, pan[1]))

    # ------------------------------------------------------- Windows 窗框美化
    @staticmethod
    def _colorref(hex_color: str) -> int:
        """#RRGGBB -> Windows COLORREF(0x00BBGGRR)。"""
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return (b << 16) | (g << 8) | r

    def _apply_win11_chrome(self) -> None:
        """把系统标题栏涂成与当前主题一致的颜色、窗口改圆角（Windows 11 的 DWM 属性）。

        用到的属性号：20=深色模式、33=圆角偏好、35=标题栏颜色、36=标题栏文字颜色。
        这些属性在 Windows 10 及更早版本会被忽略，因此整体包在 try/except 里，
        失败也不影响功能——只是窗框回到系统默认样式。
        """
        try:
            import ctypes

            hwnd = self._hwnd()
            dwm = ctypes.windll.dwmapi
            dark = 1 if self.T["mode"] == "dark" else 0

            def _set(attr: int, value: int) -> None:
                v = ctypes.c_int(value)
                dwm.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(v), ctypes.sizeof(v))

            _set(20, dark)                             # 深色/浅色标题栏
            _set(33, 2)                                # DWMWCP_ROUND 圆角
            _set(35, self._colorref(self.T["header"]))  # 标题栏底色 = 头带色
            _set(36, self._colorref("#FFFFFF"))        # 标题栏文字白色
        except Exception:
            pass

    def _maybe_auto_demo(self) -> None:
        """--demo 启动参数：自动载入示例数据并立即检测（答辩现场一键出画面）。"""
        if not getattr(self, "auto_demo", False):
            if getattr(self, "shot_path", None):
                self.after(1200, self._do_shot)
            return
        self._load_example()
        if self.var_test.get().strip():
            self._start()

    def _do_shot(self) -> None:
        """把窗口自身截图保存（--shot 参数）：给文档/论文插图用，也便于自动化检查界面。"""
        path = getattr(self, "shot_path", None)
        if not path:
            return
        try:
            from PIL import ImageGrab

            self.update_idletasks()
            self.lift()
            self.attributes("-topmost", True)
            self.update()
            time.sleep(0.4)
            x, y = self.winfo_rootx(), self.winfo_rooty()
            w, h = max(self.winfo_width(), 200), max(self.winfo_height(), 200)
            bbox = (x, y, x + w, y + h)
            try:
                # 优先按「窗口整体」抓（含系统标题栏与圆角），这样窗框美化也能进截图；
                # winfo_* 只给客户区，标题栏会被切掉。
                import ctypes

                class _RECT(ctypes.Structure):
                    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

                hwnd = self._hwnd()
                rc = _RECT()
                if hwnd and ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rc)):
                    if (rc.right - rc.left) > 400 and (rc.bottom - rc.top) > 300:
                        bbox = (rc.left, rc.top, rc.right, rc.bottom)
            except Exception:
                pass
            img = ImageGrab.grab(bbox=bbox)
            if img.size[0] < 400 or img.size[1] < 300:      # 句柄异常时兜底：抓客户区
                img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            img.save(path)
            print(f"[shot] 已保存界面截图：{path} ({img.size[0]}x{img.size[1]})", flush=True)
        except Exception:
            traceback.print_exc()
        finally:
            self.attributes("-topmost", False)
            if getattr(self, "shot_then_exit", True):
                self.after(300, self.destroy)

    def report_callback_exception(self, exc, val, tb) -> None:
        """按键回调里抛异常时的统一兜底。

        pythonw 启动没有控制台，异常默认被吞掉，界面表现就是「点了没反应」。
        这里把堆栈写进 gui_error.log 并弹窗，保证任何一次故障都留得下证据。
        """
        text = "".join(traceback.format_exception(exc, val, tb))
        log = CODE_DIR / "gui_error.log"
        try:
            log.write_text(text, encoding="utf-8")
        except Exception:
            pass
        try:
            messagebox.showerror("运行出错", text[-1500:] + f"\n\n详细日志：{log}")
        except Exception:
            pass

    def _bring_to_front(self) -> None:
        """启动时把窗口抬到最前（短暂置顶后恢复），避免被别的窗口压住看不出来。

        演示模式（--demo）下延长置顶时间，保证自动检测出结果的那一刻窗口在最前面。
        """
        try:
            self.lift()
            self.attributes("-topmost", True)
            self.focus_force()
            hold = 6000 if getattr(self, "auto_demo", False) else 1200
            self.after(hold, lambda: self.attributes("-topmost", False))
        except Exception:
            pass

    # ------------------------------------------------------------------ 界面搭建
    def _build_style(self) -> None:
        """内置 clam 主题 + 自定义深色样式（全部取自 THEME 令牌）。

        为什么不用 sv-ttk：实测同一界面在窗口缩放时的单帧重排开销
        sv-ttk 133 ms vs clam 60 ms（sv-ttk 每个控件的样式元素解析更重）。
        两套配色可以做到一致，因此选了快一倍多的这套，把缩放时的卡顿压下来。
        """
        T = self.T
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", font=(FONT, 10), background=T["surface"], foreground=T["text"], borderwidth=0)
        style.configure("TFrame", background=T["surface"])
        style.configure("Card.TLabel", background=T["surface"], foreground=T["text"])
        style.configure("CardSub.TLabel", background=T["surface"], foreground=T["muted"], font=(FONT, 9))
        style.configure("Hint.TLabel", background=T["surface"], foreground=T["hint"], font=(FONT, 8))
        style.configure("Section.TLabel", background=T["surface"], foreground=T["accent"],
                        font=(FONT, 10, "bold"))
        style.configure("Title.TLabel", background=T["header"], foreground="#FFFFFF",
                        font=(FONT, 15, "bold"))
        style.configure("Status.TLabel", background=T["status"], foreground=T["muted"], font=(FONT, 9))
        style.configure("CanvasHint.TLabel", background=T["canvas"], foreground=T["hint"], font=(FONT, 10))

        style.configure("TEntry", fieldbackground=T["surface2"], background=T["surface2"],
                        bordercolor=T["border"], lightcolor=T["border"], darkcolor=T["border"],
                        insertcolor=T["text"], foreground=T["text"], padding=5, relief="flat")
        style.map("TEntry", bordercolor=[("focus", T["accent"])], lightcolor=[("focus", T["accent"])],
                  darkcolor=[("focus", T["accent"])])
        style.configure("TSpinbox", fieldbackground=T["surface2"], background=T["surface2"],
                        bordercolor=T["border"], arrowcolor=T["accent"], foreground=T["text"],
                        padding=4, relief="flat")
        style.map("TSpinbox", bordercolor=[("focus", T["accent"])])
        style.configure("TButton", background=T["surface2"], foreground=T["text"], bordercolor=T["border"],
                        lightcolor=T["surface2"], darkcolor=T["surface2"], padding=(10, 5), relief="flat")
        style.map("TButton", background=[("active", T["border"]), ("pressed", T["border"])],
                  foreground=[("disabled", T["hint"])])
        style.configure("Accent.TButton", background=T["accent"], foreground="#FFFFFF",
                        bordercolor=T["accent"], lightcolor=T["accent"], darkcolor=T["accent"],
                        padding=(10, 6), relief="flat", font=(FONT, 11, "bold"))
        style.map("Accent.TButton", background=[("active", T["accent_hover"]),
                                                ("disabled", T["surface2"])],
                  foreground=[("disabled", T["hint"])])
        style.configure("TCheckbutton", background=T["surface"], foreground=T["text"], focuscolor=T["surface"])
        style.map("TCheckbutton", background=[("active", T["surface"])], foreground=[("active", T["accent"])])
        style.configure("TSeparator", background=T["border"])
        style.configure("TScrollbar", background=T["surface2"], troughcolor=T["surface"],
                        bordercolor=T["surface"], arrowcolor=T["muted"])
        style.map("TScrollbar", background=[("active", T["border"])])
        style.configure("TProgressbar", background=T["accent"], troughcolor=T["surface2"],
                        bordercolor=T["surface2"], lightcolor=T["accent"], darkcolor=T["accent"], thickness=6)

    def _build_header(self) -> None:
        """应用头带：左侧图标 + 标题；系统标题栏已被 DWM 涂成同色，两者拼成一整块顶栏。

        只放最必要的信息：副标题行（深色底上的灰字看不清）已按要求删除，
        窗口控制命令也从被删掉的系统菜单栏搬到了底部常驻动作栏。
        """
        T = self.T
        head = tk.Frame(self, bg=T["header"], height=56)
        head.pack(side="top", fill="x")
        head.pack_propagate(False)

        logo = tk.Canvas(head, width=30, height=30, bg=T["header"], highlightthickness=0)
        logo.pack(side="left", padx=(16, 10), pady=13)
        logo.create_oval(1, 1, 29, 29, fill=T["surface2"], outline=T["accent"])
        for y in (10, 15, 20):
            logo.create_line(7, y, 23, y, fill="#D89A4A", width=3, capstyle="round")
        logo.create_oval(12, 12, 18, 18, fill="#F3EEE6", outline="")
        logo.create_oval(19, 7, 26, 14, outline="#E24A4A", width=2)

        title = ttk.Label(head, text=APP_TITLE, style="Title.TLabel")
        title.pack(side="left")


    def _build_action_bar(self) -> None:
        """常驻动作栏：主按钮与常用命令都放这里，窗口再小也看得见。

        原先主按钮放在左侧面板底部，面板内容一高就被挤出可视区（用户实测截图里只剩
        进度条那条亮带、按钮整个不见了）。放到独立底栏后即与面板高度无关。
        系统菜单栏已删除（深色主题下它由 Windows 绘制、始终是亮色横条），
        菜单里的命令全部搬到这条动作栏 + 快捷键。
        """
        T = self.T
        bar = tk.Frame(self, bg=T["surface"], height=62, highlightthickness=1,
                       highlightbackground=T["border"])
        bar.pack(side="bottom", fill="x")
        bar.pack_propagate(False)
        left = tk.Frame(bar, bg=T["surface"])
        left.pack(side="left", padx=14)
        self.btn_run = ttk.Button(left, text="开始检测", style="Accent.TButton", width=14,
                                  command=self._start)
        self.btn_run.pack(side="left", pady=14)
        self.progress = ttk.Progressbar(left, mode="indeterminate", length=130)
        self.progress.pack(side="left", padx=(10, 0), pady=14)
        ttk.Label(left, text="Ctrl+R 开始检测", style="Hint.TLabel").pack(side="left", padx=(10, 0))

        right = tk.Frame(bar, bg=T["surface"])
        right.pack(side="right", padx=14)
        for text, cmd, width in (
            ("载入示例", self._load_example, 9),
            ("导出 CSV", self._export_csv, 9),
            ("打开结果", self._open_out_dir, 10),
            ("说明", self._show_help, 7),
        ):
            ttk.Button(right, text=text, width=width, command=cmd).pack(side="left", padx=3, pady=14)

    def _build_body(self) -> None:
        T = self.T
        body = tk.Frame(self, bg=T["bg"])
        body.pack(side="top", fill="both", expand=True, padx=14, pady=12)
        left = tk.Frame(body, bg=T["surface"], width=330, highlightthickness=1,
                        highlightbackground=T["border"])
        left.pack(side="left", fill="both")
        right = tk.Frame(body, bg=T["bg"])
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))
        self._build_left(left)
        self._build_right(right)

    def _reset_zoom(self) -> None:
        for key in self._zoom:
            self._zoom[key] = 1.0
            self._pan[key] = [0.0, 0.0]
        for key in self._image_paths:
            self._schedule_render(key, immediate=True)

    @staticmethod
    def _hover(btn: tk.Button, color: str) -> None:
        """鼠标悬停变色（tk.Button 不被 ttk 主题管，需要手动做 hover）。"""
        try:
            if str(btn["state"]) != "disabled":
                btn.configure(bg=color)
        except Exception:
            pass

    def _build_left(self, parent: tk.Frame) -> None:
        """左侧控制面板：放入可滚动容器。

        窗口变矮时面板内容会超出可视区（原先主按钮就在最底部，被挤出后完全看不见），
        改成滚动后参数永远够得着；主按钮已移到常驻动作栏，不再依赖面板高度。
        """
        T = self.T
        canvas = tk.Canvas(parent, bg=T["surface"], highlightthickness=0, width=300)
        vbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg=T["surface"])
        window = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=vbar.set)
        vbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))

        def _wheel(event):
            canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
            return "break"

        canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", _wheel))
        canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))

        pad = dict(padx=16)
        # 全部塞进同一张 grid，不再为每行套容器 Frame：实测嵌套会把 ttk 控件的重排开销放大
        # 2–4 倍（60 个 ttk.Label 平铺 15ms、嵌套 6 层 59ms），容器本身也不便宜。
        inner.columnconfigure(0, weight=1)

        def _sec(text: str, row: int) -> None:
            ttk.Label(inner, text=text, style="Section.TLabel").grid(
                row=row, column=0, sticky="w", padx=16, pady=(16, 2))

        _sec("① 图像", 0)
        ttk.Label(inner, text="参考图＝同一区域的无缺陷标准板；待检图＝要检测的那块板",
                  style="Hint.TLabel", wraplength=280, justify="left").grid(
            row=1, column=0, sticky="w", padx=16)

        r = 2
        for key, label, hint in (
            ("ref", "参考图", "无缺陷标准板"),
            ("test", "待检图", "待检测图像"),
            ("gt", "真值标注（可选）", "有它才算准确率 P/R/F1"),
        ):
            var = {"ref": self.var_ref, "test": self.var_test, "gt": self.var_gt}[key]
            ttk.Label(inner, text=f"{label} · {hint}", style="CardSub.TLabel").grid(
                row=r, column=0, sticky="w", padx=16, pady=(9, 2))
            holder = tk.Frame(inner, bg=T["surface"])
            holder.grid(row=r + 1, column=0, sticky="ew", padx=16)
            ttk.Entry(holder, textvariable=var).pack(side="left", fill="x", expand=True)
            ttk.Button(holder, text="浏览", width=6,
                       command=lambda k=key: self._pick(k)).pack(side="left", padx=(6, 0))
            r += 2

        ttk.Button(inner, text="载入示例（真实 PCB 照片）",
                   command=self._load_example).grid(row=r, column=0, sticky="ew", padx=16, pady=(14, 0))
        ttk.Separator(inner).grid(row=r + 1, column=0, sticky="ew", padx=16, pady=16)

        _sec("② 检测参数", r + 2)
        r += 3
        for key, label, lo, hi, tip in PARAM_SPECS:
            cfg = default_config()
            section, name = key.split(".")
            var = tk.StringVar(value=str(getattr(cfg, section).__dict__[name]))
            self.param_vars[key] = var
            line = tk.Frame(inner, bg=T["surface"])
            line.grid(row=r, column=0, sticky="ew", padx=16, pady=(0, 9))
            ttk.Label(line, text=f"{label}\n{tip}", style="CardSub.TLabel", wraplength=196,
                      justify="left").pack(side="left", anchor="w")
            ttk.Spinbox(line, from_=lo, to=hi, increment=1, textvariable=var,
                        width=7).pack(side="right", anchor="n")
            r += 1

        ttk.Checkbutton(inner, text="保存中间过程图（配准/掩膜，论文插图用）",
                        variable=self.var_save_debug).grid(row=r, column=0, sticky="w",
                                                           padx=16, pady=(4, 0))
        ttk.Button(inner, text="恢复默认参数", command=self._reset_params).grid(
            row=r + 1, column=0, sticky="w", padx=16, pady=(10, 16))

    def _build_right(self, parent: tk.Frame) -> None:
        images = tk.Frame(parent, bg=BG)
        images.pack(side="top", fill="both", expand=True)
        self.canvases: Dict[str, tk.Canvas] = {}
        for col, (key, caption, hint) in enumerate((
            ("result", "检测结果", "缺陷标注：类别 + 编号"),
            ("diff", "差分图", "两图逐像素差异"),
        )):
            card = tk.Frame(images, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
            card.pack(side="left", fill="both", expand=True, padx=(0, 12) if col == 0 else 0)
            bar = tk.Frame(card, bg=PANEL)
            bar.pack(fill="x", padx=12, pady=(10, 8))
            tk.Label(bar, text=caption, bg=PANEL, fg=ACCENT, font=(FONT, 10, "bold")).pack(side="left")
            tk.Label(bar, text=hint, bg=PANEL, fg=HINT, font=(FONT, 8)).pack(side="left", padx=(8, 0))
            canvas = tk.Canvas(card, bg=self.T["canvas"], highlightthickness=0)
            canvas.pack(fill="both", expand=True, padx=12, pady=(0, 12))
            canvas.bind("<Configure>", lambda e, k=key: self._schedule_render(k))
            canvas.bind("<MouseWheel>", lambda e, k=key: self._on_wheel(k, e))
            # 图像拖动（平移）：缩放后图会比画布大，只有滚轮缩放会看不到边缘
            canvas.bind("<ButtonPress-1>", lambda e, k=key: self._on_drag_start(k, e))
            canvas.bind("<B1-Motion>", lambda e, k=key: self._on_drag_move(k, e))
            canvas.bind("<ButtonRelease-1>", lambda e, k=key: self._on_drag_end(k, e))
            self.canvases[key] = canvas

        table = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
        table.pack(side="bottom", fill="x", pady=(12, 0))
        head = tk.Frame(table, bg=PANEL)
        head.pack(fill="x", padx=12, pady=(10, 8))
        tk.Label(head, text="缺陷清单", bg=PANEL, fg=ACCENT, font=(FONT, 10, "bold")).pack(side="left")
        self.lbl_count = tk.Label(head, text="共 0 项", bg=PANEL, fg=HINT, font=(FONT, 8))
        self.lbl_count.pack(side="left", padx=(8, 0))
        ttk.Button(head, text="导出 CSV", width=10, command=self._export_csv).pack(side="right")
        ttk.Button(head, text="打开结果目录", width=13, command=self._open_out_dir).pack(side="right", padx=(0, 6))

        # 表格用 Canvas 自绘，不用 ttk.Treeview：实测缩放时单帧重排开销
        # Treeview 8列×5行 = 90.5 ms，而同样内容的 Canvas 自绘只要 7.5 ms（快 12 倍）。
        # 表格本身是只读展示，不需要排序/选中，Canvas 完全够用。
        self.table = tk.Canvas(table, bg=PANEL, highlightthickness=0, height=236)
        self.table.pack(fill="x", padx=12, pady=(0, 12))
        self.table.bind("<Configure>", lambda _e: self._draw_table())
        self.table.bind("<MouseWheel>", self._scroll_table)

    # 表格列定义：(标题, 宽度占比, 对齐)
    _TABLE_COLS = (("#", 0.05, "w"), ("类别", 0.11, "w"), ("位置 x,y", 0.13, "w"),
                   ("尺寸 w×h", 0.12, "w"), ("面积", 0.08, "e"), ("圆形度", 0.09, "e"),
                   ("差分强度比", 0.11, "e"), ("命中规则", 0.31, "w"))

    def _draw_table(self) -> None:
        """把缺陷清单画到 Canvas 上（只画可见行，行数再多也只按视口高度画）。"""
        T = self.T
        cv = self.table
        cv.delete("all")
        w = max(cv.winfo_width(), 240)
        h = max(cv.winfo_height(), 60)
        head_h, row_h = 30, 28
        cv.create_rectangle(0, 0, w, head_h, fill=T["surface2"], outline="")
        x = 8
        for name, frac, _a in self._TABLE_COLS:
            cw = (w - 16) * frac
            cv.create_text(x, head_h / 2, text=name, anchor="w", fill=T["accent"],
                           font=(FONT, 9, "bold"))
            x += cw
        visible = max(0, int((h - head_h - 18) // row_h))
        rows = self._rows[self._row_offset:self._row_offset + visible]
        for i, row in enumerate(rows):
            y = head_h + i * row_h
            if i % 2:
                cv.create_rectangle(0, y, w, y + row_h, fill=T["zebra"], outline="")
            x = 8
            for idx, (name, frac, align) in enumerate(self._TABLE_COLS):
                cw = (w - 16) * frac
                val = row["cells"][idx]
                color = T["text"] if idx else T["muted"]
                if idx == 1:                       # 类别列用该类别颜色 + 色点
                    color = row["color"]
                tx = x if align == "w" else x + cw - 6
                cv.create_text(tx, y + row_h / 2, text=val, anchor=align, fill=color,
                               font=(FONT, 9))
                x += cw
        if not self._rows:
            cv.create_text(w / 2, head_h + 26, text="尚未检测：结果会列在这里",
                           fill=T["hint"], font=(FONT, 9))
        elif len(self._rows) > visible:
            cv.create_text(w - 8, h - 6, text=f"共 {len(self._rows)} 行 · 滚轮查看更多",
                           anchor="se", fill=T["hint"], font=(FONT, 8))

    def _scroll_table(self, event) -> str:
        visible = max(1, int((self.table.winfo_height() - 48) // 28))
        step = -1 if getattr(event, "delta", 0) > 0 else 1
        self._row_offset = max(0, min(max(0, len(self._rows) - visible), self._row_offset + step))
        self._draw_table()
        return "break"

    def _build_status(self) -> None:
        T = self.T
        bar = tk.Frame(self, bg=T["status"], height=34)
        bar.pack(side="bottom", fill="x")
        bar.pack_propagate(False)
        ttk.Label(bar, textvariable=self.var_metric, style="Status.TLabel").pack(side="right", padx=16)
        tk.Frame(bar, bg=T["sep"], width=1, height=18).pack(side="right", pady=8)
        ttk.Label(bar, textvariable=self.var_reg, style="Status.TLabel").pack(side="right", padx=16)
        tk.Frame(bar, bg=T["sep"], width=1, height=18).pack(side="right", pady=8)
        ttk.Label(bar, textvariable=self.var_status, style="Status.TLabel").pack(side="left", padx=16)

    # ------------------------------------------------------------------ 交互逻辑
    def _pick(self, kind: str) -> None:
        title = {"ref": "选择参考图（无缺陷标准板）", "test": "选择待检图", "gt": "选择真值标注 JSON"}[kind]
        types = [("图像", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("所有文件", "*.*")]
        if kind == "gt":
            types = [("标注 JSON", "*.json"), ("所有文件", "*.*")]
        path = filedialog.askopenfilename(title=title, filetypes=types)
        if not path:
            return
        {"ref": self.var_ref, "test": self.var_test, "gt": self.var_gt}[kind].set(path)
        if kind == "test":
            stem = Path(path).stem
            converted, synthetic = _dataset_dirs()
            for base in (synthetic, converted):            # 优先合成样本，其次 DeepPCB 测试集
                if base is None or self.var_gt.get():
                    continue
                guess = base / "annotations" / f"{stem}.json"
                if guess.exists():
                    self.var_gt.set(str(guess))
        if kind in ("ref", "test") and path.lower().endswith("_test.png") and not self.var_ref.get():
            ref_guess = Path(path).with_name(Path(path).name.replace("test_", "ref_"))
            if ref_guess.exists():
                self.var_ref.set(str(ref_guess))

    def _reset_params(self) -> None:
        cfg = default_config()
        for key, var in self.param_vars.items():
            section, name = key.split(".")
            var.set(str(getattr(cfg, section).__dict__[name]))
        self.var_save_debug.set(False)

    def _build_cfg(self):
        cfg = default_config()
        overrides: Dict[str, str] = {}
        for key, var in self.param_vars.items():
            raw = var.get().strip()
            if raw:
                overrides[key] = raw
        cfg.override(**overrides)
        cfg.save_debug = bool(self.var_save_debug.get())
        return cfg

    def _start(self) -> None:
        if self.busy:
            return
        ref, test = self.var_ref.get().strip(), self.var_test.get().strip()
        if not ref or not test:
            messagebox.showwarning("缺少输入", "请先选择「参考图」和「待检图」。\n也可以用菜单「数据 → 载入 DeepPCB 示例」直接试。")
            return
        if not Path(ref).exists() or not Path(test).exists():
            messagebox.showerror("文件不存在", f"找不到文件：\n{ref}\n{test}")
            return
        gt = self.var_gt.get().strip() or None
        # 注意：Tkinter 控件（StringVar 等）只能在主线程读取。若在 worker 线程里读，
        # 会抛 "RuntimeError: main thread is not in main loop"。因此这里先在主线程把
        # 参数快照成 Config 对象，再交给后台线程只做纯计算。
        try:
            cfg = self._build_cfg()
        except Exception:
            messagebox.showerror("参数错误", traceback.format_exc()[-1200:])
            return
        self.busy = True
        self.btn_run.configure(state="disabled", text="正在检测…")
        self.progress.start(12)
        self.var_status.set("正在检测：配准 → 差分 → 形态学 → 分类 …")
        self.var_reg.set("配准：—")
        self.var_metric.set("指标：—")
        threading.Thread(target=self._worker, args=(ref, test, gt, cfg), daemon=True).start()
        self.after(100, self._poll)

    def _worker(self, ref: str, test: str, gt: Optional[str], cfg) -> None:
        try:
            tag = Path(test).stem
            started = time.time()
            res = run_pair(ref, test, self.out_dir, cfg=cfg, gt_path=gt, tag=tag, save=True)
            res["elapsed"] = time.time() - started
            self.queue.put(("ok", res))
        except Exception:
            self.queue.put(("err", traceback.format_exc()))

    def _poll(self) -> None:
        try:
            kind, payload = self.queue.get_nowait()
        except queue.Empty:
            if self.busy:
                self.after(120, self._poll)
            return
        self.busy = False
        self.btn_run.configure(state="normal", text="开始检测")
        self.progress.stop()
        if kind == "err":
            self.var_status.set("检测失败，详见弹窗")
            messagebox.showerror("检测失败", str(payload)[-2000:])
            return
        self.last = payload
        self._render_result(payload)

    def _render_result(self, res: Dict[str, Any]) -> None:
        paths = res.get("paths", {})
        if paths.get("result"):
            self._image_paths["result"] = paths["result"]
        if paths.get("diff"):
            self._image_paths["diff"] = paths["diff"]
        # 换了新结果：平移复位，避免沿用上一幅图的拖动位置
        for key in ("result", "diff"):
            self._pan[key] = [0.0, 0.0]
        self._schedule_render("result", immediate=True)
        self._schedule_render("diff", immediate=True)
        self._fill_table(res.get("defects", []))
        reg = res.get("registration", {})
        self.var_reg.set(f"配准：{reg.get('method', '—')} | NCC {reg.get('ncc_before', 0):.4f} → {reg.get('ncc_after', 0):.4f}")
        counts = res.get("counts", {})
        # 结果目录改用「相对程序目录」显示：状态栏现在要同时放两套口径，绝对路径太占宽度
        # （1440 宽窗口下会被挤掉），而「打开结果目录」按钮点开的就是这个目录，不丢信息。
        shown_dir = self.out_dir
        try:
            shown_dir = self.out_dir.relative_to(CODE_DIR)
        except ValueError:
            pass
        self.var_status.set(
            f"完成：候选 {counts.get('candidate_components', 0)} → 合并 {counts.get('merged', 0)} → "
            f"缺陷 {counts.get('final', 0)} 个 | 耗时 {res.get('elapsed', 0):.2f}s | 结果目录 {shown_dir}")
        # 两套口径都给，且定位口径在前（答辩演示友好）：
        #   定位 = 检测框中心落入真值框、不看类别 —— 回答「位置找到了没有」；
        #   严格 = IoU>=阈值且类别一致（DeepPCB 官方口径）—— 回答「连类别都对没有」。
        # 为什么必须两套都显示：DeepPCB 的真值框比实际铜变化大得多（线性约 3 倍）、类别口径
        # 也与差分法不同（README 8.2 有实测解释）。只显示严格口径时，同一份定位正确的结果
        # 会是 P=0.000 R=0.000 F1=0.000，现场看起来像算法完全没工作。
        metrics = res.get("metrics")
        metrics_loc = res.get("metrics_loc")
        if metrics or metrics_loc:
            parts = []
            if metrics_loc:
                parts.append(f"定位 P={metrics_loc['precision']:.3f} R={metrics_loc['recall']:.3f} "
                             f"F1={metrics_loc['f1']:.3f}")
            if metrics:
                parts.append(f"严格 P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
                             f"F1={metrics['f1']:.3f}")
            self.var_metric.set("指标：" + " | ".join(parts))
        else:
            self.var_metric.set("指标：无真值标注，未评估（可在「真值标注」里选 JSON）")
        if getattr(self, "shot_path", None):
            self.after(1000, self._do_shot)

    def _fill_table(self, defects: List[Dict[str, Any]]) -> None:
        """把缺陷清单转成行数据并重绘（Canvas 表格）。"""
        try:
            self.lbl_count.configure(text=f"共 {len(defects)} 项")
        except Exception:
            pass
        self._rows = []
        for d in defects:
            cls = str(d.get("type", "未分类"))
            self._rows.append({
                "color": CLASS_COLORS.get(cls, self.T["text"]),
                "cells": (str(d.get("id", "")), f"● {cls}", f"{d.get('x')},{d.get('y')}",
                          f"{d.get('w')}×{d.get('h')}", str(d.get("area", "")),
                          f"{d.get('circularity', 0):.3f}", f"{d.get('contrast_ratio', 0):.3f}",
                          str(d.get("rule", ""))),
            })
        self._row_offset = 0
        self._draw_table()

    # ------------------------------------------------------------------ 显示
    def _schedule_render(self, key: str, immediate: bool = False) -> None:
        """重绘节流：窗口缩放时 <Configure> 会以毫秒级频率连发，必须合并成一次。

        延迟取 150ms 是为了「拖动/缩放停下后再画」；每来一个事件就取消上一个定时器，
        因此连续拖动期间一次都不会画，松手后只画最后那一次。
        """
        if key in self._resize_job:
            try:
                self.after_cancel(self._resize_job[key])
            except Exception:
                pass
        # 缩放期间先把图像从画布上隐藏：大图每帧重绘纯属浪费，停手后再画回来
        item = self._photo_items.get(key)
        if item is not None:
            try:
                self.canvases[key].itemconfigure(item, state="hidden")
            except Exception:
                pass
        delay = 1 if immediate else 150
        self._resize_job[key] = self.after(delay, lambda: self._render_canvas(key))

    def _load_source(self, path: str):
        """按「路径 + 修改时间」缓存解码后的原图，避免每次重绘都重新解码 PNG。"""
        try:
            mtime = Path(path).stat().st_mtime
        except OSError:
            mtime = 0.0
        hit = self._img_cache.get(path)
        if hit is not None and hit[0] == mtime:
            return hit[1]
        img = Image.open(path).convert("RGB")
        self._img_cache[path] = (mtime, img)
        if len(self._img_cache) > 24:            # 简单起见：缓存过大就整体清一次
            self._img_cache.clear()
            self._img_cache[path] = (mtime, img)
        return img

    def _render_canvas(self, key: str) -> None:
        path = self._image_paths.get(key)
        canvas = self.canvases[key]
        canvas.delete("all")
        cx, cy = canvas.winfo_width() // 2 or 120, canvas.winfo_height() // 2 or 80
        if not path or not Path(path).exists():
            self._render_cache.pop(key, None)
            canvas.create_text(cx, cy - 12, text="等待检测结果", fill=MUTED, font=(FONT, 11))
            canvas.create_text(cx, cy + 14, text="选择两张图后点「开始检测」，或先「载入示例」",
                               fill=HINT, font=(FONT, 9))
            return
        w = max(canvas.winfo_width() - 6, 60)
        h = max(canvas.winfo_height() - 6, 60)
        zoom = max(0.3, min(4.0, self._zoom.get(key, 1.0)))

        # 尺寸/图片/缩放都没变时直接复用上一张 PhotoImage（挪动窗口时几乎零开销）
        cache = self._render_cache.get(key)
        stamp = (path, w, h, zoom)
        if cache is not None and cache[0] == stamp:
            photo = cache[1]
        else:
            src = self._load_source(path)
            scale = min(w / src.width, h / src.height) * zoom   # 先适配画布，再乘缩放倍率
            size = (max(1, int(src.width * scale)), max(1, int(src.height * scale)))
            # BILINEAR：界面显示足够，且比 LANCZOS 快数倍；落盘的结果图仍是原始质量
            img = src.resize(size, Image.BILINEAR)
            photo = ImageTk.PhotoImage(img)
            self._render_cache[key] = (stamp, photo)
        self._photos[key] = photo
        pan = self._pan.setdefault(key, [0.0, 0.0])
        self._clamp_pan(key)              # 缩放后图片尺寸变了，平移量要重新夹紧
        self._photo_items[key] = canvas.create_image(
            cx + pan[0], cy + pan[1], image=photo, anchor="center")
        if zoom != 1.0 or pan[0] or pan[1]:
            canvas.create_text(10, 10, anchor="nw",
                               text=f"缩放 {zoom:.0%}（滚轮缩放，按住左键拖动）",
                               fill=MUTED, font=(FONT, 8))

    # ------------------------------------------------------------------ 菜单动作
    def _load_example(self) -> None:
        demo = _real_photo_demo()
        if demo is not None:
            ref, test = demo
            self.var_ref.set(str(ref))
            self.var_test.set(str(test))
            self.var_gt.set("")
            self.var_status.set(
                "已载入示例：真实 PCB 照片（干净参考板 + 真实待检板），点底栏「开始检测」。")
            return
        converted, synthetic = _dataset_dirs()
        base = converted or synthetic
        if base is None:
            messagebox.showinfo("找不到数据集",
                                "没有找到 PCB 缺陷图数据集。\n\n"
                                "默认位置：工作区\\数据集\\DeepPCB测试集\\（内含 reference/test/annotations）\n"
                                "也可用环境变量 PCB_DATASET_DIR 指定，或点底栏「载入示例」旁边的生成合成样本。")
            return
        pairs = sorted((base / "test").glob("*_test.png")) or sorted((base / "test").glob("*.png"))
        if not pairs:
            messagebox.showinfo("数据集是空的", f"{base}\\test 下没有图像。")
            return
        test = pairs[0]
        stem = test.stem
        ref = base / "reference" / test.name.replace("test_", "ref_")
        gt = base / "annotations" / f"{stem}.json"
        self.var_ref.set(str(ref) if ref.exists() else "")
        self.var_test.set(str(test))
        self.var_gt.set(str(gt) if gt.exists() else "")
        self.var_status.set(f"已载入数据集示例（{base.name} / {stem}），点底栏「开始检测」。")

    def _gen_samples(self) -> None:
        try:
            generate_samples(paths.synthetic_dir(), verbose=False)
        except Exception:
            messagebox.showerror("生成失败", traceback.format_exc()[-1200:])
            return
        base = paths.synthetic_dir()
        ref = base / "reference" / "ref_01.png"
        test = base / "test" / "test_01.png"
        gt = base / "annotations" / "test_01.json"
        self.var_ref.set(str(ref))
        self.var_test.set(str(test))
        self.var_gt.set(str(gt) if gt.exists() else "")
        self.var_status.set("已生成合成样本并载入第 1 对（自带真值），点底栏「开始检测」。")

    def _export_csv(self) -> None:
        src = (self.last or {}).get("paths", {}).get("defects_csv")
        if not src or not Path(src).exists():
            messagebox.showinfo("暂无结果", "先运行一次检测，再导出缺陷清单。")
            return
        dest = filedialog.asksaveasfilename(title="导出缺陷清单", defaultextension=".csv",
                                            initialfile=Path(src).name, filetypes=[("CSV", "*.csv")])
        if not dest:
            return
        Path(dest).write_bytes(Path(src).read_bytes())
        self.var_status.set(f"缺陷清单已导出：{dest}")

    def _open_out_dir(self) -> None:
        self._open_path(self.out_dir)

    def _open_path(self, path: Path) -> None:
        try:
            os.startfile(str(path))  # type: ignore[attr-defined]
        except Exception:
            messagebox.showinfo("打开失败", f"请手动打开：{path}")

    def _show_help(self) -> None:
        messagebox.showinfo("使用说明", (
            "1) 选「参考图」（同一块板、同区域、无缺陷的标准板）与「待检图」；\n"
            "2) 有标注的话再选「真值标注」（JSON），底部状态栏会同时给出两套指标：\n"
            "   定位口径 = 检测框中心落入真值框、不看类别（演示看这个，答「位置找到没有」）；\n"
            "   严格口径 = IoU 达阈值且类别一致（DeepPCB 官方口径，答「类别对不对」）；\n"
            "3) 点底栏「开始检测」，右侧显示标注结果图与差分图，下表列出每个缺陷；\n"
            "4) 参数含义见左侧提示；一次只改一个便于对比（论文参数实验法）；\n"
            "5) 「导出 CSV」可把缺陷清单（20 列特征）存到任意位置；\n"
            "6) 实拍照片（彩色/灰度）会自动识别：每张图自适应导体阈值、排除板外背景，\n"
            "   并过滤纹理/光照造成的低对比伪缺陷；二值化数据集（如 DeepPCB）仍走原参数。\n\n"
            "快捷键：Ctrl+O 参考图 / Ctrl+T 待检图 / Ctrl+G 标注 / Ctrl+R 开始检测 /\n"
            "Ctrl+S 导出 / Ctrl+L 载入示例 / F1 本说明；图像画布可用滚轮缩放、按住左键拖动查看局部。\n\n"
            "命令行等价用法见 README.md 与 快速上手.md。"
        ))

    def _show_about(self) -> None:
        messagebox.showinfo("关于", (
            f"{APP_TITLE}\n\n"
            "技术路线：标准参考图 → 图像配准 → 差分图像 → 阈值分割 → 形态学处理 →\n"
            "连通域分析 → 缺陷分类 → 可视化与评估\n"
            "实现：Python + OpenCV + Tkinter，纯图像处理，不依赖 GPU 训练\n\n"
            "PCB 缺陷检测系统"
        ))


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="PCB 缺陷检测系统 —— 图形界面")
    ap.add_argument("--demo", action="store_true",
                    help="启动后自动载入示例数据并立即检测（答辩现场一键出画面）")
    ap.add_argument("--shot", metavar="PNG",
                    help="渲染完成后把界面截图保存到该路径并退出（论文插图/自动化检查用）")
    args = ap.parse_args(argv)
    _set_dpi_aware()
    try:
        app = App(auto_demo=args.demo)
        app.shot_path = args.shot
        app.mainloop()
    except Exception:
        text = traceback.format_exc()
        log = CODE_DIR / "gui_error.log"
        try:
            log.write_text(text, encoding="utf-8")
        except Exception:
            pass
        # 用 pythonw 启动时没有控制台，崩溃会表现为「双击了没反应」——
        # 因此这里必须弹出来，并把日志落盘。
        try:
            from tkinter import Tk
            from tkinter import messagebox as mb

            root = Tk()
            root.withdraw()
            mb.showerror("启动失败", text[-1500:] + f"\n\n详细日志：{log}")
            root.destroy()
        except Exception:
            pass
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())