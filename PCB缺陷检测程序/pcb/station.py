# -*- coding: utf-8 -*-
"""产线无人值守工位控制器。

设计目标：**人调试一次，之后长期自动运行**。算法（``pcb/pipeline.py`` 等）负责"检得准"，
本模块负责"在产线上不出事"——进料、判决、记录、自愈、漂移监控、配方锁定六件事，
见 ``流水线模式.md``。

只调用算法，不修改算法：换检测算法时这一层可以原样复用。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import Config, default_config
from .io_utils import load_json, save_json
from .pipeline import run_pair

# 判决（四态：两态会把"系统问题"记成"产品合格"，产线最忌）
VERDICT_OK = "OK"           # 合格放行
VERDICT_NG = "NG"           # 判为不良
VERDICT_REVIEW = "REVIEW"   # 判不了（缺参考图/图损坏），待人工复判 —— 失败安全，不放行
VERDICT_ERROR = "ERROR"     # 软件异常

STATE_IDLE = "IDLE"
STATE_RUNNING = "RUNNING"
STATE_PAUSED = "PAUSED"


@dataclass
class LineConfig:
    """产线行为配置（与检测参数分开：这些是"怎么用"，不是"怎么检"）。"""

    name: str = "line-01"
    watch_dir: str = ""                 # 进料目录（相机/上位机落图）
    reference_dir: str = ""             # 金标准板目录（标定一次，长期使用）
    ref_pattern: str = "{board}_ref.png"  # 逐板模板命名；空字符串=只用金标准板
    test_pattern: str = "*.png"         # 进料图匹配
    out_dir: str = "data/line"
    ng_defects: int = 1                 # 缺陷数 >= 此值判 NG
    settle_seconds: float = 0.8         # 文件稳定判定（防读到半张图）
    poll_interval: float = 0.5
    window: int = 50                    # 滑动统计窗口（板数）
    ncc_warn: float = 0.95              # 配准 NCC 告警线（低于则怀疑相机/照明漂移）
    ng_rate_warn: float = 0.6           # NG 率告警线
    error_streak_pause: int = 5         # 连续异常/待复判达到此值 → 暂停并告警
    disk_free_min_gb: float = 2.0       # 磁盘余量下限
    keep_days: int = 14                 # 结果保留天数（磁盘紧张时按此清理）
    save_images: bool = True
    review_on_uncertain: bool = True    # 失败安全：判不了就挡下（False=放行，不推荐）


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Station:
    """一个产线工位：轮询进料 → 检测 → 判决 → 记录 → 自愈 → 告警。"""

    def __init__(self, cfg: LineConfig, params: Optional[Config] = None, verbose: bool = True):
        self.cfg = cfg
        self.params = params or default_config()
        self.verbose = verbose
        self.watch = Path(cfg.watch_dir) if cfg.watch_dir else Path(".")
        self.ref_dir = Path(cfg.reference_dir) if cfg.reference_dir else None
        self.out = Path(cfg.out_dir)
        self.state = STATE_IDLE
        self.seq = 0
        self.processed: set = set()
        self.error_streak = 0
        self.alarms: List[str] = []
        self.records: List[Dict[str, Any]] = []
        self._seen: Dict[str, Tuple[int, float, float]] = {}   # path -> (size, mtime, 首次见到的时间)
        self.recipe: Dict[str, Any] = {}
        self._recipe_sig: Tuple = ()
        self.tampered = False

    # ------------------------------------------------------------------ 准备
    @property
    def recipe_path(self) -> Path:
        return self.out / "recipe.json"

    @property
    def log_path(self) -> Path:
        return self.out / "boards.jsonl"

    @property
    def status_path(self) -> Path:
        return self.out / "station_status.json"

    def prepare(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        self._restore_processed()
        self._ensure_recipe()

    def _restore_processed(self) -> None:
        """从 boards.jsonl 恢复"已处理的板号"：进程崩溃/重启后不重复质检。"""
        if not self.log_path.exists():
            return
        for line in self.log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("board"):
                self.processed.add(str(rec["board"]))
            self.records.append(rec)
        self.seq = len(self.records)

    def _params_hash(self, params: Dict[str, Any]) -> str:
        """参数指纹：配方里存一份，之后任何外部改动都能被发现（不只在运行中）。"""
        blob = json.dumps(params, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def _ensure_recipe(self) -> None:
        if not self.recipe_path.exists():
            self.write_recipe(locked=False, note="首次自动生成（未标定）")
        self.recipe = load_json(self.recipe_path)
        self._recipe_sig = self._signature()
        # 参数指纹校验：配方里的 params 被改过但指纹没更新 → 认定为被篡改
        recorded = self.recipe.get("params_hash")
        actual = self._params_hash(self.recipe.get("params", {}))
        self.tampered = bool(recorded) and recorded != actual

    def _signature(self) -> Tuple:
        try:
            st = self.recipe_path.stat()
            return (st.st_mtime, st.st_size)
        except OSError:
            return (0, 0)

    def write_recipe(self, locked: Optional[bool] = None, note: str = "") -> Dict[str, Any]:
        """写配方：检测参数 + 判决阈值 + 基线 + 版本 + 锁定标志 + 修改历史。"""
        old = self.recipe if isinstance(getattr(self, "recipe", None), dict) else {}
        history = list(old.get("history", []))
        history.append({"time": _now(), "note": note, "locked": locked if locked is not None else
                        old.get("locked", False)})
        recipe = {
            "version": int(old.get("version", 0)) + 1,
            "created": old.get("created") or _now(),
            "updated": _now(),
            "locked": bool(locked if locked is not None else old.get("locked", False)),
            "note": note,
            "line": asdict(self.cfg),
            "params": self.params.to_dict(),
            "params_hash": self._params_hash(self.params.to_dict()),
            "baseline": old.get("baseline", {}),
            "history": history[-50:],
        }
        save_json(self.recipe_path, recipe)
        self.recipe = recipe
        self._recipe_sig = self._signature()
        return recipe

    def recipe_changed(self) -> bool:
        """运行时配方是否被外部改动（防止"谁偷偷改了参数导致漏检"）。"""
        return self._signature() != self._recipe_sig and self.recipe_path.exists()

    def set_baseline(self, ncc: Optional[float], defects: float) -> None:
        """标定基线：记下"系统健康时"的 NCC 与平均缺陷数，供漂移比对。"""
        self.write_recipe(note="标定基线", locked=self.recipe.get("locked", False))
        self.recipe["baseline"] = {"time": _now(), "ncc": ncc, "mean_defects": defects}
        save_json(self.recipe_path, self.recipe)
        self._recipe_sig = self._signature()

    # ------------------------------------------------------------------ 自检
    def self_check(self) -> List[Tuple[str, bool, str]]:
        """上线前自检：目录/参考图/输出/磁盘/配方/流水线冒烟，全 PASS 才允许开线。"""
        checks: List[Tuple[str, bool, str]] = []

        checks.append(("进料目录存在且可读", self.watch.is_dir(), str(self.watch)))
        n_feed = len(list(self.watch.glob(self.cfg.test_pattern))) if self.watch.is_dir() else 0
        checks.append(("进料目录里有图", n_feed > 0, f"{n_feed} 个文件匹配 {self.cfg.test_pattern}"))

        golden = self._golden_ref()
        per_board = bool(self.cfg.ref_pattern and "{" in self.cfg.ref_pattern)
        ref_ok = bool(golden) or per_board
        checks.append(("参考图可用",
                       ref_ok,
                       f"金标准板 {golden}" if golden else
                       (f"逐板模板模式（{self.cfg.ref_pattern}）" if per_board else "未配置 --ref-dir")))

        try:
            self.out.mkdir(parents=True, exist_ok=True)
            probe = self.out / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            writable = True
        except Exception as exc:                      # noqa: BLE001
            writable = False
            exc_note = str(exc)
        checks.append(("输出目录可写", writable, str(self.out) if writable else exc_note))  # type: ignore[possibly-undefined]

        free = self.disk_free_gb()
        checks.append(("磁盘余量充足", free >= self.cfg.disk_free_min_gb,
                       f"{free:.1f} GB 可用（下限 {self.cfg.disk_free_min_gb} GB）"))

        checks.append(("配方已存在", self.recipe_path.exists(),
                       f"版本 {self.recipe.get('version', '?')}，"
                       f"{'已锁定' if self.recipe.get('locked') else '未锁定'}"))

        tol = getattr(self.params.extract, "edge_tolerance_px", 0)
        checks.append(("参数在推荐范围内", tol <= 2,
                       f"配准容差门 edge_tolerance_px={tol}（参数实验结论：>2 会显著掉召回）"))

        # 流水线冒烟：拿一块真实板跑一遍，确认算法链路通
        pair = self._first_pair()
        if pair:
            try:
                t0 = time.time()
                run_pair(pair[1], pair[2], self.out / "_selfcheck", cfg=self.params,
                         tag="_selfcheck", save=False, save_images=False)
                dt = time.time() - t0
                checks.append(("流水线冒烟通过", dt < 10.0, f"耗时 {dt:.2f}s（节拍参考）"))
            except Exception as exc:                  # noqa: BLE001
                checks.append(("流水线冒烟通过", False, f"{type(exc).__name__}: {exc}"))
        else:
            checks.append(("流水线冒烟通过", False, "没有可用的图对可试跑"))
        return checks

    def _golden_ref(self) -> Optional[Path]:
        if not self.ref_dir or not self.ref_dir.is_dir():
            return None
        for pat in ("*_ref*.png", "*ref*.png", "*.png", "*.jpg", "*.bmp"):
            hits = sorted(self.ref_dir.glob(pat))
            if hits:
                return hits[0]
        return None

    def _first_pair(self) -> Optional[Tuple[str, Path, Path]]:
        for test in sorted(self.watch.glob(self.cfg.test_pattern)):
            if test.name.endswith("_ref.png"):
                continue
            board = self.board_of(test)
            ref = self.reference_for(board, test)
            if ref:
                return board, test, ref
        return None

    # ------------------------------------------------------------------ 进料
    def board_of(self, test: Path) -> str:
        """从文件名取板号：去掉 _test / _test.png 之类的后缀。"""
        stem = test.stem
        for suffix in ("_test", "-test", "_TEST"):
            if stem.endswith(suffix):
                return stem[: -len(suffix)]
        return stem

    def reference_for(self, board: str, test: Path) -> Optional[Path]:
        """参考图解析：逐板模板 → 同目录同名 ref → 金标准板。"""
        if self.cfg.ref_pattern and "{" in self.cfg.ref_pattern:
            cand = test.with_name(self.cfg.ref_pattern.format(board=board))
            if cand.exists():
                return cand
        golden = self._golden_ref()
        if golden:
            return golden
        if self.ref_dir:                               # 金标准目录里按板号找
            cand = self.ref_dir / f"{board}_ref.png"
            if cand.exists():
                return cand
        return None

    def _ready(self, path: Path) -> bool:
        """文件写入完成判定：大小与修改时间在 settle_seconds 内不变才算写完。"""
        try:
            st = path.stat()
        except OSError:
            return False
        key = str(path)
        prev = self._seen.get(key)
        now = time.time()
        if prev is None or prev[0] != st.st_size or prev[1] != st.st_mtime:
            self._seen[key] = (st.st_size, st.st_mtime, now)
            return False
        return (now - prev[2]) >= self.cfg.settle_seconds

    def pending(self) -> List[Path]:
        out = []
        for test in sorted(self.watch.glob(self.cfg.test_pattern)):
            if not test.is_file() or test.name.endswith("_ref.png"):
                continue
            if self.board_of(test) in self.processed:
                continue
            if self._ready(test):
                out.append(test)
        return out

    # ------------------------------------------------------------------ 处理
    def _day_dir(self) -> Path:
        d = self.out / "results" / datetime.now().strftime("%Y-%m-%d")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def process(self, test: Path) -> Dict[str, Any]:
        """检测一块板并给出判决记录。任何异常都被收敛成一条记录，绝不抛出。"""
        board = self.board_of(test)
        rec: Dict[str, Any] = {"time": _now(), "board": board, "verdict": VERDICT_ERROR,
                               "defects": 0, "classes": {}, "ncc": None, "elapsed": None,
                               "image": str(test), "result_image": None, "note": ""}
        ref = self.reference_for(board, test)
        if ref is None:
            rec["verdict"] = VERDICT_NG if not self.cfg.review_on_uncertain else VERDICT_REVIEW
            rec["note"] = "缺参考图（未标定或金标准图丢失）"
            return rec
        try:
            t0 = time.time()
            res = run_pair(ref, test, self._day_dir(), cfg=self.params, tag=board,
                           save=True, save_images=self.cfg.save_images)
            wall = time.time() - t0
        except Exception as exc:                       # noqa: BLE001
            rec["verdict"] = VERDICT_ERROR
            rec["note"] = f"{type(exc).__name__}: {exc}"
            return rec
        defects = res.get("defects") or []
        rec["defects"] = len(defects)
        rec["classes"] = dict(Counter(str(d.get("type", "未分类")) for d in defects))
        rec["ncc"] = res.get("registration", {}).get("ncc_after")
        rec["elapsed"] = res.get("elapsed") or round(wall, 3)   # 工位自己计时：含读图与落盘
        rec["paths"] = res.get("paths", {})
        rec["result_image"] = (res.get("paths") or {}).get("result")
        rec["verdict"] = VERDICT_NG if rec["defects"] >= self.cfg.ng_defects else VERDICT_OK
        return rec

    def _append_record(self, rec: Dict[str, Any]) -> None:
        rec["seq"] = self.seq + 1
        self.seq += 1
        self.records.append(rec)
        self.processed.add(str(rec["board"]))
        with self.log_path.open("a", encoding="utf-8") as fh:      # 追加写：崩溃不丢历史
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ 统计与告警
    def stats(self, window: Optional[int] = None) -> Dict[str, Any]:
        recs = self.records[-int(window or self.cfg.window):]
        n = len(recs)
        if not n:
            return {"n": 0, "yield_rate": None, "ng_rate": 0.0, "review_rate": 0.0,
                    "error_rate": 0.0, "mean_ncc": None, "mean_defects": 0.0,
                    "mean_elapsed": None, "classes": {}}
        verdicts = Counter(r.get("verdict") for r in recs)
        nccs = [r["ncc"] for r in recs if isinstance(r.get("ncc"), (int, float))]
        elas = [r["elapsed"] for r in recs if isinstance(r.get("elapsed"), (int, float))]
        classes: Counter = Counter()
        for r in recs:
            classes.update(r.get("classes") or {})
        return {
            "n": n,
            "total": len(self.records),
            "yield_rate": verdicts.get(VERDICT_OK, 0) / n,
            "ng_rate": verdicts.get(VERDICT_NG, 0) / n,
            "review_rate": verdicts.get(VERDICT_REVIEW, 0) / n,
            "error_rate": verdicts.get(VERDICT_ERROR, 0) / n,
            "mean_ncc": (sum(nccs) / len(nccs)) if nccs else None,
            "mean_defects": sum(r.get("defects", 0) for r in recs) / n,
            "mean_elapsed": (sum(elas) / len(elas)) if elas else None,
            "classes": dict(classes.most_common()),
        }

    def check_alarms(self, st: Optional[Dict[str, Any]] = None) -> List[str]:
        """把"什么时候需要人介入"变成明确的告警项（这是无人值守里软件唯一要主动做的事）。"""
        st = st or self.stats()
        alarms: List[str] = []
        if getattr(self, "tampered", False) or self.recipe_changed():
            alarms.append("配方被外部改动（参数指纹不符）：请确认是工程师操作，否则可能漏检")
        free = self.disk_free_gb()
        if free < self.cfg.disk_free_min_gb:
            alarms.append(f"磁盘余量不足：{free:.1f} GB < {self.cfg.disk_free_min_gb} GB")
        if st["n"] >= max(5, min(10, self.cfg.window)):
            if st["mean_ncc"] is not None and st["mean_ncc"] < self.cfg.ncc_warn:
                base = (self.recipe.get("baseline") or {}).get("ncc")
                extra = f"（标定基线 {base:.4f}）" if isinstance(base, (int, float)) else ""
                alarms.append(f"配准 NCC 偏低：{st['mean_ncc']:.4f} < {self.cfg.ncc_warn}{extra}"
                              f" → 疑似相机/照明/夹具位移，需重新标定")
            if st["ng_rate"] > self.cfg.ng_rate_warn:
                alarms.append(f"NG 率异常：{st['ng_rate']:.0%} > {self.cfg.ng_rate_warn:.0%}"
                              f" → 疑似批次或照明变化")
            if st["error_rate"] > 0.2:
                alarms.append(f"异常率偏高：{st['error_rate']:.0%} → 检查相机/磁盘/权限")
        if self.error_streak >= self.cfg.error_streak_pause:
            alarms.append(f"连续 {self.error_streak} 块板无法判定 → 已暂停，等待人工处理")
        self.alarms = alarms
        return alarms

    def disk_free_gb(self) -> float:
        try:
            return shutil.disk_usage(self.out if self.out.exists() else Path.cwd()).free / 1024 ** 3
        except Exception:                              # noqa: BLE001
            return 999.0

    def cleanup_old(self) -> int:
        """按保留天数清理历史结果目录（磁盘紧张时才需要）。"""
        root = self.out / "results"
        if not root.is_dir():
            return 0
        cutoff = datetime.now() - timedelta(days=self.cfg.keep_days)
        removed = 0
        for d in root.iterdir():
            if not d.is_dir():
                continue
            try:
                if datetime.strptime(d.name, "%Y-%m-%d") < cutoff:
                    shutil.rmtree(d, ignore_errors=True)
                    removed += 1
            except ValueError:
                continue
        return removed

    def write_status(self) -> Dict[str, Any]:
        """心跳文件：监控看板/看门狗读它判断"工位还活着吗"。"""
        st = self.stats()
        status = {
            "station": self.cfg.name,
            "state": self.state,
            "heartbeat": _now(),
            "heartbeat_ts": time.time(),
            "boards_total": len(self.records),
            "queue": len(self.pending()),
            "error_streak": self.error_streak,
            "alarms": self.alarms,
            "stats": st,
        }
        save_json(self.status_path, status)
        return status

    # ------------------------------------------------------------------ 运行
    def run_once(self, on_board: Optional[Callable[[Dict[str, Any]], None]] = None) -> int:
        """扫描一轮：处理所有已就绪的板，返回处理块数。"""
        done = 0
        for test in self.pending():
            self.state = STATE_RUNNING
            rec = self.process(test)
            self._append_record(rec)
            done += 1
            # 连续"判不了"计数（系统性问题），成功判定则清零
            if rec["verdict"] in (VERDICT_ERROR, VERDICT_REVIEW):
                self.error_streak += 1
            else:
                self.error_streak = 0
            if self.verbose:
                cls = ",".join(f"{k}×{v}" for k, v in (rec.get("classes") or {}).items())
                ncc = rec.get("ncc")
                print(f"[{rec['time'][-8:]}] #{rec['seq']:>4} {rec['board']:<14} "
                      f"{rec['verdict']:<6} 缺陷 {rec['defects']}"
                      f"{' (' + cls + ')' if cls else ''}"
                      f" | NCC {'-' if ncc is None else format(ncc, '.4f')}"
                      f" | {format(rec.get('elapsed') or 0, '.2f')}s"
                      f"{' | ' + rec['note'] if rec['note'] else ''}")
            if on_board:
                on_board(rec)
            if self.error_streak >= self.cfg.error_streak_pause:
                self.state = STATE_PAUSED
                self.check_alarms()
                if self.verbose:
                    print(f"!! 连续 {self.error_streak} 块无法判定，工位暂停并告警：")
                    for a in self.alarms:
                        print(f"   - {a}")
                break
        if done == 0:
            self.state = STATE_IDLE
        self.check_alarms()
        self.write_status()
        return done

    def run_forever(self, max_boards: int = 0, seconds: float = 0.0,
                    on_board: Optional[Callable[[Dict[str, Any]], None]] = None,
                    on_cycle: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
        """主循环：持续轮询进料目录并处理。max_boards/seconds 用于仿真或限时运行。"""
        self.prepare()
        deadline = time.time() + seconds if seconds > 0 else 0.0
        while True:
            if self.state == STATE_PAUSED:             # 暂停后不再自动恢复（需人工介入）
                break
            if max_boards and len(self.records) >= max_boards:
                break
            if deadline and time.time() >= deadline:
                break
            if self.disk_free_gb() < self.cfg.disk_free_min_gb:
                self.cleanup_old()
            n = self.run_once(on_board=on_board)
            if on_cycle:
                on_cycle(self.write_status())
            if n == 0:
                time.sleep(self.cfg.poll_interval)
        self.state = STATE_IDLE
        self.write_status()
        return self.stats()

    # ------------------------------------------------------------------ 标定
    def canary(self, image: Optional[Path] = None) -> Dict[str, Any]:
        """空板自检：同一张无缺陷板自己跟自己比，**理想结果应为 0 个缺陷**。

        这是判断"系统本身有没有漂"的最干净证据：一旦检出缺陷，说明配准/照明/参数已偏离标定状态。
        """
        img = image or self._golden_ref() or (self._first_pair() or (None, None, None))[2]
        if img is None:
            return {"ok": False, "note": "没有可用的无缺陷板图（先给 --ref-dir 或放一块好板进目录）"}
        try:
            res = run_pair(img, img, self.out / "_canary", cfg=self.params, tag="_canary",
                           save=True, save_images=True)
        except Exception as exc:                       # noqa: BLE001
            return {"ok": False, "note": f"{type(exc).__name__}: {exc}"}
        defects = res.get("defects") or []
        ncc = res.get("registration", {}).get("ncc_after")
        ok = len(defects) == 0
        self.set_baseline(ncc, 0.0)
        return {"ok": ok, "defects": len(defects), "ncc": ncc,
                "elapsed": res.get("elapsed"),
                "note": "系统处于标定状态" if ok else f"空板检出 {len(defects)} 个缺陷 → 需重新标定/查参数"}
