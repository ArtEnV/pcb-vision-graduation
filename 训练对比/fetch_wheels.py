#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 PyTorch 官方 index 下载 torch / torchvision 的 cp312 win_amd64 wheel（断点续传）。

为什么要自己下：本机 pip 拉 2.6 GB 的 torch 大文件会静默停滞（实测 17 分钟无进度、
磁盘不增长），换成带 Range 续传 + 进度打印的下载器可控。

版本配对策略（避免 torch 与 torchvision 版本冲突）
--------------------------------------------------
1. 先取 cu126 频道里**最新的 torchvision**（体积小）；
2. 读它的 METADATA 得到 ``Requires-Dist: torch==X.Y.Z``；
3. 再按这个精确版本去下 torch 的 wheel。
这样不需要猜版本对应关系。

用法::

    python fetch_wheels.py
    python fetch_wheels.py --force
"""

from __future__ import annotations

import argparse
import re
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WHEELS = ROOT / "wheels"
BASE = "https://download.pytorch.org/whl/cu126"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) dsh-fetch"}


def list_wheels(pkg: str) -> list[str]:
    url = f"{BASE}/{pkg}/"
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
        html = r.read().decode("utf-8", "ignore")
    hrefs = re.findall(r'href="([^"]+?\.whl)(?:#[^"]*)?"', html)
    return [h if h.startswith("http") else f"{BASE.rstrip('/')}/{h.lstrip('/')}" for h in hrefs]


def _ver(name: str) -> tuple[int, int, int]:
    m = re.search(r"-(\d+)\.(\d+)\.(\d+)", name)
    return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)


def pick(urls: list[str]) -> str:
    cand = [u for u in urls if "cp312-cp312-win_amd64" in u]
    if not cand:
        raise SystemExit(f"索引里没有 cp312 win_amd64 wheel（共 {len(urls)} 个）")
    return max(cand, key=lambda u: _ver(Path(u).name))


def fetch(url: str, dst: Path) -> None:
    total = None
    for attempt in range(1, 8):
        have = dst.stat().st_size if dst.exists() else 0
        headers = dict(HEADERS)
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if r.status == 200:
                    total = int(r.headers.get("Content-Length", 0) or 0) or None
                    have, mode = 0, "wb"
                else:
                    cr = r.headers.get("Content-Range", "")
                    total = int(cr.split("/")[-1]) if "/" in cr else None
                    mode = "ab"
                t0 = last = time.time()
                with dst.open(mode) as fh:
                    while True:
                        chunk = r.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        have += len(chunk)
                        if time.time() - last > 5:
                            last = time.time()
                            speed = (have / 1e6) / max(time.time() - t0, 1e-6)
                            pct = f"{have / total * 100:.1f}%" if total else "?"
                            print(f"  {dst.name}: {have / 1e6:.0f}/{total / 1e6 if total else '?'} MB "
                                  f"({pct}) {speed:.2f} MB/s", flush=True)
            if total and have >= total:
                return
            print(f"[警告] 第 {attempt} 次未完成（{have}/{total}），续传…", flush=True)
        except Exception as exc:
            print(f"[警告] 第 {attempt} 次出错：{exc.__class__.__name__}: {exc}，续传…", flush=True)
            time.sleep(3)
    raise SystemExit(f"下载失败：{url}")


def torch_requirement(whl: Path) -> tuple[int, int, int]:
    """从 torchvision wheel 的 METADATA 里读出它要求的 torch 版本下界。

    实际格式可能是 ``torch (>=2.14.0)`` 或 ``torch==2.14.1+cu126``，两种都处理。
    """
    with zipfile.ZipFile(whl) as zf:
        meta = next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA"))
        text = zf.read(meta).decode("utf-8", "ignore")
    m = re.search(r"^Requires-Dist: torch\s*(?:\(\s*)?(?:==|>=)\s*([0-9][^,;)\s]*)", text, re.M)
    if not m:
        raise SystemExit("torchvision 的 METADATA 里没找到 torch 版本要求")
    ver = m.group(1).split("+")[0]
    parts = [int(p) for p in ver.split(".")[:3]]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)  # type: ignore[return-value]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    WHEELS.mkdir(parents=True, exist_ok=True)

    tv_url = pick(list_wheels("torchvision"))
    tv = WHEELS / Path(tv_url).name
    print(f"[目标] torchvision {tv.name}", flush=True)
    if not (tv.exists() and tv.stat().st_size > 5 * 1024 * 1024) or args.force:
        fetch(tv_url, tv)
    print(f"  torchvision 完成 {tv.stat().st_size / 1e6:.0f} MB", flush=True)

    want = torch_requirement(tv)
    print(f"[目标] torchvision 要求 torch >= {'.'.join(map(str, want))}", flush=True)
    torch_urls = list_wheels("torch")
    cand = [u for u in torch_urls
            if "cp312-cp312-win_amd64" in u and _ver(Path(u).name) >= want]
    if not cand:
        raise SystemExit(f"cu126 频道里没有满足 torch>={want} 的 cp312 win_amd64 wheel")
    t_url = max(cand, key=lambda u: _ver(Path(u).name))
    t = WHEELS / Path(t_url).name
    print(f"[目标] torch {t.name}", flush=True)
    if not (t.exists() and t.stat().st_size > 100 * 1024 * 1024) or args.force:
        fetch(t_url, t)
    print(f"  torch 完成 {t.stat().st_size / 1e6:.0f} MB", flush=True)
    print("WHEELS_DIR=" + str(WHEELS), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
