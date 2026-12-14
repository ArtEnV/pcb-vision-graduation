#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""沙箱兼容补丁：把 multiprocessing.pool.ThreadPool 换成串行实现。

为什么需要
----------
本机训练在 DSH 文件沙箱里执行，沙箱**禁止创建命名管道**。而 CPython 的
``multiprocessing.pool.ThreadPool`` 虽然是线程池，但 ``Pool.__init__`` 仍会创建
``self._change_notifier = ctx.SimpleQueue()``（底层是一对命名管道），于是建池即报
``PermissionError: [WinError 5] 拒绝访问``——表现为 ultralytics 在扫描数据集、
写 label 缓存时直接崩掉。

训练只有 900 张图，标签扫描串行执行完全可接受（几秒），因此这里提供一个
只保留 ``with ... as pool: pool.imap/map`` 用法的串行替身，在导入 ultralytics
**之前**调用 :func:`patch` 即可。

用法::

    import sandbox_compat
    sandbox_compat.patch()
    from ultralytics import YOLO      # 之后再 import

同时建议 DataLoader 用 ``workers=0``（workers>0 会再走一次多进程 + 管道）。
"""

from __future__ import annotations


class SequentialPool:
    """ThreadPool 的串行替身：接口够 ultralytics 用，不创建任何管道。"""

    def __init__(self, *args, **kwargs) -> None:  # noqa: D107
        pass

    def __enter__(self) -> "SequentialPool":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    # ---- 与 ThreadPool 对齐的常用接口 ----
    def imap(self, func, iterable, *args, **kwargs):
        return map(func, iterable)

    def imap_unordered(self, func, iterable, *args, **kwargs):
        return map(func, iterable)

    def map(self, func, iterable, chunksize=None):
        return [func(item) for item in iterable]

    def starmap(self, func, iterable, chunksize=None):
        return [func(*item) for item in iterable]

    def apply(self, func, args=(), kwds=None):
        return func(*args, **(kwds or {}))

    def apply_async(self, func, args=(), kwds=None, callback=None):
        result = func(*args, **(kwds or {}))
        if callback is not None:
            callback(result)
        return _ImmediateResult(result)

    def close(self) -> None:
        pass

    def terminate(self) -> None:
        pass

    def join(self) -> None:
        pass


class _ImmediateResult:
    def __init__(self, value):
        self._value = value

    def get(self, timeout=None):
        return self._value

    def ready(self):
        return True

    def successful(self):
        return True


def patch() -> bool:
    """把 ``multiprocessing.pool.ThreadPool`` 替换为串行实现（幂等）。"""
    import multiprocessing.pool as mpp

    if getattr(mpp, "_dsh_sequential_pool", False):
        return False
    mpp.ThreadPool = SequentialPool  # type: ignore[attr-defined]
    mpp._dsh_sequential_pool = True  # type: ignore[attr-defined]
    return True


if __name__ == "__main__":
    print("patched:", patch())
