"""资源预算与时间膨胀。

工程上默认"机器是自己的、核是无限的"是错的：一台 15 GB 内存的办公本上，
一次 100 帧 + 补点 + 3 进程并发的作业会把 CPU 打满、把内存推到换页，最后
不是慢，而是**中途挂掉**（COLMAP 的 SIFT 匹配器在超订的线程池里退出）。

所以这里把"跑得动"做成第一等参数：

* 三档 profile（low / balanced / fast）决定抽帧率、处理分辨率、特征数、
  是否补点、补点预算、每作业线程数、并发作业数；
* 线程上限必须在 numpy / OpenCV / COLMAP 导入之前写进环境变量，
  否则设了也不生效 —— 因此 `__main__` 先浅扫一遍 argv 再 import cli；
* 时间膨胀（dilate）：在阶段之间刻意空转 N 秒，把一次性打满变成
  "尖峰低、整机一直可用"。慢是可控的慢，不是卡死。
"""
from __future__ import annotations

import os
import sys
import time

# low: 办公本 / 无独显 / 风扇会叫的机器
# balanced: 默认，4 线程、960 px、补点
# fast: 原行为，不设上限
PROFILES: dict[str, dict] = {
    "low": {"threads": 2, "workers": 1, "fps": 1.0, "max_frames": 40,
            "proc_max_dim": 640, "nfeatures": 4000, "dense": False,
            "max_points": 60_000, "dilate": 2.0,
            "note": "640 px / 不补点 / 2 线程 / 阶段间喘 2 s"},
    "balanced": {"threads": 4, "workers": 2, "fps": 2.0, "max_frames": 100,
                 "proc_max_dim": 960, "nfeatures": 8000, "dense": True,
                 "max_points": 120_000, "dilate": 0.5,
                 "note": "960 px / 补点 / 4 线程 / 阶段间喘 0.5 s"},
    "fast": {"threads": 0, "workers": 4, "fps": 2.0, "max_frames": 100,
             "proc_max_dim": 0, "nfeatures": 0, "dense": True,
             "max_points": 200_000, "dilate": 0.0,
             "note": "不设上限，按硬件满负荷"},
}

_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

ACTIVE: dict = {}


def _cpu() -> int:
    return os.cpu_count() or 1


def pin_cores(n: int) -> int:
    """把整个进程钉在 n 个逻辑核上。

    只设 OMP/OpenBLAS 是没用的：COLMAP 的 SIFT 匹配器自己按
    hardware_concurrency 开线程池，环境变量管不到它。真正能兜住"整机可
    用性"的是亲和性上限——进程再怎么要线程，也只用得到这 n 个核。
    返回实际生效的核数（失败时返回 0，交给调用方决定要不要报警）。
    """
    if not n or n < 1:
        return 0
    n = min(int(n), _cpu())
    try:
        import psutil
        p = psutil.Process()
        p.cpu_affinity(list(range(n)))
        return len(p.cpu_affinity())
    except Exception:
        pass
    try:
        if os.name == "nt":
            import ctypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            k32.SetProcessAffinityMask.restype = ctypes.c_int
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            ok = k32.SetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.c_size_t((1 << n) - 1))
            return n if ok else 0
        return len(os.sched_getaffinity(0)) if hasattr(os, "sched_setaffinity") and \
            (os.sched_setaffinity(0, set(range(n))) or True) else 0
    except Exception:
        return 0


def scan_argv(argv: list[str]) -> dict:
    """argparse 之前的一次浅扫描：只认能救命的开关，认不出就按默认。"""
    out = {"profile": None, "threads": None, "dilate": None, "no_gpu": False}
    i = 0
    while i < len(argv):
        a = argv[i]
        nxt = argv[i + 1] if i + 1 < len(argv) else None
        if a == "--profile" and nxt:
            out["profile"] = nxt
            i += 1
        elif a.startswith("--profile="):
            out["profile"] = a.split("=", 1)[1]
        elif a == "--threads" and nxt:
            out["threads"] = int(nxt)
            i += 1
        elif a.startswith("--threads="):
            out["threads"] = int(a.split("=", 1)[1])
        elif a == "--dilate" and nxt:
            out["dilate"] = float(nxt)
            i += 1
        elif a.startswith("--dilate="):
            out["dilate"] = float(a.split("=", 1)[1])
        elif a == "--low":
            out["profile"] = out["profile"] or "low"
        elif a == "--fast":
            out["profile"] = out["profile"] or "fast"
        elif a == "--no-gpu":
            out["no_gpu"] = True
        i += 1
    return out


def apply_early(profile: str | None = None, threads: int | None = None,
                dilate: float | None = None, no_gpu: bool = False) -> dict:
    """在 numpy / cv2 导入前落下线程与环境上限，并在进程内记住生效的档位。"""
    name = profile or os.environ.get("PB_PROFILE") or "balanced"
    if name not in PROFILES:
        name = "balanced"
    spec = PROFILES[name]
    n_threads = threads if threads is not None else int(os.environ.get("PB_THREADS") or spec["threads"] or 0)
    if n_threads:
        for k in _THREAD_ENV:
            os.environ.setdefault(k, str(n_threads))
        os.environ["PB_THREADS"] = str(n_threads)
    if no_gpu or name == "low":
        # 本项目的 COLMAP wheel 本来就没有 CUDA；这一句是给"顺手接上了 GPU 的
        # OpenCV / numpy"上的保险，低配档直接别让它们看见显卡。
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    pinned = pin_cores(n_threads) if n_threads else 0
    ACTIVE.clear()
    ACTIVE.update({"profile": name, "threads": n_threads, "cores": pinned,
                   "dilate": float(dilate if dilate is not None else spec["dilate"]),
                   "spec": dict(spec), "env": {k: os.environ.get(k) for k in _THREAD_ENV}})
    return ACTIVE


def activate(args, *, apply_env: bool = True) -> dict:
    """argparse 之后的定档：补默认值、卡线程、确认 GPU 开关。"""
    prof = (getattr(args, "profile", None)
            or ("low" if getattr(args, "low", False) else None)
            or ("fast" if getattr(args, "fast", False) else None))
    b = apply_early(profile=prof, threads=getattr(args, "threads", None),
                    dilate=getattr(args, "dilate", None),
                    no_gpu=bool(getattr(args, "no_gpu", False)))
    spec = b["spec"]
    for attr, key in (("fps", "fps"), ("max_frames", "max_frames"),
                      ("proc_max_dim", "proc_max_dim"), ("nfeatures", "nfeatures"),
                      ("workers", "workers")):
        if hasattr(args, attr) and getattr(args, attr) is None and spec.get(key):
            setattr(args, attr, spec[key])
    if (hasattr(args, "no_densify") and not spec["dense"]
            and not getattr(args, "densify", False)):
        args.no_densify = True  # 低配档默认不补点，--densify 可以强行打开
    _set_cv_threads(b["threads"])
    b["cv_threads"] = b["threads"]
    return b


def _set_cv_threads(n: int) -> None:
    if not n:
        return
    try:
        import cv2
        cv2.setNumThreads(int(n))
    except Exception:
        pass


def current() -> dict:
    return dict(ACTIVE)


def describe(b: dict | None = None) -> str:
    b = b or ACTIVE
    spec = b.get("spec") or PROFILES.get(b.get("profile", "balanced"))
    t = (f"{b.get('threads')} 线程 / 亲和性 {b.get('cores') or '不钉'} 核"
         if b.get("threads") else "不限线程")
    d = f"，阶段间空转 {b.get('dilate')} s" if b.get("dilate") else ""
    return (f"profile={b.get('profile')}（{spec['note']}）：{t}，"
            f"抽帧 {spec['fps']:g} fps / ≤{spec['max_frames']} 帧，"
            f"处理边 {spec['proc_max_dim'] or '原图'}"
            f"{d}")


class Pace:
    """时间膨胀：不是让计算变慢，而是在阶段之间主动让出 CPU。"""

    def __init__(self, dilate: float = 0.0):
        self.dilate = max(0.0, float(dilate or 0.0))
        self.ticks = 0
        self.slept_s = 0.0

    def tick(self, why: str = "") -> None:
        if self.dilate <= 0 or self.ticks >= 1000:
            return
        time.sleep(self.dilate)
        self.ticks += 1
        self.slept_s += self.dilate

    def summary(self) -> dict:
        return {"dilate_s": round(self.dilate, 3), "ticks": self.ticks,
                "slept_s": round(self.slept_s, 2)}


def summary_line(b: dict) -> str:
    return f"[pbridge] budget: {describe(b)}"
