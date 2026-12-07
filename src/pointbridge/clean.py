"""点云清理：工程交付前把三角化噪声和离群点压掉。

COLMAP 这类 SfM 在弱基线、长焦段上会三角化出"点到相机背后很远"的鬼点，
它们不改变重投影误差统计（误差照样很小），却能把包围盒、地面面积、密度
这些工程指标全部带偏。这里按三个互相独立的判据清理：

1. 轨迹包络：点到相机轨迹中心的距离不应远大于轨迹本身跨度（默认 2.2 倍），
   越过这条线的点基本是沿视线外推的鬼点。
2. 邻域稀疏（statistical outlier removal）：k 近邻平均距离超过全局
   median + sigma * MAD 的点视为孤立噪点。
3. 重投影误差分位：超过 p99.5 的尾巴直接截掉。
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .util import log


def _trajectory_span(cams: list[dict]) -> tuple[np.ndarray, float]:
    C = np.array([np.asarray(c["center"], float) for c in cams], float)
    center = np.median(C, axis=0)
    span = float(np.linalg.norm(np.percentile(C, 95, 0) - np.percentile(C, 5, 0)))
    return center, max(span, 1e-6)


def envelope_mask(P: np.ndarray, cams: list[dict], factor: float = 2.2) -> np.ndarray:
    """保留落在相机轨迹包络内的点。"""
    if not len(P) or not cams:
        return np.ones(len(P), bool)
    center, span = _trajectory_span(cams)
    r = np.linalg.norm(P - center, axis=1)
    return r <= factor * span


def sor_mask(P: np.ndarray, k: int = 8, sigma: float = 3.0) -> np.ndarray:
    """k 近邻平均距离的统计离群剔除。"""
    if len(P) < k + 2:
        return np.ones(len(P), bool)
    k = min(k, len(P) - 1)
    d, _ = cKDTree(P).query(P, k=k + 1, workers=-1)
    d = d[:, 1:].mean(axis=1)
    med = np.median(d)
    mad = np.median(np.abs(d - med)) + 1e-9
    return d <= med + sigma * 1.4826 * mad


def error_mask(E: np.ndarray, pct: float = 99.5) -> np.ndarray:
    if not len(E):
        return np.ones(len(E), bool)
    finite = E[np.isfinite(E)]
    if not len(finite):
        return np.ones(len(E), bool)
    return E <= np.percentile(finite, pct)


def clean(P, C, E, T, OP, OF, cams, *, envelope: float = 2.2, sor_sigma: float = 3.0,
          error_pct: float | None = 99.5):
    """返回清理后的数组与一份可写进报告的诊断字典。"""
    n0 = len(P)
    keep = np.ones(n0, bool)
    diag = {"in": int(n0)}

    m = envelope_mask(P, cams, envelope)
    diag["far"] = int((~m).sum())
    keep &= m

    if n0 > 500:
        m2 = sor_mask(P[keep], sigma=sor_sigma)
        idx = np.flatnonzero(keep)[~m2]
        diag["sparse"] = int(len(idx))
        keep[idx] = False
    else:
        diag["sparse"] = 0

    if error_pct is not None:
        m3 = error_mask(E[keep], error_pct)
        idx = np.flatnonzero(keep)[~m3]
        diag["error_tail"] = int(len(idx))
        keep[idx] = False
    else:
        diag["error_tail"] = 0

    # 观测按 点索引 重映射，一次判定
    remap = np.full(n0, -1, np.int64)
    remap[keep] = np.arange(int(keep.sum()), dtype=np.int64)
    new_pid = remap[OP] if len(OP) else np.zeros(0, np.int64)
    valid = new_pid >= 0
    diag["out"] = int(keep.sum())
    diag["obs_in"] = int(len(OP))
    diag["obs_out"] = int(valid.sum())

    P2, C2, E2, T2 = P[keep], C[keep], E[keep], T[keep]
    OP2 = new_pid[valid].astype(np.int32)
    OF2 = np.asarray(OF, np.int32)[valid]
    if len(OP2):
        T2 = np.bincount(OP2, minlength=len(P2)).astype(np.int32)
    log("clean: {in} -> {out} points (far {far}, sparse {sparse}, err tail {error_tail}); "
        "obs {obs_in} -> {obs_out}".format(**diag))
    return P2, C2, E2, T2, OP2, OF2, diag
