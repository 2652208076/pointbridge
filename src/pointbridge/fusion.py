"""合并后的点融合：一个体素里的两份点，只能用一次三角化把它们说回同一句话。

分块重建时，重叠/回访区域的同一物理点会被两个窗口各建一次，位置差几厘米。
合并去重时这些副本被压成一个"代表点"，可代表点只贴合它自己那一份观测——
另一份窗口的观测于是凭空多出 1~4 px 的重投影误差。这就是合并后中位重投影
从 0.3 px 涨到 1.9 px 的来源，也是"相机怎么拧都拧不回来"的原因：
点本身没在那，拧相机只能把误差平分。

这里做的事很直白：**拿合并后的位姿，把每个点的全部观测重新三角化一次**。
点仍是点，不增不减（不新增结构），只是把它放到"所有看过它的相机都满意"的位置上。
之后再跑相机位姿精修（`gba`），两步各管一半。

只在新位置确实更好时替换，否则原样保留——和 `gba` 一个口径。
"""
from __future__ import annotations

import time

import numpy as np

from .util import log


def _projection_matrices(cameras: list[dict], K: np.ndarray) -> np.ndarray:
    """每帧的 3×4 投影矩阵 Pir = K [R | t]。"""
    out = np.empty((len(cameras), 3, 4))
    for i, c in enumerate(cameras):
        R = np.asarray(c["R"], float)
        t = np.asarray(c["t"], float).reshape(3)
        out[i] = K @ np.concatenate([R, t[:, None]], axis=1)
    return out


def _triangulate_rows(Pir: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """一行两行的 DLT：x·P3 − P1、y·P3 − P2，堆成 (2n, 4)。"""
    rows = np.empty((len(xy) * 2, 4))
    rows[0::2] = xy[:, :1] * Pir[:, 2] - Pir[:, 0]
    rows[1::2] = xy[:, 1:] * Pir[:, 2] - Pir[:, 1]
    return rows


def _residuals(X: np.ndarray, Pir: np.ndarray, xy: np.ndarray) -> np.ndarray:
    hom = Pir @ np.append(X, 1.0)
    z = hom[:, 2]
    z = np.where(np.abs(z) < 1e-9, 1e-9, z)
    uv = np.stack([hom[:, 0] / z, hom[:, 1] / z], 1)
    return np.linalg.norm(uv - xy, axis=1)


def _obs_median(P_before: np.ndarray, PIr: np.ndarray, fi: np.ndarray,
                P_after: np.ndarray, OP: np.ndarray, XY: np.ndarray) -> tuple[float, float]:
    """全体观测的中位重投影误差（融合前后各算一次，这才是对外报的那个数）。"""
    out = []
    for X in (P_before, P_after):
        hom = np.einsum("nij,nj->ni", PIr[fi], np.hstack([X[OP], np.ones((len(OP), 1))]))
        z = np.where(np.abs(hom[:, 2]) < 1e-9, 1e-9, hom[:, 2])
        uv = np.stack([hom[:, 0] / z, hom[:, 1] / z], 1)
        out.append(float(np.median(np.linalg.norm(uv - XY, axis=1))))
    return out[0], out[1]


def refit_points(P: np.ndarray, OP: np.ndarray, OF: np.ndarray, XY: np.ndarray,
                 cameras: list[dict], K: np.ndarray, *, rounds: int = 2,
                 huber: float = 2.0, min_gain: float = 0.10) -> tuple[np.ndarray, dict]:
    """用合并后的位姿重三角化每个点的全部观测；返回（新点云, 统计）。"""
    if not len(OP) or not len(P):
        return P, {"skipped": "no observations"}
    frames = np.array([int(c["frame"]) for c in cameras], dtype=np.int64)
    fi = np.searchsorted(frames, OF.astype(np.int64))
    PIr = _projection_matrices(cameras, np.asarray(K, float))
    Px = np.asarray(P, float).copy()
    XYx = np.asarray(XY, float)

    order = np.argsort(OP, kind="stable")
    bounds = np.searchsorted(OP[order], np.arange(len(P) + 1))
    t0 = time.time()
    moved, improved, before_all, after_all = 0, 0, [], []
    for pid in range(len(P)):
        s = order[bounds[pid]:bounds[pid + 1]]
        if len(s) < 2:
            continue
        Pir = PIr[fi[s]]
        xy = XYx[s]
        old = Px[pid]
        r_old = _residuals(old, Pir, xy)
        before_all.append(np.median(r_old))
        w = np.ones(len(s))
        cand = old
        for _ in range(int(rounds)):
            rows = _triangulate_rows(Pir, xy) * np.repeat(w, 2)[:, None]
            try:
                v = np.linalg.svd(rows, full_matrices=False)[2][-1]
            except np.linalg.LinAlgError:
                break
            if abs(v[3]) < 1e-12:
                break
            cand = v[:3] / v[3]
            r_c = _residuals(cand, Pir, xy)
            w = np.where(r_c < huber, 1.0, huber / np.maximum(r_c, 1e-9))
        r_new = _residuals(cand, Pir, xy)
        med_old = float(np.median(r_old))
        med_new = float(np.median(r_new))
        after_all.append(med_new if med_new < med_old else med_old)
        if med_new < med_old * (1.0 - min_gain) and np.all(np.isfinite(cand)):
            Px[pid] = cand
            moved += 1
        improved += int(med_new < med_old)
    ms = int((time.time() - t0) * 1000)
    b = float(np.median(before_all)) if before_all else 0.0
    a = float(np.median(after_all)) if after_all else 0.0
    obs_b, obs_a = _obs_median(P, PIr, fi, Px, OP, XY)
    stats = {"points": int(len(P)), "multi_view": int(len(before_all)),
             "moved": int(moved), "improved": int(improved),
             "median_before_px": round(b, 3), "median_after_px": round(a, 3),
             "obs_median_before_px": round(obs_b, 3), "obs_median_after_px": round(obs_a, 3),
             "ms": ms}
    log(f"fusion: {len(before_all)} multi-view points, {moved} moved "
        f"(observation median reprojection {obs_b:.3f} -> {obs_a:.3f} px, {ms} ms)")
    return Px, stats
