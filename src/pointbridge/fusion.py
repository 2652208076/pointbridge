"""合并后的点融合：一个体素里的两份点，只能用一次三角化把它们说回同一句话。

分块重建时，重叠/回访区域的同一物理点会被两个窗口各建一次，位置差几厘米。
合并去重时这些副本被压成一个"代表点"，可代表点只贴合它自己那一份观测——
另一份窗口的观测于是凭空多出 1~4 px 的重投影误差。这就是合并后中位重投影
从 0.3 px 涨到 1.9 px 的来源，也是"相机怎么拧都拧不回来"的原因：
点本身没在那，拧相机只能把误差平分。

这里做的事很直白：**拿合并后的位姿，把每个点的全部观测重新解一次**。
点仍是点，不增不减（不新增结构），只是把它放到"所有看过它的相机都满意"
的位置上。之后再跑相机位姿精修（`gba`），两步各管一半。

为什么不用 DLT 而用带阻尼的 3 变量高斯-牛顿：两个窗口的相机基本在同一个
位置，深度方向几乎没有约束，DLT 会把点沿视线甩出去（实测在 120 帧作业上
出现 5.3 个场景单位的漂移，把地面那片薄板搅散、地面标定直接失效）。从原位
出发的高斯-牛顿只沿误差下降方向走小步，退化方向上被阻尼钉住，天然不会跳。
再加一条位移上限兜底：超过就原样保留，宁可不动。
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


def _project(X: np.ndarray, Pir: np.ndarray) -> np.ndarray:
    """(n,2) 像素坐标；深度为负或近零时钳一下，避免除零放大误差。"""
    hom = np.einsum("nij,j->ni", Pir[:, :, :3], X) + Pir[:, :, 3]
    z = hom[:, 2]
    z = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return np.stack([hom[:, 0] / z, hom[:, 1] / z], 1)


def _residuals(X: np.ndarray, Pir: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return np.linalg.norm(_project(X, Pir) - xy, axis=1)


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


def _cheirality_ok(X: np.ndarray, Pir: np.ndarray) -> bool:
    """至少一半的相机仍然看见这个点（深度为正），否则算被推到相机背后去了。"""
    hom = np.einsum("nij,j->ni", Pir[:, :, :3], X) + Pir[:, :, 3]
    return bool(np.sum(hom[:, 2] > 1e-9) >= 0.5 * len(Pir))


def _pseudo_huber(r: np.ndarray, huber: float) -> float:
    """Huber 的平滑版代价，用来做线搜索的判据。"""
    s = np.sqrt(1.0 + (r / huber) ** 2) - 1.0
    return float(np.sum(s))


def _refit_one(X0: np.ndarray, Pir: np.ndarray, xy: np.ndarray, *,
               iters: int = 8, huber: float = 2.0) -> np.ndarray:
    """从 X0 出发，最小化 Huber 加权重投影误差（3 变量，正规方程 3×3）。

    每次迭代都做一次回溯线搜索：窄基线下正规方程可能给出沿视线的大步，
    没有线搜索就会一步甩到天文数字上（实测出现 1e7 量级的"点"）。
    """
    X = np.asarray(X0, float).copy()

    def cost(p):
        return _pseudo_huber(_residuals(p, Pir, xy), huber)

    c0 = cost(X)
    A, b = Pir[:, :, :3], Pir[:, :, 3]
    for _ in range(int(iters)):
        hom = np.einsum("nij,j->ni", A, X) + b
        z = hom[:, 2]
        z = np.where(np.abs(z) < 1e-9, 1e-9, z)
        u, v = hom[:, 0] / z, hom[:, 1] / z
        r = np.stack([u - xy[:, 0], v - xy[:, 1]], 1)
        rn = np.linalg.norm(r, axis=1)
        w = np.where(rn < huber, 1.0, huber / np.maximum(rn, 1e-9))
        J = np.empty((len(Pir), 2, 3))
        J[:, 0, :] = (A[:, 0, :] - u[:, None] * A[:, 2, :]) / z[:, None]
        J[:, 1, :] = (A[:, 1, :] - v[:, None] * A[:, 2, :]) / z[:, None]
        H = np.einsum("n,nij,nik->jk", w, J, J)
        g = np.einsum("n,nij,ni->j", w, J, r)
        # 弱阻尼：视线方向（几乎没有约束的那个方向）步子被压住，不会跳深度
        H += 1e-9 * np.eye(3) * max(float(np.trace(H)), 1e-12)
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        scaled = 1.0
        for _ in range(12):     # 回溯：不超过残差应该走的距离
            cand = X + scaled * step
            if np.all(np.isfinite(cand)) and cost(cand) < c0:
                break
            scaled *= 0.5
        else:
            break
        X = cand
        c0 = cost(X)
    return X


def refit_points(P: np.ndarray, OP: np.ndarray, OF: np.ndarray, XY: np.ndarray,
                 cameras: list[dict], K: np.ndarray, *, rounds: int = 8,
                 huber: float = 2.0, min_gain: float = 0.10,
                 max_move_frac: float = 0.004,
                 max_move_abs: float = 0.05) -> tuple[np.ndarray, dict]:
    """用合并后的位姿把每个点的全部观测重新解一次；返回（新点云, 统计）。

    ``max_move_frac`` / ``max_move_abs`` 是位移上限（分别占点云包围盒对角线
    的比例、以及最小绝对值）。窄基线时深度方向的信息量本来就少，超过上限的
    移动几乎一定是沿视线的滑动，不值得采纳。
    """
    if not len(OP) or not len(P):
        return P, {"skipped": "no observations"}
    frames = np.array([int(c["frame"]) for c in cameras], dtype=np.int64)
    fi = np.searchsorted(frames, OF.astype(np.int64))
    PIr = _projection_matrices(cameras, np.asarray(K, float))
    Px = np.asarray(P, float).copy()
    XYx = np.asarray(XY, float)

    order = np.argsort(OP, kind="stable")
    bounds = np.searchsorted(OP[order], np.arange(len(P) + 1))
    diag = float(np.linalg.norm(np.max(P, 0) - np.min(P, 0))) or 1.0
    max_move = max(float(max_move_frac) * diag, float(max_move_abs))
    t0 = time.time()
    moved, improved, rejected = 0, 0, 0
    before_all, after_all = [], []
    for pid in range(len(P)):
        s = order[bounds[pid]:bounds[pid + 1]]
        if len(s) < 2:
            continue
        Pir = PIr[fi[s]]
        xy = XYx[s]
        old = Px[pid]
        r_old = _residuals(old, Pir, xy)
        med_old = float(np.median(r_old))
        before_all.append(med_old)
        cand = _refit_one(old, Pir, xy, iters=rounds, huber=huber)
        r_new = _residuals(cand, Pir, xy)
        med_new = float(np.median(r_new))
        moved_ok = (med_new < med_old * (1.0 - min_gain)
                    and np.all(np.isfinite(cand))
                    and float(np.linalg.norm(cand - old)) <= max_move
                    and _cheirality_ok(cand, Pir))
        if moved_ok:
            Px[pid] = cand
            moved += 1
        elif med_new < med_old:
            rejected += 1
        improved += int(med_new < med_old)
        after_all.append(med_new if moved_ok else med_old)
    ms = int((time.time() - t0) * 1000)
    b = float(np.median(before_all)) if before_all else 0.0
    a = float(np.median(after_all)) if after_all else 0.0
    obs_b, obs_a = _obs_median(P, PIr, fi, Px, OP, XY)
    stats = {"points": int(len(P)), "multi_view": int(len(before_all)),
             "moved": int(moved), "improved": int(improved),
             "rejected_over_move": int(rejected),
             "max_move": round(max_move, 4),
             "median_before_px": round(b, 3), "median_after_px": round(a, 3),
             "obs_median_before_px": round(obs_b, 3), "obs_median_after_px": round(obs_a, 3),
             "ms": ms}
    log(f"fusion: {len(before_all)} multi-view points, {moved} moved, "
        f"{rejected} kept in place (move > {max_move:.3f} su or behind a camera) "
        f"(observation median reprojection {obs_b:.3f} -> {obs_a:.3f} px, {ms} ms)")
    return Px, stats
