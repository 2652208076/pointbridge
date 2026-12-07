"""全局位姿精修：合并之后，让所有相机对着同一批点再对齐一次。

分块重建的每个窗口只看到自己那一小段，局部 bundle adjustment 再准也管不到
"窗口之间"。合并时用的高斯-赛德尔只保证相机中心对得上，重投影误差没有被
直接优化过——窗口切碎时，轨迹相对点云会出现整体胀大（见 v0.9.0 的五窗口实测
ATT 2.15 m / 半径比 1.55）。

这里做一件保守的事：**点不动，只动相机**。点云坐标是最终交付物，动它等于把
已经定好的米制结构改掉；相机位姿才是连接每帧像素与世界坐标的那一层，改它
不会引入新的尺度自由度，因此不会把尺度搞坏，只会让"看到同一批点"这件事更准。

实现用左乘扰动的 Levenberg-Marquardt：
    旋转 R ← Exp(δω) R，平移 t ← t + δτ
在这个参数化下雅可比是解析式（``∂x_c/∂δω = -[Y]×``，Y = R X），没有数值差分，
每次迭代的代价是 O(观测数)，正常方程只有 6×帧数的规模（与点数无关），
所以长视频也很便宜：五窗口 60 帧 9.5 万观测约 1 秒。

只在重投影中位确实不升高时采纳，失败就原样返回并记一句 warn——精修是加分项，
不是前提。
"""
from __future__ import annotations

import time

import numpy as np

from .util import log


def _skew(Y: np.ndarray) -> np.ndarray:
    """把 (n,3) 向量批量叉乘矩阵化成 (n,3,3)：S @ v == Y × v。"""
    n = Y.shape[0]
    S = np.zeros((n, 3, 3), dtype=np.float64)
    S[:, 0, 1], S[:, 0, 2] = -Y[:, 2], Y[:, 1]
    S[:, 1, 0], S[:, 1, 2] = Y[:, 2], -Y[:, 0]
    S[:, 2, 0], S[:, 2, 1] = -Y[:, 1], Y[:, 0]
    return S


def _rodrigues(w: np.ndarray) -> np.ndarray:
    """罗德里格斯公式（批量），w 形如 (n,3)。"""
    th = np.linalg.norm(w, axis=1)
    small = th < 1e-9
    th_s = np.where(small, 1.0, th)
    k = w / th_s[:, None]
    c, s = np.cos(th), np.sin(th)
    K = np.zeros((w.shape[0], 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -k[:, 2], k[:, 1]
    K[:, 1, 0], K[:, 1, 2] = k[:, 2], -k[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -k[:, 1], k[:, 0]
    I = np.broadcast_to(np.eye(3), K.shape)
    # 小角度直接用一阶展开，避免 0/0
    R = I + s[:, None, None] * K + (1 - c)[:, None, None] * (K @ K)
    R[small] = I[small] + K[small]
    return R


def _residual(R, T, fi, Px, XY, K):
    """返回（残差 (n,2) 像素, 雅可比 (n,2,3) 旋转, (n,2,3) 平移, 有效掩码）。"""
    Y = np.einsum("nij,nj->ni", R[fi], Px)
    Xc = Y + T[fi]
    z = Xc[:, 2]
    ok = z > 1e-4
    zs = np.where(ok, z, 1.0)
    f, g = K[0, 0], K[1, 1]
    u = f * Xc[:, 0] / zs + K[0, 2]
    v = g * Xc[:, 1] / zs + K[1, 2]
    r = np.stack([u, v], 1) - XY
    J = np.zeros((len(Px), 2, 3))
    iz = 1.0 / zs
    J[:, 0, 0] = f * iz
    J[:, 1, 1] = g * iz
    J[:, 0, 2] = -f * Xc[:, 0] * iz * iz
    J[:, 1, 2] = -g * Xc[:, 1] * iz * iz
    Jr = -np.einsum("nij,njk->nik", J, _skew(Y))
    return r, Jr, J, ok


def pose_only_ba(cameras: list[dict], P: np.ndarray, OP: np.ndarray, OF: np.ndarray,
                 XY: np.ndarray, K: np.ndarray, *, iters: int = 40,
                 huber: float = 2.0, min_gain: float = 0.01) -> tuple[list[dict], dict]:
    """固定三维点，只优化相机位姿；返回（新相机列表, 统计）。"""
    if not len(OP) or len(cameras) < 4 or len(OP) < 50:
        return cameras, {"skipped": "too few observations or cameras"}
    frames = np.array(sorted({int(c["frame"]) for c in cameras}), dtype=np.int64)
    by = {int(c["frame"]): c for c in cameras}
    R0 = np.stack([np.asarray(by[int(f)]["R"], float) for f in frames])
    T0 = np.stack([np.asarray(by[int(f)]["t"], float) for f in frames])
    fi = np.searchsorted(frames, OF.astype(np.int64))
    Px = np.asarray(P, float)[OP.astype(np.int64)]
    XY = np.asarray(XY, float)
    n_frames = len(frames)
    n_obs = len(OP)

    R, T = R0.copy(), T0.copy()

    def cost(r, ok):
        n = np.linalg.norm(r, axis=1)
        return float(np.median(n[ok])) if np.any(ok) else np.inf

    r, Jr, Jt, ok = _residual(R, T, fi, Px, XY, K)
    med0 = cost(r, ok)
    t_start = time.time()
    lam = 1e-3
    best_r, best_med = r, med0
    order = np.argsort(fi, kind="stable")
    bounds = np.searchsorted(fi[order], np.arange(n_frames + 1))
    n_iter = 0
    for it in range(int(iters)):
        n_iter = it + 1
        r, Jr, Jt, ok = _residual(R, T, fi, Px, XY, K)
        n = np.linalg.norm(r, axis=1)
        w = np.where(n < huber, 1.0, huber / np.maximum(n, 1e-9))
        w[~ok] = 0.0
        H = np.zeros((n_frames * 6, n_frames * 6))
        g = np.zeros(n_frames * 6)
        for i in range(n_frames):
            s = order[bounds[i]:bounds[i + 1]]
            if not len(s):
                continue
            A = np.concatenate([Jr[s], Jt[s]], axis=2)          # (m,2,6)
            ws = w[s][:, None]
            A2 = A.reshape(len(s) * 2, 6)
            W = np.repeat(ws, 2, axis=0).ravel()
            H6 = A2.T @ (A2 * W[:, None])
            g6 = A2.T @ (r[s].ravel() * W)
            sl = slice(i * 6, i * 6 + 6)
            H[sl, sl] = H6
            g[sl] = g6
        accepted = False
        for _ in range(3):                                        # 单个 λ 步失败就加密阻尼
            A_ = H + lam * np.diag(np.maximum(np.diag(H), 1e-6))
            try:
                delta = np.linalg.solve(A_, -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            w_ = delta.reshape(n_frames, 6)[:, :3]
            t_ = delta.reshape(n_frames, 6)[:, 3:]
            R_try = _rodrigues(w_) @ R
            T_try = T + t_
            r_try, _, _, ok_try = _residual(R_try, T_try, fi, Px, XY, K)
            med_try = cost(r_try, ok_try)
            if np.isfinite(med_try) and med_try <= cost(r, ok):
                R, T = R_try, T_try
                accepted = True
                lam = max(lam * 0.5, 1e-6)
                break
            lam *= 10
        if not accepted:
            break
        med_now = cost(r_try, ok_try)
        if med_now >= cost(r, ok) * 0.999:                        # 已经榨干了
            break

    r, _, _, ok = _residual(R, T, fi, Px, XY, K)
    med1 = cost(r, ok)
    ms = int((time.time() - t_start) * 1000)
    # 采纳门槛：中位至少降 min_gain（默认 1%）。观测本身有 2~3 px 的定位噪声，
    # 只降千分之几说明"优化到顶了"，此时动位姿只会引入新的漂移——120 帧作业上
    # 实测就是这种情形：中位 2.603 -> 2.597 px（0.2%），而 ATE 反而从 1.17 cm
    # 涨到 1.23 cm。宁可不动。
    gain = (med0 - med1) / med0 if med0 > 0 else 0.0
    if not np.isfinite(med1) or med1 > med0 or gain < min_gain:
        log(f"global ba: {med0:.3f} -> {med1:.3f} px (gain {gain * 100:.2f}% < "
            f"{min_gain * 100:.0f}% threshold); kept the merged poses", level="warn")
        return cameras, {"adopted": False, "reason": "gain below threshold",
                         "median_before_px": round(float(med0), 3),
                         "median_after_px": round(float(med1), 3),
                         "gain_pct": round(float(gain * 100), 2), "ms": ms,
                         "observations": int(n_obs), "iterations": n_iter}

    refined = []
    for i, f in enumerate(frames):
        refined.append({**by[int(f)], "R": R[i].tolist(), "t": T[i].tolist(),
                        "center": (-R[i].T @ T[i]).tolist()})
    log(f"global ba: {n_frames} cameras / {n_obs} observations, median reprojection "
        f"{med0:.3f} -> {med1:.3f} px (gain {gain * 100:.2f}%, {ms} ms, {n_iter} iters)")
    return refined, {"adopted": True, "gain_pct": round(float(gain * 100), 2),
                     "cameras": int(n_frames), "observations": int(n_obs),
                     "median_before_px": round(float(med0), 3),
                     "median_after_px": round(float(med1), 3),
                     "ms": ms, "iterations": int(n_iter)}
