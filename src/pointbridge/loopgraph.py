"""跨窗口回环：用 PnP 把两个互不重叠的块接起来（相似变换边）。

块间图原本只认"共享注册帧"：两个窗口没有重叠帧就没有边，哪怕它们其实拍的是
同一个房间的另一圈。跨窗口回访在时间上隔得很远、几何上几乎同一位置，是位姿
图里最强的约束，但基础矩阵只给方向不给长度——尺度未知，所以不能直接当边用。

这里的办法是把 B 块的若干帧钉到 A 块的 3D 点上：

- A 块里第 i 帧有一批已三角化的点，每个点带像素坐标；回环检测又给了 i 与 j 的
  特征匹配，于是可以按像素就近把"匹配点"和"已三角化的观测"对上，得到 j 帧的
  2D ↔ A 系 3D 对应；
- 对这些对应做 PnP RANSAC，就得到 j 帧在 A 坐标系里的位姿（不含尺度歧义，因为
  A 的点是有单位的）；
- 只要有两帧以上被钉住，它们之间在 A 系的基线长度 / 在 B 系的基线长度就给出
  尺度，再配合旋转求平均投影回 SO(3)、平移取质心差，得到一个完整的 Sim3 边。

验收不是"相信 PnP"：合并后把 A 的点按位姿投到 j 帧，和 j 的真实观测比像素误差，
超限的边整条丢掉。宁可少一条边，不要一条假边。
"""
from __future__ import annotations

import cv2
import numpy as np

from .util import log


def _tracked(out: dict, frame: int) -> tuple[np.ndarray, np.ndarray]:
    """某帧在块内的已三角化观测：3D 点下标与像素坐标。"""
    of = np.asarray(out["obs_frame"], np.int64)
    pid = np.asarray(out["obs_pid"], np.int64)
    sel = of == frame
    if "obs_xy" in out:
        xy = np.asarray(out["obs_xy"], float)[sel]
    else:
        xy = None
    return pid[sel], xy


def _associate(query: np.ndarray, uv: np.ndarray, max_px: float = 3.5):
    """把回环匹配点按像素就近对到块内的观测上（PnP 的 2D 端）。"""
    if query is None or uv is None or not len(query) or not len(uv):
        return None
    d2 = ((query[:, None, :] - uv[None, :, :]) ** 2).sum(-1)
    j = d2.argmin(1)
    hit = d2[np.arange(len(query)), j] <= max_px ** 2
    qi = np.where(hit)[0]
    return qi, j[qi]


def _pnp(uv: np.ndarray, X: np.ndarray, K: np.ndarray, *, min_inliers: int = 14):
    if len(uv) < 8:
        return None
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        X.astype(np.float64), uv.astype(np.float64), np.asarray(K, float), None,
        iterationsCount=200, reprojectionError=4.0, confidence=0.99,
        flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inl is None or len(inl) < min_inliers:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return {"R": R, "t": tvec.reshape(3), "inliers": int(len(inl)),
            "center": (-R.T @ tvec.reshape(3))}


def _so3(M: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(M)
    return u @ np.diag([1.0, 1.0, float(np.linalg.det(u @ vt))]) @ vt


def estimate_edge(out_a: dict, out_b: dict, pairs: list[dict], K: np.ndarray,
                  *, max_px: float = 3.5, min_pnp: int = 14) -> dict | None:
    """用一批跨块回环对估 A<-B 的相似变换：X_a = s R X_b + t。"""
    cam_b = {int(c["frame"]): c for c in out_b["cameras"]}
    poses: dict[int, dict] = {}
    used = []
    for p in pairs:
        if p.get("pts_a") is None:
            continue
        pid, uv = _tracked(out_a, int(p["i"]))
        hit = _associate(p["pts_a"], uv, max_px)
        if hit is None or len(hit[0]) < 12:
            continue
        qi, ti = hit
        X = np.asarray(out_a["points"], float)[pid[ti]]
        res = _pnp(np.asarray(p["pts_b"])[qi], X, K, min_inliers=min_pnp)
        if res is None:
            continue
        j = int(p["j"])
        if j not in cam_b:
            continue
        if j in poses and poses[j]["inliers"] >= res["inliers"]:
            continue
        poses[j] = res
        used.append({"i": int(p["i"]), "j": j, "inliers": res["inliers"], "corr": int(len(qi))})
    if len(poses) < 2:
        log(f"loopgraph: only {len(poses)} frame(s) bridged by PnP, need >=2 for scale",
            level="warn")
        return None

    # 旋转：X_a = s R X_b + t 时，同一相机的姿态满足 R_jA = R_jB R^T，
    # 于是 R = R_jA^T R_jB。写成转置方向很容易搞反，单测里用真值钉住了
    mats = [poses[j]["R"].T @ np.asarray(cam_b[j]["R"], float) for j in poses]
    R = _so3(np.mean(np.stack(mats), axis=0))

    # 尺度：两两基线在 A 系 / B 系的比
    ratios = []
    js = sorted(poses)
    for a in range(len(js)):
        for b in range(a + 1, len(js)):
            j1, j2 = js[a], js[b]
            dA = float(np.linalg.norm(poses[j1]["center"] - poses[j2]["center"]))
            dB = float(np.linalg.norm(np.asarray(cam_b[j1]["center"], float)
                                      - np.asarray(cam_b[j2]["center"], float)))
            if dA > 1e-9 and dB > 1e-9:
                ratios.append(dA / dB)
    if not ratios:
        return None
    s = float(np.median(ratios))

    cA = np.mean([poses[j]["center"] for j in js], axis=0)
    cB = np.mean([np.asarray(cam_b[j]["center"], float) for j in js], axis=0)
    t = cA - s * (R @ cB)
    spread = float(np.std(ratios)) / max(s, 1e-9)
    return {"a": None, "b": None, "type": "loop", "R": R, "s": s, "t": t,
            "pnp_frames": len(poses), "pairs": used, "poses": poses,
            "scale_spread": round(spread, 4),
            "fit_px": round(float(np.mean([p["inliers"] for p in used])), 1)}
