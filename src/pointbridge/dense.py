"""CPU 半稠密补点 - 在稀疏骨架之外把点云做厚。

稀疏重建只保留能跨多帧追踪的强特征，墙面/地面这些低纹理表面几乎采不到点，
出来的模型是一层"铁丝网"。工程上需要的密度通常是每平方米几千点。

这里用受几何约束的逐对补点：

    角点检测(未覆盖区域) -> ORB 描述子 -> 比例测试+互选
    -> 用已知位姿三角化 -> 卡方/视差/正深度筛选
    -> 光度一致性(两视图 NCC + 第三视图复核)
    -> 相对稀疏点做体素去重

所有阈值都以场景尺度的比例给出，换分辨率、换房间大小都不用重调；NCC 复核
专门用来杀掉重复纹理（同一面贴图上的错误匹配会投影到同一个位置但亮度对不
上），这是稀疏匹配和稠密补点在错误模式上的关键差别。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .util import log


def _gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"missing frame {path}")
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (3, 3), 0)


def _orb_at(gray: np.ndarray, max_corners: int) -> tuple[np.ndarray, np.ndarray]:
    """只在角点上算描述子：角点检测比全图 ORB 快，且天然覆盖弱纹理的边角。"""
    pts = cv2.goodFeaturesToTrack(gray, max_corners, 0.008, 3, blockSize=5)
    if pts is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8)
    orb = cv2.ORB_create(nfeatures=max_corners, patchSize=31, edgeThreshold=19)
    kps = [cv2.KeyPoint(float(p[0][0]), float(p[0][1]), 31.0) for p in pts]
    kps, desc = orb.compute(gray, kps)
    if desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8)
    return np.array([k.pt for k in kps], np.float32), desc


def _subpix(gray: np.ndarray, xy: np.ndarray, r: int = 5) -> np.ndarray:
    """把角点精定位到亚像素：三角化的深度误差直接跟像素坐标挂钩。"""
    if len(xy) == 0:
        return xy
    pts = np.ascontiguousarray(xy.reshape(-1, 1, 2), dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01)
    cv2.cornerSubPix(gray, pts, (r, r), (-1, -1), crit)
    return pts.reshape(-1, 2)


def _match(da: np.ndarray, db: np.ndarray, ratio: float = 0.78) -> np.ndarray:
    if len(da) == 0 or len(db) == 0:
        return np.zeros((0, 2), np.int32)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(da, db, k=2)
    good = [(m[0].queryIdx, m[0].trainIdx, m[0].distance)
            for m in knn if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    good.sort(key=lambda g: g[2])
    used, uniq = set(), []
    for a, b, _ in good:                       # 一对一
        if b in used:
            continue
        used.add(b)
        uniq.append((a, b))
    return np.array(uniq, np.int32)


def _patches(gray: np.ndarray, xy: np.ndarray, r: int = 3) -> np.ndarray:
    """取 (N, (2r+1)^2) 灰度块；越界的点返回全 NaN。"""
    h, w = gray.shape
    n = len(xy)
    k = np.arange(-r, r + 1)
    dx, dy = np.meshgrid(k, k)
    xs = np.round(xy[:, 0]).astype(np.int32)[:, None, None] + dx[None]
    ys = np.round(xy[:, 1]).astype(np.int32)[:, None, None] + dy[None]
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    xs = np.clip(xs, 0, w - 1)
    ys = np.clip(ys, 0, h - 1)
    out = gray[ys, xs].astype(np.float32).reshape(n, -1)
    out[~ok.reshape(n, -1).all(1)] = np.nan
    return out


def _ncc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    am = a - a.mean(1, keepdims=True)
    bm = b - b.mean(1, keepdims=True)
    num = (am * bm).sum(1)
    den = np.sqrt((am ** 2).sum(1) * (bm ** 2).sum(1)) + 1e-9
    ncc = num / den
    bad = ~np.isfinite(am).all(1) | ~np.isfinite(bm).all(1)
    ncc[bad] = -1.0
    return ncc


def _project(K: np.ndarray, R: np.ndarray, t: np.ndarray, P: np.ndarray):
    x = P @ R.T + t
    z = x[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (x[:, :2] / z[:, None]) @ K[:2, :2].T + K[:2, 2]
    return uv, z


def densify(frames: list[dict], frames_dir: Path, K: np.ndarray, cameras: list[dict],
            P0: np.ndarray, C0: np.ndarray, *, features: int = 6000,
            voxel_frac: float = 0.002, ncc_thresh: float = 0.55,
            max_reproj: float = 1.2, min_parallax_deg: float = 1.5,
            pairs_per_frame: int = 3, max_gap: int = 8, max_points: int = 120_000,
            partners: dict[int, list[int]] | None = None,
            seed: int = 0) -> dict:
    """返回附加点云：points/colors/errors/track_len/obs_pid/obs_frame + stats。"""
    frames_dir = Path(frames_dir)
    by_frame = {int(c["frame"]): c for c in cameras}
    ids = sorted(by_frame)
    if len(ids) < 3:
        return _empty()
    def _K(i):
        # 外部导入的照片集每帧焦距/黑边不同，K 逐帧存；视视频作业仍用同一份 K
        return np.asarray(by_frame[i].get("K") or K, float)

    cams = {i: (np.asarray(by_frame[i]["R"], float), np.asarray(by_frame[i]["t"], float),
                np.asarray(by_frame[i]["center"], float), _K(i)) for i in ids}
    # 用 2-98 分位跨度而不是 max-min：一两个鬼点就能把包围盒撑大三倍，
    # 于是基线阈值和体素尺寸全部跟着失准（补点产量会掉一个数量级）。
    diag = float(np.linalg.norm(np.percentile(P0, 98, axis=0) -
                                np.percentile(P0, 2, axis=0))) or 1.0

    grays, kps, descs = {}, {}, {}

    def _get(i, with_desc: bool):
        if i not in grays:
            grays[i] = _gray(frames_dir / by_frame[i]["file"])
        if with_desc and i not in descs:
            kps[i], descs[i] = _orb_at(grays[i], features)
        return grays[i]

    # 已有点占用体素，避免补出重复点
    occupied = set(map(tuple, np.floor(P0 / (voxel_frac * diag)).astype(np.int64)))

    out_P, out_C, out_E, out_op, out_of = [], [], [], [], []
    stats = {"pairs": 0, "candidates": 0, "kept": 0, "ncc_rejected": 0, "third_rejected": 0}

    for _, i in enumerate(ids):
        c_R, c_t, c_C, _Ki = cams[i]
        _get(i, True)
        # 伙伴按"基线够用"挑，而不是按"后面第几帧"挑：慢速单趟素材每帧只走
        # 0.3 su，固定取后两帧会全部被基线门槛挡掉（实测 120 帧作业产量直接为 0）。
        chosen, scanned = [], 0
        if partners is not None:
            # 外部导入的照片集没有时间顺序，按"第几帧往后数"挑伙伴毫无意义：
            # 这里直接吃调用方算好的空间邻居（按基线 + 视线夹角筛过）
            for j in partners.get(i, [])[:pairs_per_frame]:
                if j == i:
                    continue
                baseline = float(np.linalg.norm(cams[i][2] - cams[j][2]))
                if baseline >= max(0.02 * diag, 1e-6):
                    chosen.append((j, baseline))
        else:
            for j in ids:
                if j <= i:
                    continue
                scanned += 1
                if scanned > max_gap:
                    break
                baseline = float(np.linalg.norm(cams[i][2] - cams[j][2]))
                if baseline < max(0.02 * diag, 1e-6):
                    continue
                chosen.append((j, baseline))
                if len(chosen) >= pairs_per_frame:
                    break
        for j, baseline in chosen:
            _get(j, True)
            if len(descs[i]) < 50 or len(descs[j]) < 50:
                continue
            m = _match(descs[i], descs[j])
            if len(m) < 20:
                continue
            stats["pairs"] += 1
            # 亚像素精定位：整像素的角点误差会直接变成深度误差
            x1, x2 = _subpix(grays[i], kps[i][m[:, 0]]), _subpix(grays[j], kps[j][m[:, 1]])
            stats["candidates"] += len(m)

            R1, t1 = cams[i][0], cams[i][1]
            R2, t2 = cams[j][0], cams[j][1]
            K1, K2 = cams[i][3], cams[j][3]
            P1 = K1 @ np.hstack([R1, t1.reshape(3, 1)])
            P2 = K2 @ np.hstack([R2, t2.reshape(3, 1)])
            X = cv2.triangulatePoints(P1, P2, x1.T.astype(np.float64),
                                      x2.T.astype(np.float64))
            X = (X[:3] / np.where(np.abs(X[3]) < 1e-12, 1e-12, X[3])).T
            uv1, z1 = _project(K1, R1, t1, X)
            uv2, z2 = _project(K2, R2, t2, X)
            e1 = np.linalg.norm(uv1 - x1, axis=1)
            e2 = np.linalg.norm(uv2 - x2, axis=1)
            # 视线夹角
            d1 = X - cams[i][2]
            d2 = X - cams[j][2]
            cosang = (d1 * d2).sum(1) / (np.linalg.norm(d1, axis=1) *
                                         np.linalg.norm(d2, axis=1) + 1e-12)
            ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
            keep = ((z1 > 1e-6) & (z2 > 1e-6) &
                    (e1 < max_reproj) & (e2 < max_reproj) &
                    (ang >= min_parallax_deg) & np.all(np.isfinite(X), axis=1))
            if not keep.any():
                continue

            # 光度一致性：两视图 NCC
            ncc = _ncc(_patches(grays[i], x1), _patches(grays[j], x2))
            ok_ncc = ncc >= ncc_thresh
            stats["ncc_rejected"] += int((keep & ~ok_ncc).sum())
            keep &= ok_ncc
            if not keep.any():
                continue

            # 第三视图复核：投影进去要落在画面内，且亮度对得上
            third = [k for k in ids if k != i and k != j]
            third.sort(key=lambda k: abs(k - i))
            if third:
                k = third[0]
                _get(k, False)
                R3, t3 = cams[k][0], cams[k][1]
                uv3, z3 = _project(cams[k][3], R3, t3, X)
                inside = ((z3 > 1e-6) & (uv3[:, 0] >= 4) & (uv3[:, 1] >= 4) &
                          (uv3[:, 0] < grays[k].shape[1] - 4) &
                          (uv3[:, 1] < grays[k].shape[0] - 4))
                ncc3 = np.full(len(X), -1.0)
                idx = np.flatnonzero(keep & inside)
                if len(idx):
                    ncc3[idx] = _ncc(_patches(grays[i], x1[idx]),
                                     _patches(grays[k], uv3[idx]))
                third_ok = (~inside) | (ncc3 >= 0.45)
                stats["third_rejected"] += int((keep & ~third_ok).sum())
                keep &= third_ok
            if not keep.any():
                continue

            sel = np.flatnonzero(keep)
            Xk = X[sel]
            key = np.floor(Xk / (voxel_frac * diag)).astype(np.int64)
            new = np.array([tuple(kv) not in occupied for kv in key])
            if not new.all():
                sel, Xk, key = sel[new], Xk[new], key[new]
            if not len(sel):
                continue
            occupied.update(map(tuple, key))
            # 颜色取参考帧像素
            img = cv2.cvtColor(cv2.imread(str(frames_dir / by_frame[i]["file"])),
                               cv2.COLOR_BGR2RGB)
            uv = np.round(x1[sel]).astype(np.int32)
            uv[:, 0] = np.clip(uv[:, 0], 0, img.shape[1] - 1)
            uv[:, 1] = np.clip(uv[:, 1], 0, img.shape[0] - 1)
            cols = img[uv[:, 1], uv[:, 0]]
            out_P.append(Xk)
            out_C.append(cols)
            out_E.append(0.5 * (e1[sel] + e2[sel]))
            pid_base = sum(len(p) for p in out_P) - len(Xk)
            out_op.append(np.arange(pid_base, pid_base + len(Xk)))
            out_op.append(np.arange(pid_base, pid_base + len(Xk)))
            out_of.append(np.full(len(Xk), i, np.int32))
            out_of.append(np.full(len(Xk), j, np.int32))
            stats["kept"] += int(len(Xk))
            log(f"  dense pair {i}-{j}: +{len(Xk)} points (baseline {baseline:.2f} su)")
            if stats["kept"] >= max_points:
                log(f"dense: hit the {max_points} point cap, stopping early")
                break
        if stats["kept"] >= max_points:
            break

    if not out_P:
        return _empty()
    # obs 是两个视图交替出现：(pid, i) (pid, j) 交错，需要按 pid 排序以配合视差过滤
    op = np.concatenate(out_op)
    of = np.concatenate(out_of)
    order = np.lexsort((of, op))
    stats["pair_frames"] = stats["pairs"]
    log(f"dense: {stats['kept']} extra points from {stats['pairs']} pairs "
        f"(ncc rejected {stats['ncc_rejected']}, third-view rejected {stats['third_rejected']})")
    return {"points": np.vstack(out_P), "colors": np.vstack(out_C),
            "errors": np.concatenate(out_E), "track_len": np.full(len(op) // 2, 2, np.int32),
            "obs_pid": op[order].astype(np.int32), "obs_frame": of[order].astype(np.int32),
            "stats": stats}


def _empty() -> dict:
    return {"points": np.zeros((0, 3)), "colors": np.zeros((0, 3), np.uint8),
            "errors": np.zeros(0), "track_len": np.zeros(0, np.int32),
            "obs_pid": np.zeros(0, np.int32), "obs_frame": np.zeros(0, np.int32),
            "stats": {"pairs": 0, "candidates": 0, "kept": 0,
                      "ncc_rejected": 0, "third_rejected": 0}}
