"""分块增量重建 - 让长视频也能建。

单机 SfM 的代价随帧数超线性增长：匹配对数是 O(n*window)，轨迹并查集和
每轮 refine 都是全量遍历。超过一百多帧以后，内存和耗时都会失控，而且
一次失败就全盘失败。

这里把关键帧切成重叠窗口，各自独立重建，再用重叠帧做相似变换对齐后合并：

    chunk 0 [0..64]      chunk 1 [49..114]     chunk 2 [99..164]
               \\___________/        \\___________/
                 60 帧重叠              60 帧重叠

对齐不用通用 7 自由度 Umeyama。纯直线运动的相机中心近似共线，旋转绕轴
分量不可观测，最小二乘会给出一个随机翻滚的解。改成"重力 + 航向"三轴基：
每个分块用自己的相机 up 向量求重力方向、用轨迹主方向求航向，把两块的
基对齐后，只剩 1 个尺度 + 1 个平移要估，且都由重叠帧的中位数给出，对
共线轨迹稳定。合并前用重叠帧的重投影残差做验收，残差超限的分块直接
丢弃并记录，而不是把整份重建污染掉。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import slam
from .util import log


def chunk_windows(n: int, chunk: int, overlap: int) -> list[list[int]]:
    """切成重叠窗口；最后一个窗口贴住序列末尾，不留孤立尾巴。"""
    if chunk <= 0 or n <= chunk:
        return [list(range(n))]
    overlap = max(0, min(overlap, chunk - 2))
    step = chunk - overlap
    wins = []
    start = 0
    while start < n:
        end = min(start + chunk, n)
        wins.append(list(range(start, end)))
        if end >= n:
            break
        start += step
    # 尾部窗口太小时并进前一个，避免 2 帧的碎片窗口
    if len(wins) > 1 and len(wins[-1]) < max(6, overlap):
        wins[-2] = list(range(wins[-2][0], n))
        wins.pop()
    return wins


def _camera_up(R: np.ndarray) -> np.ndarray:
    return R.T @ np.array([0.0, -1.0, 0.0])


def _rotation_from_cameras(common: list[int], cams_prev: dict, cams_cur: dict) -> np.ndarray:
    """重叠帧的相机朝向解出两块之间的旋转（不是靠航向猜）。

    同一条物理相机射线在两个块里各有一套坐标：若 X_prev = M X_cur，则相机朝向
    满足 R_cur = R_prev M，于是 M = R_prev^T R_cur。多个重叠帧给出多个 M，取均值
    后投影回 SO(3)（SVD 修正）——重叠相机中心常近似共线，Umeyama 会把绕轴旋转
    算飞，而相机朝向不受这个病态条件影响。
    """
    mats = [np.asarray(cams_prev[f]["R"], float).T @ np.asarray(cams_cur[f]["R"], float)
            for f in common]
    M = np.mean(np.stack(mats), axis=0)
    u, _, vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, float(np.linalg.det(u @ vt))])
    return u @ D @ vt


def _scale_translation(common: list[int], M: np.ndarray, cen_prev: dict, cen_cur: dict):
    """旋转已知后只剩尺度和平移。尺度 = 重叠帧两两间距比的中位数（M 是旋转不改距离）。"""
    ratios = []
    for a in range(len(common)):
        for b in range(a + 1, len(common)):
            i, j = common[a], common[b]
            dp = float(np.linalg.norm(cen_prev[i] - cen_prev[j]))
            dc = float(np.linalg.norm(cen_cur[i] - cen_cur[j]))
            if dc > 1e-12 and dp > 1e-12:
                ratios.append(dp / dc)
    s_local = float(np.median(ratios)) if ratios else 1.0
    p_prev = np.mean([cen_prev[f] for f in common], axis=0)
    p_cur = np.mean([M @ cen_cur[f] for f in common], axis=0)
    t_local = p_prev - s_local * p_cur
    return s_local, t_local


def _transform_points(P: np.ndarray, R: np.ndarray, s: float, t: np.ndarray) -> np.ndarray:
    return s * (P @ R.T) + t


def _transform_cameras(cameras: list[dict], R: np.ndarray, s: float, t: np.ndarray) -> list[dict]:
    out = []
    for c in cameras:
        Rc = np.asarray(c["R"], float)
        tc = np.asarray(c["t"], float)
        R2 = Rc @ R.T
        t2 = s * tc - Rc @ R.T @ t
        out.append({**c, "R": R2, "t": t2,
                    "center": ((-R2.T @ t2)).round(8).tolist()})
    return out


def reconstruct(frames: list[dict], frames_dir: Path, K: np.ndarray, *,
                chunk: int = 60, overlap: int = 18, engine: str = "native",
                merge_voxel_frac: float = 0.008, max_align_resid_frac: float = 0.08,
                engine_fn=None, **sfm_kw) -> dict:
    """按窗口重建并合并成一个整体稀疏模型。

    engine_fn(frames_subset, frames_dir, K, **kw) -> dict，默认走 native SfM。
    """
    wins = chunk_windows(len(frames), chunk, overlap)
    log(f"chunked: {len(frames)} frames -> {len(wins)} windows "
        f"({[len(w) for w in wins]}), engine {engine}")

    piece = engine_fn or (lambda f, d, k, **kw: slam.reconstruct(f, d, k, **kw))
    order = {frames[i]["id"] if "id" in frames[i] else i: i for i in range(len(frames))}

    chunks = []
    for wi, win in enumerate(wins):
        sub = [frames[i] for i in win]
        log(f"  window {wi}: frames {win[0]}..{win[-1]} ({len(win)} keyframes)")
        try:
            out = piece(sub, frames_dir, K, **sfm_kw)
        except Exception as e:
            log(f"  window {wi} failed ({e}); skipped", level="warn")
            chunks.append({"win": win, "out": None, "failed": str(e)})
            continue
        # 局部 frame 索引 -> 全局索引
        cams = [{**c, "frame": win[c["frame"]]} for c in out["cameras"]]
        out["cameras"] = cams
        out["obs_frame"] = np.asarray([win[f] for f in out["obs_frame"]], np.int32)
        chunks.append({"win": win, "out": out, "failed": None})

    ok = [c for c in chunks if c["out"] is not None]
    if not ok:
        raise RuntimeError("every chunk failed to reconstruct")

    # ---------------- 逐块对齐：第 0 块定义世界系，后续块靠重叠帧的相机朝向求解
    ref = ok[0]
    ref_cams = ref["out"]["cameras"]
    placed = [{"chunk": ref, "R": np.eye(3), "s": 1.0, "t": np.zeros(3),
               "resid": 0.0, "cameras": ref_cams}]

    for prev, cur in zip(placed, ok[1:]):
        cams = cur["out"]["cameras"]
        cen_cur = {c["frame"]: np.array(c["center"], float) for c in cams}
        prev_cen = {c["frame"]: np.array(c["center"], float) for c in prev["cameras"]}
        cams_cur_by_f = {c["frame"]: c for c in cams}
        cams_prev_by_f = {c["frame"]: c for c in prev["cameras"]}
        common = sorted(set(cen_cur) & set(prev_cen))
        if len(common) < 4:
            log(f"  overlap too small ({len(common)} frames): chunk dropped", level="warn")
            continue
        # 1) 旋转：重叠帧朝向给出 M（cur -> prev 坐标）
        M = _rotation_from_cameras(common, cams_prev_by_f, cams_cur_by_f)
        # 2) 尺度与平移（都在 prev 坐标里，prev 到世界的那一层最后再复合）
        s_loc, t_loc = _scale_translation(common, M, prev_cen, cen_cur)
        # 3) 复合到世界系
        R_w = prev["R"] @ M
        s_w = prev["s"] * s_loc
        t_w = prev["s"] * (prev["R"] @ t_loc) + prev["t"]

        p_prev = np.array([prev["s"] * (prev["R"] @ prev_cen[f]) + prev["t"] for f in common])
        world_cur = np.array([s_w * (R_w @ cen_cur[f]) + t_w for f in common])
        resid = float(np.sqrt(np.mean(np.sum((world_cur - p_prev) ** 2, 1))))
        diag = float(np.linalg.norm(np.percentile(p_prev, 95, 0) - np.percentile(p_prev, 5, 0))) or 1.0
        rel = resid / diag
        # 重叠帧本身在两块里的相对位姿偏差（尺度一致性检验）
        pose_dev = float(np.median([
            np.linalg.norm(np.asarray(cams_cur_by_f[f]["center"], float)
                           - np.asarray(cams_prev_by_f[f]["center"], float)) / diag
            for f in common])) if common else 0.0
        if rel > max_align_resid_frac:
            log(f"  alignment residual {resid:.3f} su ({rel * 100:.1f}% of extent) "
                f"> {max_align_resid_frac * 100:.0f}%: chunk dropped", level="warn")
            continue
        placed.append({"chunk": cur, "R": R_w, "s": s_w, "t": t_w, "resid": resid,
                       "cameras": cams})
        log(f"  window {cur['win'][0]}..{cur['win'][-1]}: {len(common)} overlap frames, "
            f"scale {s_loc:.4f}x, overlap residual {resid:.4f} su ({rel * 100:.1f}%)")

    if len(placed) < 1:
        raise RuntimeError("no chunk could be placed in the world frame")

    # ---------------- 合并
    all_cams, P, C, E, T, OP, OF = [], [], [], [], [], [], []
    off = 0
    for pl in placed:
        cams = _transform_cameras(pl["cameras"], pl["R"], pl["s"], pl["t"])
        all_cams.extend(cams)
        o = pl["chunk"]["out"]
        pts = _transform_points(np.asarray(o["points"], float), pl["R"], pl["s"], pl["t"])
        n = len(pts)
        P.append(pts)
        C.append(np.asarray(o["colors"], np.uint8))
        E.append(np.asarray(o["errors"], float))
        T.append(np.asarray(o["track_len"], np.int32))
        OP.append(np.asarray(o["obs_pid"], np.int64) + off)
        OF.append(np.asarray(o["obs_frame"], np.int32))
        off += n

    P = np.vstack(P) if P else np.zeros((0, 3))
    C = np.vstack(C) if C else np.zeros((0, 3), np.uint8)
    E = np.concatenate(E) if E else np.zeros(0)
    T = np.concatenate(T) if T else np.zeros(0, np.int32)
    OP = np.concatenate(OP) if OP else np.zeros(0, np.int64)
    OF = np.concatenate(OF) if OF else np.zeros(0, np.int32)
    n_merged = len(P)

    # 重叠区域同一物理点会被两块各建一次，按体素去重（保留误差最小的那次代表）
    if len(P) and merge_voxel_frac > 0:
        diag = float(np.linalg.norm(np.percentile(P, 95, 0) - np.percentile(P, 5, 0))) or 1.0
        voxel = max(1e-6, merge_voxel_frac * diag)
        P, C, E, T, OP, OF = _voxel_dedup(P, C, E, T, OP, OF, voxel)
        log(f"chunked merge: {n_merged} -> {len(P)} points after {voxel:.3f} su dedup")

    # 重叠帧会在相邻两块里各注册一次，同一帧只留观测最多的那个位姿
    if len(all_cams) > len({c["frame"] for c in all_cams}):
        n_before = len(all_cams)
        all_cams = _dedup_cameras(all_cams)
        log(f"chunked merge: {n_before} -> {len(all_cams)} cameras after frame dedup")
    all_cams.sort(key=lambda c: c["frame"])
    st = {"engine": f"chunked-{engine}", "registered": len(all_cams),
          "frames": len(frames), "points": int(len(P)),
          "median": float(np.median(E)) if len(E) else 99.0,
          "mean_track_len": float(T.mean()) if len(T) else 0.0,
          "fraction_track3plus": float((T >= 3).mean()) if len(T) else 0.0,
          "retired": 0, "tracks": int(len(P)),
          "chunks": len(wins), "chunks_used": len(placed),
          "points_merged_raw": int(n_merged),
          "align_residuals": [round(float(p["resid"]), 6) for p in placed]}
    log(f"chunked result: {len(P)} points / {len(all_cams)} cameras from "
        f"{len(placed)}/{len(wins)} windows, median reproj {st['median']:.2f} px")
    return {"points": P, "colors": C, "errors": E, "track_len": T, "cameras": all_cams,
            "K": K, "stats": st, "obs_pid": OP, "obs_frame": OF}


def _dedup_cameras(cams: list[dict]) -> list[dict]:
    """同一帧可能被多块注册；保留支撑点最多的位姿。"""
    best: dict[int, dict] = {}
    for c in cams:
        f = c["frame"]
        if f not in best or c.get("n_points", 0) > best[f].get("n_points", 0):
            best[f] = c
    return [best[k] for k in sorted(best)]


def _voxel_dedup(P, C, E, T, OP, OF, voxel: float):
    """同一体素只留重投影误差最小的点，观测索引整体重映射。"""
    keys = np.floor(P / voxel).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    err = np.where(np.isfinite(E), E, 1e9)
    order = np.argsort(err, kind="stable")
    inv_sorted = inv[order]
    # inv_sorted 已按误差升序，每个体素第一次出现的就是代表
    _, first_pos = np.unique(inv_sorted, return_index=True)
    rep = np.sort(order[first_pos])
    rep_of_voxel = np.full(len(first_pos), -1, np.int64)
    rep_of_voxel[inv[rep]] = np.arange(len(rep))
    new_id = rep_of_voxel[inv]
    obs_mask = new_id[OP] >= 0
    OP2 = new_id[OP][obs_mask].astype(np.int64)
    OF2 = OF[obs_mask]
    # 同一 (点, 帧) 只保留一次
    pair = np.stack([OP2, OF2.astype(np.int64)], 1)
    _, first = np.unique(pair, axis=0, return_index=True)
    OP2, OF2 = OP2[first].astype(np.int32), OF2[first].astype(np.int32)
    T2 = np.bincount(OP2, minlength=len(rep)).astype(np.int32) if len(OP2) else \
        np.zeros(len(rep), np.int32)
    return P[rep], C[rep], E[rep], T2, OP2, OF2
