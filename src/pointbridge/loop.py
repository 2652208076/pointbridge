"""回环检测 - 让"绕一圈回来"这件事被认出来，并且可验收。

顺序匹配只看时间上相邻的帧。走廊尽头掉头、绕桌子走一圈回到起点，这类情形
的首尾帧在时间上隔得很远、几何上却几乎重合，顺序匹配永远配不上它们，位姿图
里就缺了一条最强的闭合约束：轨迹会攒出可见的尺度漂移，墙也会慢慢歪掉。

这里补三段，每段都留一个数字：

1. 全局描述子（缩略灰度图，去均值后单位化）先找出"看起来像"的远邻帧对，
   候选用余弦相似度排序，时间间隔太近的直接排除（那些靠顺序匹配已经有了）。
2. 特征匹配（ORB + 汉明比率检验）再算基础矩阵做 RANSAC 验证，只有足够多
   内点的候选才算真回环。缩略图会误报（相似的墙纸、同色家具），几何验证是
   唯一的闸门；验证时顺手把内点留了下来，供后面量残差。
3. 验过的对子交给 COLMAP 参与三角化和 bundle adjustment。重建完成后用
   位姿反推这对应有的极线几何，与匹配点的实际极线距离比——位姿自洽时这个
   数大约是重投影噪声的量级，漂了就是几十像素。把"闭得上"变成一个像素数，
   写进 QA 门禁。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .util import log

# 缩略图尺寸决定描述子的"视野"：再小分不清相邻家具，再大对视角变化太敏感
THUMB = (32, 24)


def _read_gray(path: Path) -> np.ndarray | None:
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def _signature(gray: np.ndarray) -> np.ndarray:
    """缩略图 -> 去均值单位向量。整体明暗变化不影响余弦相似度。"""
    small = cv2.resize(gray, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    small -= small.mean()
    n = float(np.linalg.norm(small))
    return small / n if n > 1e-9 else np.zeros_like(small)


def signatures(frames: list[dict], frames_dir: str | Path) -> np.ndarray:
    frames_dir = Path(frames_dir)
    out = []
    for f in frames:
        gray = _read_gray(frames_dir / f["file"])
        out.append(_signature(gray) if gray is not None
                   else np.zeros(THUMB[0] * THUMB[1], np.float32))
    return np.stack(out) if out else np.zeros((0, THUMB[0] * THUMB[1]), np.float32)


def find_candidates(sig: np.ndarray, *, min_gap: int = 12, topk: int = 5,
                    min_sim: float = 0.45, sim_tol: float = 0.05,
                    max_pairs: int = 240) -> list[dict]:
    """余弦相似度找远邻候选。返回 [{i, j, sim}]，i < j，排除时间邻域。

    只看绝对相似度是不够的：慢速行走时隔 12 帧的两帧仍然重叠七成，全收下来
    等于把"稳定重叠"冒充成"回到原地"。所以每个帧的阈值改成"自己和下一帧的
    相似度再压低一点"——比相邻帧还像的远邻才有资格叫回环。
    """
    n = len(sig)
    if n <= min_gap + 1:
        return []
    sim = sig @ sig.T
    # 邻域基线取 ±1/±2 的中位数，而不是最大：紧挨着"重现点"的那一帧，它和下一帧
    # 的相似度会突然掉下来（下一帧已经跳到别处了），用最大值会把门槛拉低、放进垃圾
    base = np.ones(n, np.float64)
    for i in range(n):
        vals = sorted(sim[i, j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < n)
        if vals:
            base[i] = vals[len(vals) // 2]
    thr = np.maximum(min_sim, base - sim_tol)
    cand: list[dict] = []
    for i in range(n):
        row = sim[i].copy()
        row[max(0, i - min_gap): min(n, i + min_gap + 1)] = -2.0   # 时间邻域不算回环
        k = min(topk, n - 1)
        idx = np.argpartition(-row, k - 1)[:k]
        for j in idx:
            if row[j] < thr[i]:
                continue
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            cand.append({"i": a, "j": b, "sim": float(sim[a, b]),
                         "thr": round(float(min(thr[i], thr[int(j)])), 3)})
    uniq: dict[tuple[int, int], dict] = {}
    for c in cand:
        key = (c["i"], c["j"])
        if key not in uniq or c["sim"] > uniq[key]["sim"]:
            uniq[key] = c
    return sorted(uniq.values(), key=lambda c: -c["sim"])[:max_pairs]


def _orb(gray: np.ndarray, nfeatures: int):
    orb = cv2.ORB_create(nfeatures=nfeatures, fastThreshold=15)
    kps, desc = orb.detectAndCompute(gray, None)
    if desc is None or len(kps) < 30:
        return None, None
    return np.float32([k.pt for k in kps]), desc


def verify_pair(gray_a: np.ndarray, gray_b: np.ndarray, *, nfeatures: int = 1200,
                min_inliers: int = 18, min_ratio: float = 0.25) -> dict:
    """ORB 匹配 + 基础矩阵 RANSAC。内点像素留着，后面要量极线残差。"""
    pa, da = _orb(gray_a, nfeatures)
    pb, db = _orb(gray_b, nfeatures)
    empty = {"ok": False, "raw": 0, "inliers": 0, "ratio": 0.0, "model": None,
             "pts_a": None, "pts_b": None}
    if da is None or db is None:
        return empty
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    try:
        knn = bf.knnMatch(da, db, k=2)
    except cv2.error:
        return empty
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < min_inliers:
        return {**empty, "raw": len(good), "ratio": len(good) / max(len(da), 1)}
    src = np.float32([pa[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst = np.float32([pb[m.trainIdx] for m in good]).reshape(-1, 1, 2)
    best = {**empty, "raw": len(good), "ratio": len(good) / max(len(da), 1)}
    for name, fn, thr in (("essential", cv2.findFundamentalMat, 1.5),
                          ("homography", cv2.findHomography, 4.0)):
        try:
            flag = cv2.FM_RANSAC if name == "essential" else cv2.RANSAC
            m, mask = fn(src, dst, flag, thr, 0.995)
        except cv2.error:
            continue
        if mask is None:
            continue
        inl = int(np.count_nonzero(mask))
        if inl > best["inliers"]:
            sel = mask.ravel().astype(bool)
            best = {"ok": inl >= min_inliers and inl / max(len(good), 1) >= min_ratio,
                    "raw": len(good), "inliers": inl, "ratio": inl / max(len(good), 1),
                    "model": name, "pts_a": src[sel].reshape(-1, 2),
                    "pts_b": dst[sel].reshape(-1, 2)}
        if best["ok"]:
            break
    return best


def detect(frames: list[dict], frames_dir: str | Path, *, min_gap: int = 12, topk: int = 5,
           min_sim: float = 0.45, sim_tol: float = 0.05, nfeatures: int = 1200,
           min_inliers: int = 18, max_pairs: int = 240) -> dict:
    """找候选 -> 几何验证。返回验过的回环对（局部帧序号）。"""
    frames_dir = Path(frames_dir)
    sig = signatures(frames, frames_dir)
    cand = find_candidates(sig, min_gap=min_gap, topk=topk, min_sim=min_sim,
                           sim_tol=sim_tol, max_pairs=max_pairs)
    if not cand:
        return {"pairs": [], "candidates": 0, "verified": 0}
    cache: dict[int, np.ndarray] = {}
    for c in cand:
        for k in (c["i"], c["j"]):
            if k not in cache:
                cache[k] = _read_gray(frames_dir / frames[k]["file"])
    keep = []
    for c in cand:
        ga, gb = cache.get(c["i"]), cache.get(c["j"])
        if ga is None or gb is None:
            continue
        v = verify_pair(ga, gb, nfeatures=nfeatures, min_inliers=min_inliers)
        if v["ok"]:
            keep.append({"i": c["i"], "j": c["j"], "sim": round(c["sim"], 3),
                         "inliers": v["inliers"], "ratio": round(v["ratio"], 3),
                         "model": v["model"], "pts_a": v["pts_a"], "pts_b": v["pts_b"]})
    log(f"loop: {len(cand)} appearance candidates -> {len(keep)} geometrically verified")
    return {"pairs": keep, "candidates": len(cand), "verified": len(keep)}


def write_match_list(path: str | Path, names: list[str], pairs: list[tuple[int, int]]) -> Path:
    """COLMAP 的 match_list 格式：一行一对图像名。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for i, j in pairs:
            fh.write(f"{names[i]} {names[j]}\n")
    return path


def _essential(R_i, t_i, R_j, t_j) -> np.ndarray:
    """由两个相机位姿反推 x_j^T E x_i = 0 的 E，平移取单位长度（极线距离与尺度无关）。"""
    R = np.asarray(R_j, float) @ np.asarray(R_i, float).T
    t = np.asarray(t_j, float) - R @ np.asarray(t_i, float)
    n = float(np.linalg.norm(t))
    t = t / n if n > 1e-12 else t
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]], float)
    return tx @ R


def _sampson_px(E: np.ndarray, xa: np.ndarray, xb: np.ndarray, K: np.ndarray) -> np.ndarray:
    """一阶（Sampson）极线距离，单位像素。

    E 作用在归一化坐标（x = K^-1 u）上，像素坐标必须先过内参；否则相当于拿
    一个错的内参去判极线，残差会整体虚高成几十上百像素。
    """
    Kinv = np.linalg.inv(np.asarray(K, float))
    f = 0.5 * (float(K[0, 0]) + float(K[1, 1]))

    def _norm(pts):
        u = np.hstack([pts, np.ones((len(pts), 1))]).astype(np.float64)
        x = u @ Kinv.T
        return x / np.maximum(x[:, 2:3], 1e-12)

    x1, x2 = _norm(xa), _norm(xb)
    Ex1 = x1 @ E.T
    Etx2 = x2 @ E
    num = np.einsum("ij,ij->i", x2, Ex1) ** 2
    den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return f * np.sqrt(num / np.maximum(den, 1e-12))


def closure_stats(cameras: list[dict], pairs: list[dict], K: np.ndarray | None = None) -> dict:
    """闭合残差：用重建出的位姿算这对帧应有的极线几何，量匹配点的偏离。

    位姿自洽时匹配点会贴着极线（等于特征噪声），位姿漂了极线就对不上，这个数
    会跳到几十像素。不需要观测像素表，也不会自证。
    """
    if K is None:
        K = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1]])
    K = np.asarray(K, float)
    cam = {int(c["frame"]): c for c in cameras}
    rows, allp = [], []
    for p in pairs:
        i, j = int(p["i"]), int(p["j"])
        if i not in cam or j not in cam or p.get("pts_a") is None:
            rows.append({"i": i, "j": j, "inliers": p.get("inliers"), "px": None})
            continue
        E = _essential(cam[i]["R"], cam[i]["t"], cam[j]["R"], cam[j]["t"])
        d = _sampson_px(E, p["pts_a"], p["pts_b"], K)
        med = float(np.median(d))
        rows.append({"i": i, "j": j, "inliers": p.get("inliers"),
                     "px": round(med, 2), "p90": round(float(np.percentile(d, 90)), 2)})
        allp.append(med)
    return {"pairs": len(pairs), "scored": len(allp),
            "median_px": round(float(np.median(allp)), 2) if allp else None,
            "p90_px": round(float(np.percentile(allp, 90)), 2) if allp else None,
            "max_px": round(float(np.max(allp)), 2) if allp else None,
            "per_pair": rows}
