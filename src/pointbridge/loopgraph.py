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
    # 只有 2 帧被钉住时基线只有 1 条，尺度"离散度"恒等于 0——看着完美，其实毫无
    # 冗余。所以额外给一个置信度：钉住的帧越多越可信，2 帧记 0。
    red = max(0, len(ratios) - 1)
    confidence = red / (red + 1.0)
    return {"a": None, "b": None, "type": "loop", "R": R, "s": s, "t": t,
            "pnp_frames": len(poses), "pairs": used, "poses": poses,
            "scale_spread": round(spread, 4),
            "baselines": len(ratios), "confidence": round(float(confidence), 3),
            "fit_px": round(float(np.mean([p["inliers"] for p in used])), 1)}


# ----------------------------------------------------------------------------
# 多窗口：环上闭合
# 三条边两两独立估出来，绕着三角走一圈应该回到原点。回不到就说明至少有一条边
# 是坏的——单看每条边的残差都合格，问题只在环上才暴露。所以这里做两件事：
# 量每一圈的不闭合（尺度、旋转、平移三项），并且用"去掉这条边、靠另外两条走"
# 的对照来指认是哪一条坏了。

def inverse(e: dict) -> dict:
    """把 X_a = s R X_b + t 反过来写成 X_b = s' R' X_a + t'。"""
    R = np.asarray(e["R"], float).T
    s = 1.0 / float(e["s"])
    return {"R": R, "s": s, "t": -s * (R @ np.asarray(e["t"], float))}


def compose(first: dict, second: dict) -> dict:
    """先走 first 再走 second（x = second(first(x))）。"""
    s = float(first["s"]) * float(second["s"])
    R = np.asarray(second["R"], float) @ np.asarray(first["R"], float)
    t = float(second["s"]) * (np.asarray(second["R"], float) @ np.asarray(first["t"], float)) \
        + np.asarray(second["t"], float)
    return {"R": R, "s": s, "t": t}


def _rot_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    M = np.asarray(R1, float) @ np.asarray(R2, float).T
    return float(np.degrees(np.arccos(np.clip((np.trace(M) - 1) / 2, -1, 1))))


def _mapping(edges: list[dict]) -> dict[tuple[int, int], dict]:
    """(u, v) -> 把 v 系坐标映到 u 系的变换；边内部统一存成 a<b 的 b->a。"""
    out = {}
    for e in edges:
        a, b = int(e["a"]), int(e["b"])
        out[(a, b)] = e                       # b -> a
        out[(b, a)] = inverse(e)              # a -> b
    return out


def find_cycles(edges: list[dict], *, max_len: int = 10,
                max_cycles: int = 64) -> list[list[int]]:
    """枚举窗口图上的简单环（不只是三角）。

    以最小节点为起点、只往编号更大的节点走，保证每个环只出现一次；``max_len``
    限制环长——长链绕回来的环很容易在稀疏图上爆炸，超过 64 个环就停，够用即可。
    """
    adj: dict[int, list[int]] = {}
    for e in edges:
        a, b = int(e["a"]), int(e["b"])
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    for k in adj:
        adj[k] = sorted(set(adj[k]))
    nodes = sorted(adj)
    cycles: list[list[int]] = []
    seen: set[frozenset] = set()

    def walk(start: int, v: int, path: list[int]) -> None:
        if len(cycles) >= max_cycles:
            return
        for w in adj.get(v, []):
            if w == start and len(path) >= 3:
                # 从起点出发的两个方向会各走一遍同一个环，按节点集合去重
                key = frozenset(path)
                if key not in seen:
                    seen.add(key)
                    cycles.append(list(path))
            elif w > start and w not in path and len(path) < max_len:
                path.append(w)
                walk(start, w, path)
                path.pop()

    for s in nodes:
        walk(s, s, [s])
        if len(cycles) >= max_cycles:
            break
    return cycles


def cycle_check(edges: list[dict], diag: float | None = None, *,
                max_deg: float = 2.0, max_scale_pct: float = 3.0,
                max_trans_pct: float = 4.0, max_len: int = 10) -> dict:
    """在窗口图上枚举所有简单环（三角、四边、直到 max_len），量不闭合，并指认最可疑的边。

    每个环给出三类偏差：绕一圈的尺度（应回到 1）、旋转（应回到单位阵）、
    平移（应回到 0，按场景对角线归一）。都通过才算整体一致。

    `diag` 可以传 None——各块的局部尺度互不相同，世界系对角线此时还没算出来；
    这种情况下平移项按环上各边平移量之和归一，得到一个无量纲的偏差百分比。
    """
    m = _mapping(edges)
    rows = []
    for nodes in find_cycles(edges, max_len=max_len):
        n = len(nodes)
        # 每一步 v_k -> v_{k+1}（最后一步回到 v_0）
        steps = [m[(nodes[k + 1], nodes[k])] for k in range(n - 1)]
        steps.append(m[(nodes[0], nodes[-1])])
        loop = steps[0]
        for st in steps[1:]:
            loop = compose(loop, st)
        ref = diag if diag else float(sum(np.linalg.norm(np.asarray(e["t"], float))
                                          for e in steps))
        scale_pct = abs(float(loop["s"]) - 1.0) * 100.0
        deg = _rot_deg(loop["R"], np.eye(3))
        trans_pct = float(np.linalg.norm(loop["t"])) / max(ref, 1e-9) * 100.0
        # 每条边走"剩下的边走一圈"的同向变换做对照。注意：只有尺度被掰歪时，
        # 环上各边的偏差是一模一样的（对称歧义），所以排序里再掺一个边的自证
        # 质量（PnP 尺度离散度）当 tie-break，别让纯几何把锅端平
        worst_side, worst_score = None, -1.0
        for p in range(n):
            rest = steps[p + 1:] + steps[:p]
            if not rest:
                continue
            alt = rest[0]
            for st in rest[1:]:
                alt = compose(alt, st)
            alt = inverse(alt)                     # 转成与第 p 步同向
            direct = steps[p]
            d_scale = abs(float(direct["s"]) / max(float(alt["s"]), 1e-9) - 1.0) * 100.0
            d_deg = _rot_deg(np.asarray(direct["R"], float), np.asarray(alt["R"], float))
            d_trans = float(np.linalg.norm(np.asarray(direct["t"], float)
                                           - np.asarray(alt["t"], float))) \
                / max(ref, 1e-9) * 100.0
            own = float(direct.get("scale_spread") or 0.0) * 100.0
            conf = float(direct.get("confidence", 1.0))
            score = (max(d_scale / max_scale_pct, d_deg / max_deg,
                         d_trans / max_trans_pct)
                     + 0.5 * own / max_scale_pct        # 自己离散度大 → 更可疑
                     + 0.6 * (1.0 - conf))              # 冗余不足（2 帧）→ 更可疑
            u, v = nodes[p], nodes[(p + 1) % n]
            if score > worst_score:
                worst_score, worst_side = score, (min(u, v), max(u, v))
        rows.append({"nodes": nodes, "len": n,
                     "a": nodes[0], "b": nodes[1], "c": nodes[2] if n > 2 else None,
                     "scale_pct": round(scale_pct, 3),
                     "rot_deg": round(deg, 3),
                     "trans_pct": round(trans_pct, 3),
                     "suspect": worst_side,
                     "score": round(float(worst_score), 3),
                     "ok": (scale_pct <= max_scale_pct and deg <= max_deg
                            and trans_pct <= max_trans_pct)})
    if not rows:
        return {"cycles": 0, "ok": None, "worst": None, "prune": None, "rows": []}
    bad = [r for r in rows if not r["ok"]]
    worst = max(rows, key=lambda r: max(r["scale_pct"] / max_scale_pct,
                                        r["rot_deg"] / max_deg,
                                        r["trans_pct"] / max_trans_pct))
    prune = None
    if bad:
        # 多圈同时坏时按"坏的程度"加权投票；同一圈里只投给它自己指认的那条
        votes: dict[tuple[int, int], float] = {}
        for r in bad:
            w = max(r["scale_pct"] / max_scale_pct, r["rot_deg"] / max_deg,
                    r["trans_pct"] / max_trans_pct)
            s = tuple(r["suspect"])
            votes[s] = votes.get(s, 0.0) + float(w)
        prune = max(votes, key=lambda k: votes[k])
    return {"cycles": len(rows), "ok": not bad, "worst": worst,
            "prune": list(prune) if prune else None, "rows": rows}
