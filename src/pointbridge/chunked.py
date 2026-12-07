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

from . import loopgraph, slam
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


def _edge_transform(common: list[int], cams_a: dict, cams_b: dict):
    """把块 b 的坐标变换到块 a：X_a = s * (R @ X_b) + t。"""
    R = _rotation_from_cameras(common, cams_a, cams_b)
    cen_a = {f: np.asarray(cams_a[f]["center"], float) for f in common}
    cen_b = {f: np.asarray(cams_b[f]["center"], float) for f in common}
    s, t = _scale_translation(common, R, cen_a, cen_b)
    return R, s, t


def _compose(prev: dict, R: np.ndarray, s: float, t: np.ndarray) -> dict:
    """父块位姿 ∘ 块间变换。"""
    return {"R": prev["R"] @ R,
            "s": prev["s"] * s,
            "t": prev["s"] * (prev["R"] @ t) + prev["t"]}


def _fit_placement(local: dict[int, np.ndarray], world: dict[int, np.ndarray],
                   cams_local: dict[int, np.ndarray], cams_world: dict[int, np.ndarray],
                   seed: dict) -> dict:
    """给定若干 (局部中心, 世界中心) 与相机朝向，用闭式解更新块的相似位姿。

    中心常常近似共线，纯 Umeyama 会把绕轴旋转算飞，所以旋转从相机朝向取，
    尺度取两两距离比的中位数，只有平移用均值——和块间单边估计同一套判据，
    只是这里同时吃进所有邻居的约束。
    """
    common = sorted(set(local) & set(world))
    if len(common) < 4:
        return seed
    M = np.mean(np.stack([cams_world[f].T @ cams_local[f] for f in common]), axis=0)
    u, _, vt = np.linalg.svd(M)
    R = u @ np.diag([1.0, 1.0, float(np.linalg.det(u @ vt))]) @ vt
    ratios = []
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            a, b = common[i], common[j]
            dw = float(np.linalg.norm(world[a] - world[b]))
            dl = float(np.linalg.norm(local[a] - local[b]))
            if dw > 1e-12 and dl > 1e-12:
                ratios.append(dw / dl)
    if ratios:
        s = float(np.median(ratios))
    else:
        s = seed["s"]
    t = np.mean([world[f] for f in common], axis=0) - s * (
        R @ np.mean([local[f] for f in common], axis=0))
    return {"R": R, "s": s, "t": t}


def _resid_frac(placed_a: dict, placed_b: dict, cams_a: dict, cams_b: dict,
                common: list[int], diag: float) -> float:
    """两块对同一批重叠帧给出的世界坐标差，按场景跨度归一化。"""
    pa = np.array([placed_a["s"] * (placed_a["R"] @ np.asarray(cams_a[f]["center"], float))
                   + placed_a["t"] for f in common])
    pb = np.array([placed_b["s"] * (placed_b["R"] @ np.asarray(cams_b[f]["center"], float))
                   + placed_b["t"] for f in common])
    resid = float(np.sqrt(np.mean(np.sum((pa - pb) ** 2, 1))))
    return resid, resid / max(diag, 1e-9)


def reconstruct(frames: list[dict], frames_dir: Path, K: np.ndarray, *,
                chunk: int = 60, overlap: int = 18, engine: str = "native",
                merge_voxel_frac: float = 0.008, max_align_resid_frac: float = 0.08,
                engine_fn=None, loop_global: dict | None = None,
                global_ba: bool = True, **sfm_kw) -> dict:
    """按窗口重建并合并成一个整体稀疏模型。

    engine_fn(frames_subset, frames_dir, K, **kw) -> dict，默认走 native SfM。
    loop_global 是回环检测在整个序列上的结果；块内对子喂给 COLMAP 当额外匹配，
    跨块对子由 PnP 解成图上的边（见 loopgraph.py）。
    """
    wins = chunk_windows(len(frames), chunk, overlap)
    log(f"chunked: {len(frames)} frames -> {len(wins)} windows "
        f"({[len(w) for w in wins]}), engine {engine}")

    piece = engine_fn or (lambda f, d, k, **kw: slam.reconstruct(f, d, k, **kw))
    order = {frames[i]["id"] if "id" in frames[i] else i: i for i in range(len(frames))}
    lg = list((loop_global or {}).get("pairs") or [])

    chunks = []
    for wi, win in enumerate(wins):
        sub = [frames[i] for i in win]
        log(f"  window {wi}: frames {win[0]}..{win[-1]} ({len(win)} keyframes)")
        kw = dict(sfm_kw)
        if lg and engine_fn is not None:
            # 块内回环对：这两帧都在本窗口内，交给 COLMAP 当额外匹配
            names_sub = {f["file"] for f in sub}
            lp = [(frames[p["i"]]["file"], frames[p["j"]]["file"]) for p in lg
                  if frames[p["i"]]["file"] in names_sub and frames[p["j"]]["file"] in names_sub]
            if lp:
                kw["loop_pairs"] = lp
                log(f"  window {wi}: {len(lp)} intra-window loop pairs -> colmap")
        try:
            out = piece(sub, frames_dir, K, **kw)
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

    # ---------------- 块间图：任意两块只要共享 ≥4 个注册帧就有相对相似变换
    cams_by = [{c["frame"]: c for c in ch["out"]["cameras"]} for ch in ok]
    edges = []
    for a in range(len(ok)):
        for b in range(a + 1, len(ok)):
            common = sorted(set(cams_by[a]) & set(cams_by[b]))
            if len(common) < 4:
                continue
            R, s, t = _edge_transform(common, cams_by[a], cams_by[b])
            edges.append({"a": a, "b": b, "common": common, "R": R, "s": float(s), "t": t})
    log(f"chunked graph: {len(ok)} windows, {len(edges)} edges with shared frames")

    # ---------------- 跨窗口回环边：没有共享帧，靠 PnP 把散块接起来
    # 两个窗口若有一帧以上互相看见（回环检测认出来的重访），用 PnP 把 B 的帧钉到
    # A 的点上；两帧以上的基线差给出尺度，得到一条完整的 Sim3 边。解不出来就不加边，
    # 绝不拿半个变换凑数。
    loop_edges = []
    if lg:
        win_of = {f: k for k, ch in enumerate(ok) for f in ch["win"]}
        cross: dict[tuple[int, int], list[dict]] = {}
        for p in lg:
            ka, kb = win_of.get(p["i"]), win_of.get(p["j"])
            if ka is None or kb is None or ka == kb:
                continue
            a, b = (ka, kb) if ka < kb else (kb, ka)
            if set(cams_by[a]) & set(cams_by[b]):
                continue                       # 已有共享帧边，不必再造
            q = p if ka < kb else {**p, "i": p["j"], "j": p["i"],
                                   "pts_a": p["pts_b"], "pts_b": p["pts_a"]}
            cross.setdefault((a, b), []).append(q)
        for (a, b), pairs in sorted(cross.items()):
            e = loopgraph.estimate_edge(ok[a]["out"], ok[b]["out"], pairs, K)
            if not e:
                log(f"  loop edge {a}<->{b}: PnP could not fix a scale, skipped",
                    level="warn")
                continue
            e["a"], e["b"] = a, b
            e["pairs_count"] = len(pairs)
            loop_edges.append(e)
            edges.append(e)
            log(f"  loop edge {a}<->{b}: {e['pnp_frames']} bridged frames, "
                f"scale {e['s']:.3f} (spread {e['scale_spread'] * 100:.1f}%)")
    if loop_edges:
        log(f"chunked graph: +{len(loop_edges)} cross-window loop edges")

    # ---------------- 环上闭合：每条边单独看都可能合格，绕一圈不回来才是问题
    # 三块以上时，窗口之间的边组成环（三角、四边、长链绕回来的大环）。每条边都是
    # 独立估的，绕着环走一圈必须回到原点：尺度回到 1、旋转回到单位阵、平移回到 0。
    # 回不到就说明其中一条是坏的——用"去掉它、靠剩下的走一圈"的对照指认，砍掉它
    # 再看；最多砍 3 条，砍完还坏就照实报，不硬凑。
    cyc = loopgraph.cycle_check(edges)
    cycle_pruned = None
    pruned_rows = []
    for _ in range(3):
        if cyc["ok"] is not False or not cyc.get("prune"):
            break
        pr = tuple(int(v) for v in cyc["prune"])
        w = cyc["worst"] or {}
        log(f"  loop cycle {w.get('nodes')}: scale {w.get('scale_pct')}%, "
            f"rot {w.get('rot_deg')} deg, trans {w.get('trans_pct')}% -> "
            f"dropping edge {pr[0]}<->{pr[1]}", level="warn")
        edges = [e for e in edges if (int(e["a"]), int(e["b"])) != pr]
        loop_edges = [e for e in edges if e.get("type") == "loop"]
        pruned_rows.append({"edge": list(pr), "because": w.get("nodes"),
                            "scale_pct": w.get("scale_pct")})
        cyc = loopgraph.cycle_check(edges)
    if pruned_rows:
        cycle_pruned = {"edges": pruned_rows,
                        "note": "removed after failed cycle checks (best guess, not a proof)"}
    if cyc["cycles"] and cyc["ok"]:
        w = cyc["worst"]
        log(f"  loop cycles: {cyc['cycles']} (longest {w['len']} windows), worst "
            f"{w['nodes']}: scale {w['scale_pct']}%, rot {w['rot_deg']} deg, "
            f"trans {w['trans_pct']}% (consistent)")
    elif cyc["ok"] is False:
        w = cyc["worst"]
        log(f"  loop cycles still open after pruning: {cyc['cycles']} cycles, worst "
            f"{w['nodes']} scale {w['scale_pct']}% (reported, not hidden)", level="warn")

    # ---------------- 初始放置：第 0 块定义世界系，沿生成树传播
    adj: dict[int, list[dict]] = {i: [] for i in range(len(ok))}
    for e in edges:
        adj[e["a"]].append(e)
        adj[e["b"]].append(e)
    placed: dict[int, dict] = {0: {"R": np.eye(3), "s": 1.0, "t": np.zeros(3)}}
    queue = [0]
    while queue:
        i = queue.pop(0)
        for e in adj[i]:
            j = e["b"] if e["a"] == i else e["a"]
            if j in placed:
                continue
            if e["a"] == i:                        # X_i = s (R X_j) + t
                placed[j] = _compose(placed[i], e["R"], e["s"], e["t"])
            else:                                  # 反向：X_j = s' R' (X_i - t') 形式
                Rinv = e["R"].T
                placed[j] = _compose(placed[i], Rinv, 1.0 / e["s"],
                                     -(1.0 / e["s"]) * (Rinv @ e["t"]))
            queue.append(j)
    if not placed:
        raise RuntimeError("no chunk could be placed in the world frame")

    # ---------------- 全局一致性：每个块同时吃进所有邻居的重叠约束
    # 链式串接时第 k 块的误差已经累积了 k 层；这里让每块对着所有邻居重解一次，
    # 误差被摊到整张图上，跑几轮即收敛（Gauss-Seidel）。
    iters = 0
    for it in range(8):
        iters = it + 1
        for k in sorted(placed):
            if k == 0:
                continue
            loc: dict[int, np.ndarray] = {}
            wr: dict[int, np.ndarray] = {}
            rot_l: dict[int, np.ndarray] = {}
            rot_w: dict[int, np.ndarray] = {}
            for e in adj[k]:
                j = e["b"] if e["a"] == k else e["a"]
                if j not in placed or j not in adj[k]:
                    continue
                pj = placed[j]
                if e.get("type") == "loop":
                    # 回环边没有共享帧，约束是"某个被 PnP 钉住的帧"：把它的期望
                    # 世界位姿从对端块的放置推过来，让本块同时吃进这条约束
                    for jf, pose in e["poses"].items():
                        if jf not in cams_by[k]:
                            continue
                        c_local = np.asarray(cams_by[k][jf]["center"], float)
                        if e["a"] == k:
                            # k 是 A 侧：jf 属于 B 侧，注意这里不会命中
                            continue
                        from_a = e["s"] * (e["R"] @ c_local) + e["t"]
                        loc[jf] = c_local
                        wr[jf] = pj["s"] * (pj["R"] @ from_a) + pj["t"]
                        rot_l[jf] = np.asarray(cams_by[k][jf]["R"], float)
                        rot_w[jf] = pose["R"] @ pj["R"].T
                    continue
                for f in e["common"]:
                    if f not in cams_by[k]:
                        continue
                    loc[f] = np.asarray(cams_by[k][f]["center"], float)
                    wr[f] = pj["s"] * (pj["R"] @ np.asarray(cams_by[j][f]["center"], float)) + pj["t"]
                    rot_l[f] = np.asarray(cams_by[k][f]["R"], float)
                    rot_w[f] = np.asarray(cams_by[j][f]["R"], float) @ pj["R"].T
            if len(loc) < 4:
                continue
            placed[k] = _fit_placement(loc, wr, rot_l, rot_w, placed[k])

    # ---------------- 一致性报告：每条边独立验收，不合格的块整块剔除
    centres = np.array([p["s"] * (p["R"] @ np.asarray(c["center"], float)) + p["t"]
                        for k, p in placed.items() for c in ok[k]["out"]["cameras"]], float)
    diag = float(np.linalg.norm(np.percentile(centres, 95, 0) - np.percentile(centres, 5, 0))) or 1.0
    edge_rows = []
    for e in edges:
        a, b = e["a"], e["b"]
        if a not in placed or b not in placed:
            continue
        if e.get("type") == "loop":
            # 回环边：同一个被 PnP 钉住的帧，从 A 侧推过来的世界坐标 vs 从 B 侧推过来的
            diffs = []
            for jf in e["poses"]:
                cB = np.asarray(cams_by[b][jf]["center"], float)
                cA = e["s"] * (e["R"] @ cB) + e["t"]
                wa = placed[a]["s"] * (placed[a]["R"] @ cA) + placed[a]["t"]
                wb = placed[b]["s"] * (placed[b]["R"] @ cB) + placed[b]["t"]
                diffs.append(wa - wb)
            resid = float(np.sqrt(np.mean(np.sum(np.square(diffs), 1))))
            edge_rows.append({"a": a, "b": b, "n": len(diffs), "type": "loop",
                              "resid": round(resid, 4),
                              "rel": round(resid / max(diag, 1e-9), 4)})
            continue
        resid, rel = _resid_frac(placed[a], placed[b], cams_by[a], cams_by[b],
                                 e["common"], diag)
        edge_rows.append({"a": a, "b": b, "n": len(e["common"]), "type": "shared",
                          "resid": round(resid, 4), "rel": round(float(rel), 4)})

    best_rel: dict[int, float] = {k: 9.9 for k in placed}
    for row in edge_rows:
        for k in (row["a"], row["b"]):
            best_rel[k] = min(best_rel.get(k, 9.9), row["rel"])
    dropped = [k for k in placed if k != 0 and best_rel.get(k, 9.9) > max_align_resid_frac]
    for k in dropped:
        log(f"  window {ok[k]['win'][0]}..{ok[k]['win'][-1]}: best edge residual "
            f"{best_rel[k] * 100:.1f}% > {max_align_resid_frac * 100:.0f}%: dropped",
            level="warn")
    for row in edge_rows:
        kind = "loop" if row.get("type") == "loop" else "shared"
        unit = "bridged frames" if kind == "loop" else "shared frames"
        log(f"  edge {ok[row['a']]['win'][0]}<->{ok[row['b']]['win'][0]} [{kind}]: "
            f"{row['n']} {unit}, residual {row['resid']:.4f} su "
            f"({row['rel'] * 100:.1f}%)")

    use = [k for k in sorted(placed) if k not in dropped]

    # ---------------- 合并
    all_cams, P, C, E, T, OP, OF, XY = [], [], [], [], [], [], [], []
    off = 0
    for k in use:
        pl = placed[k]
        cams = _transform_cameras(ok[k]["out"]["cameras"], pl["R"], pl["s"], pl["t"])
        all_cams.extend(cams)
        o = ok[k]["out"]
        pts = _transform_points(np.asarray(o["points"], float), pl["R"], pl["s"], pl["t"])
        n = len(pts)
        P.append(pts)
        C.append(np.asarray(o["colors"], np.uint8))
        E.append(np.asarray(o["errors"], float))
        T.append(np.asarray(o["track_len"], np.int32))
        OP.append(np.asarray(o["obs_pid"], np.int64) + off)
        OF.append(np.asarray(o["obs_frame"], np.int32))
        XY.append(np.asarray(o["obs_xy"], np.float32) if "obs_xy" in o
                  else np.zeros((len(o["obs_pid"]), 2), np.float32))
        off += n

    P = np.vstack(P) if P else np.zeros((0, 3))
    C = np.vstack(C) if C else np.zeros((0, 3), np.uint8)
    E = np.concatenate(E) if E else np.zeros(0)
    T = np.concatenate(T) if T else np.zeros(0, np.int32)
    OP = np.concatenate(OP) if OP else np.zeros(0, np.int64)
    OF = np.concatenate(OF) if OF else np.zeros(0, np.int32)
    XY = np.vstack(XY) if XY else np.zeros((0, 2), np.float32)
    has_xy = bool(len(XY)) and float(np.abs(XY).max()) > 0
    n_merged = len(P)

    # 重叠区域同一物理点会被两块各建一次，按体素去重（保留误差最小的那次代表）
    if len(P) and merge_voxel_frac > 0:
        diag = float(np.linalg.norm(np.percentile(P, 95, 0) - np.percentile(P, 5, 0))) or 1.0
        voxel = max(1e-6, merge_voxel_frac * diag)
        P, C, E, T, OP, OF, XY2 = _voxel_dedup(P, C, E, T, OP, OF, voxel, XY)
        XY = XY2 if XY2 is not None else np.zeros((0, 2), np.float32)
        log(f"chunked merge: {n_merged} -> {len(P)} points after {voxel:.3f} su dedup")

    # 重叠帧会在相邻两块里各注册一次，同一帧只留观测最多的那个位姿
    if len(all_cams) > len({c["frame"] for c in all_cams}):
        n_before = len(all_cams)
        all_cams = _dedup_cameras(all_cams)
        log(f"chunked merge: {n_before} -> {len(all_cams)} cameras after frame dedup")
    all_cams.sort(key=lambda c: c["frame"])

    # ---------------- 全局位姿精修：点不动，只让所有相机对着同一批点再对齐一次
    # 分块的局部 BA 各管各的窗口，合并时的高斯-赛德尔只保证相机中心对得上；这里
    # 直接把"重投影误差"当目标函数再优化一遍相机位姿（没有新的尺度自由度，不会
    # 把已经锚定的米制尺度搞坏）。误差不变小就丢弃，保留原结果。
    if __import__("os").environ.get("PB_DUMP_BA"):          # 调试用：现场存一份合并后的观测
        np.savez("ba_dump.npz", P=P, OP=OP, OF=OF, XY=XY, K=K)
    gba_stats = None
    if has_xy and global_ba:
        from . import gba
        all_cams, gba_stats = gba.pose_only_ba(all_cams, P, OP, OF, XY, K)
        all_cams.sort(key=lambda c: c["frame"])

    # ---------------- 回环：合并后用全局位姿复算极线残差
    # 块内回环对已经进了 COLMAP 的匹配，跨块回环对已经成了图上的边；这里统一用
    # 合并后的位姿量一遍"这些重访到底闭没闭上"，作为交付时的验收数字。
    loop_pairs, loop_cand, loop_ver, loop_per_chunk = [], 0, 0, []
    if loop_global:
        loop_cand = int(loop_global.get("candidates", 0))
        loop_ver = int(loop_global.get("verified", 0))
        for p in lg:
            loop_pairs.append({"i": int(p["i"]), "j": int(p["j"]),
                               "inliers": p.get("inliers"), "sim": p.get("sim"),
                               "pts_a": p.get("pts_a"), "pts_b": p.get("pts_b")})
    loop_stats = None
    if loop_pairs and loop_ver:
        from . import loop as _loop
        css = _loop.closure_stats(all_cams, loop_pairs, K)
        loop_stats = {"candidates": loop_cand, "verified": loop_ver,
                      "scored": css["scored"], "median_px": css["median_px"],
                      "p90_px": css["p90_px"], "max_px": css["max_px"],
                      "cross_edges": len(loop_edges),
                      "bridged_frames": int(sum(e["pnp_frames"] for e in loop_edges)),
                      "per_pair": [{k: r[k] for k in ("i", "j", "inliers", "px") if k in r}
                                   for r in css["per_pair"][:40]]}
        log(f"loop closure: {loop_ver} verified pairs ({len(loop_edges)} cross-window edges), "
            f"median epipolar {css['median_px']} px / p90 {css['p90_px']} px")
    elif loop_cand:
        loop_stats = {"candidates": loop_cand, "verified": loop_ver, "scored": 0,
                      "median_px": None, "p90_px": None, "max_px": None,
                      "cross_edges": 0, "per_pair": []}

    st = {"engine": f"chunked-{engine}", "registered": len(all_cams),
          "frames": len(frames), "points": int(len(P)),
          "median": float(np.median(E)) if len(E) else 99.0,
          "mean_track_len": float(T.mean()) if len(T) else 0.0,
          "fraction_track3plus": float((T >= 3).mean()) if len(T) else 0.0,
          "retired": 0, "tracks": int(len(P)),
          "chunks": len(wins), "chunks_used": len(use),
          "points_merged_raw": int(n_merged),
          "chunk_edges": edge_rows, "graph_iterations": int(iters),
          "max_edge_resid_frac": round(float(max((r["rel"] for r in edge_rows), default=0.0)), 4),
          "align_residuals": [round(float(r["rel"]), 4) for r in edge_rows]}
    if gba_stats:
        st["global_ba"] = gba_stats
    if cyc["cycles"] or cycle_pruned:
        st["loop_cycle"] = {"cycles": cyc["cycles"], "ok": cyc["ok"],
                            "worst": cyc["worst"], "pruned": cycle_pruned,
                            "rows": cyc["rows"]}
    if loop_stats:
        st["loop"] = loop_stats
    log(f"chunked result: {len(P)} points / {len(all_cams)} cameras from "
        f"{len(use)}/{len(wins)} windows, median reproj {st['median']:.2f} px, "
        f"worst edge residual {st['max_edge_resid_frac'] * 100:.1f}%")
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


def _voxel_dedup(P, C, E, T, OP, OF, voxel: float, XY=None):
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
    XY2 = None
    if XY is not None and len(XY):
        # 观测被剔过两轮（无效点、重复观测），逐观测的量必须跟着同一组掩码走，
        # 否则 XY 和 (OP, OF) 会错位——v0.10.0 第一版就栽在这儿：全局 BA 读到的
        # 是别人的像素坐标，报出 276 px 的"重投影误差"，优化出来的位姿其实是
        # 在拟合错配的观测。
        XY2 = XY[obs_mask][first]
    return P[rep], C[rep], E[rep], T2, OP2, OF2, XY2
