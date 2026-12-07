"""Point-cloud operations: filtering, normals, planes, clustering, voxelisation.

Everything is numpy/scipy so the tool stays installable without Open3D.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def bounds(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return P.min(0), P.max(0)


def core_bounds(P: np.ndarray, trim: float = 1.0, iters: int = 3, pad: float = 0.06):
    """Iterative percentile trimming: the dense core of the cloud, padded a little.

    A handful of far triangulations can otherwise define the scene extent, the
    floor height and the occupancy grid, which is exactly how a 9 m room ends
    up 40 m wide.
    """
    sel = np.asarray(P, float)
    for _ in range(iters):
        if len(sel) < 20:
            break
        for a in range(3):
            lo, hi = np.percentile(sel[:, a], [trim, 100.0 - trim])
            if hi - lo < 1e-9:
                continue
            sel = sel[(sel[:, a] >= lo) & (sel[:, a] <= hi)]
    lo, hi = sel.min(0), sel.max(0)
    span = hi - lo
    return lo - pad * span, hi + pad * span


def voxel_downsample(P: np.ndarray, colors: np.ndarray | None, voxel: float):
    """Keep one representative (mean position, mean colour) per voxel."""
    if len(P) == 0:
        return P, colors
    keys = np.floor(P / voxel).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    Pc = np.zeros((len(uniq), 3))
    for a in range(3):
        Pc[:, a] = np.bincount(inv, weights=P[:, a], minlength=len(uniq)) / counts
    if colors is None:
        return Pc, None
    Cc = np.zeros((len(uniq), 3), np.uint8)
    for a in range(3):
        Cc[:, a] = (np.bincount(inv, weights=colors[:, a].astype(float),
                                minlength=len(uniq)) / counts).round().astype(np.uint8)
    return Pc, Cc


def statistical_outliers(P: np.ndarray, k: int = 12, std_ratio: float = 1.5) -> np.ndarray:
    """True = keep. Removes points whose mean neighbour distance is an outlier."""
    if len(P) < k + 2:
        return np.ones(len(P), bool)
    tree = cKDTree(P)
    d, _ = tree.query(P, k=min(k + 1, len(P)))
    mean_d = d[:, 1:].mean(1)
    mu = mean_d.mean()
    sigma = mean_d.std()
    return mean_d <= mu + std_ratio * sigma


def estimate_normals(P: np.ndarray, k: int = 16) -> np.ndarray:
    if len(P) < 4:
        return np.zeros_like(P) + np.array([0.0, 0.0, 1.0])
    tree = cKDTree(P)
    kk = min(k + 1, len(P))
    _, idx = tree.query(P, k=kk)
    nb = P[idx[:, 1:]]                      # (N, k, 3)
    nb = nb - nb.mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb) / max(kk - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    n = vecs[:, :, 0]
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def ransac_plane(P: np.ndarray, thresh: float, iters: int = 600, seed: int = 0,
                 min_inliers: int = 0):
    """Return (normal, d, mask) for the largest plane n.X = d, or (None, None, None)."""
    if len(P) < 3:
        return None, None, None
    rng = np.random.default_rng(seed)
    best_mask, best_n, best_d = None, None, None
    best_cost = -1
    for _ in range(iters):
        idx = rng.choice(len(P), 3, replace=False)
        p0, p1, p2 = P[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        d = float(n @ p0)
        dist = np.abs(P @ n - d)
        mask = dist < thresh
        cnt = int(mask.sum())
        if cnt > best_cost:
            best_cost = cnt
            best_mask, best_n, best_d = mask, n, d
    if best_mask is None or best_cost < max(3, min_inliers):
        return None, None, None
    # least-squares refinement on the inliers
    Qi = P[best_mask]
    c = Qi.mean(0)
    _, _, Vt = np.linalg.svd(Qi - c)
    n = Vt[-1]
    if n @ best_n < 0:
        n = -n
    d = float(n @ c)
    mask = np.abs(P @ n - d) < thresh
    return n, d, mask


def cluster(P: np.ndarray, eps: float, min_points: int = 30) -> list[np.ndarray]:
    """Simple radius-graph connected components (DBSCAN-like, single linkage)."""
    if len(P) < min_points:
        return []
    tree = cKDTree(P)
    pairs = tree.query_pairs(eps, output_type="ndarray")
    parent = np.arange(len(P))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    roots = np.array([find(i) for i in range(len(P))])
    labels, counts = np.unique(roots, return_counts=True)
    out = []
    for lab, cnt in zip(labels, counts):
        if cnt >= min_points:
            out.append(np.flatnonzero(roots == lab))
    return out


def voxel_occupancy(P: np.ndarray, voxel: float, origin: np.ndarray, shape: tuple[int, int, int],
                    colors: np.ndarray | None = None):
    """Accumulate point hits into a dense voxel grid (count + colour)."""
    idx = np.floor((P - origin) / voxel).astype(np.int64)
    dims = np.array(shape)
    valid = np.all((idx >= 0) & (idx < dims), axis=1)
    idx = idx[valid]
    hits = np.zeros(shape, np.int32)
    np.add.at(hits, (idx[:, 0], idx[:, 1], idx[:, 2]), 1)
    cr = np.zeros(shape, np.float32)
    cg = np.zeros(shape, np.float32)
    cb = np.zeros(shape, np.float32)
    if colors is not None and colors.shape[0] == len(valid):
        cols = colors[valid].astype(np.float32)
        np.add.at(cr, (idx[:, 0], idx[:, 1], idx[:, 2]), cols[:, 0])
        np.add.at(cg, (idx[:, 0], idx[:, 1], idx[:, 2]), cols[:, 1])
        np.add.at(cb, (idx[:, 0], idx[:, 1], idx[:, 2]), cols[:, 2])
    return hits, (cr, cg, cb)


def dda_voxels(a: np.ndarray, b: np.ndarray, origin: np.ndarray, voxel: float,
               shape: tuple[int, int, int]) -> np.ndarray:
    """Voxel indices crossed by the segment a->b (Amanatides-Woo style)."""
    o = origin
    lo = np.zeros(3, np.int64)
    hi = np.array(shape) - 1
    a_idx = np.floor((a - o) / voxel).astype(np.int64)
    b_idx = np.floor((b - o) / voxel).astype(np.int64)
    step = np.sign(b - a).astype(np.int64)
    d = (b - a)
    tmax = np.full(3, np.inf)
    tdelta = np.full(3, np.inf)
    for ax in range(3):
        if abs(d[ax]) < 1e-12:
            continue
        # distance along segment to the next voxel boundary
        boundary = o[ax] + (a_idx[ax] + (1 if step[ax] > 0 else 0)) * voxel
        tmax[ax] = (boundary - a[ax]) / d[ax]
        tdelta[ax] = voxel / abs(d[ax])
    out = []
    idx = a_idx.copy()
    for _ in range(512):
        out.append(idx.copy())
        ax = int(np.argmin(tmax))
        if tmax[ax] > 1.0:
            break
        idx[ax] += step[ax]
        tmax[ax] += tdelta[ax]
    idxs = np.asarray(out)
    ok = np.all((idxs >= lo) & (idxs <= hi), axis=1)
    return idxs[ok]

def parallax_filter(P: np.ndarray, obs_pid: np.ndarray, obs_frame: np.ndarray,
                    centers: dict, *, min_deg: float = 1.0,
                    max_error: float = 3.0, errors: np.ndarray | None = None,
                    min_track: int = 2) -> np.ndarray:
    """Mask of points whose observations subtend a usable angle.

    Triangulated points seen along (nearly) one ray have a depth that is set by
    noise rather than by parallax; those are the stray points that inflate the
    scene extent and pull the floor plan apart. A point is kept when the widest
    angle between any two of its viewing rays is >= `min_deg`, it has at least
    `min_track` registered views and its reprojection error is acceptable.
    """
    P = np.asarray(P, float)
    pid = np.asarray(obs_pid, np.int64)
    fidx = np.asarray(obs_frame, np.int64)
    keep = np.zeros(len(P), bool)
    if len(P) == 0 or len(pid) == 0:
        return keep
    C = np.array([centers[int(f)] for f in fidx], float)
    D = P[pid] - C
    nd = np.linalg.norm(D, axis=1)
    D = D / np.maximum(nd[:, None], 1e-9)
    order = np.argsort(pid, kind="stable")
    pid_s, boundaries = pid[order], np.flatnonzero(np.diff(pid[order])) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(pid_s)]))
    cos_floor = float(np.cos(np.radians(min_deg)))
    for a, b in zip(starts, ends):
        if b - a < min_track:
            continue
        p = pid_s[a]
        d = D[order[a:b]]
        # cos of the angle between every pair of rays; the minimum cosine is the
        # widest angle
        cos_min = float((d @ d.T).min())
        keep[p] = cos_min <= cos_floor
    if errors is not None and max_error is not None:
        keep &= ~(np.asarray(errors, float) > max_error)
    return keep
