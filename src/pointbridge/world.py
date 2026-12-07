"""Stage 4 - world model: occupancy voxels, free space, floor plan, objects, queries."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

from .cloud import cluster, dda_voxels
from .util import log, polyline_length, simplify_polygon

FLOOR_BAND = 0.04  # metres; points below this are treated as ground


# ------------------------------------------------------------------ occupancy
def carve_free_space(points: np.ndarray, cameras: list[dict], obs_pid: np.ndarray,
                     obs_frame: np.ndarray, voxel: float) -> dict:
    """Occupancy by ray voting: hits at points, free votes along camera rays."""
    lo = points.min(0) - 3 * voxel
    hi = points.max(0) + 3 * voxel
    dims = np.ceil((hi - lo) / voxel).astype(np.int64) + 1
    if dims.max() > 320:
        voxel = float(np.max((hi - lo) / 310))
        dims = np.ceil((hi - lo) / voxel).astype(np.int64) + 1
        log(f"occupancy: coarsened to voxel={voxel:.3f} m to keep grid bounded", level="warn")
    shape = tuple(int(d) for d in dims)
    idx = np.floor((points - lo) / voxel).astype(np.int64)
    ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
    idx, pid_ok = idx[ok], np.flatnonzero(ok)

    hits = np.zeros(shape, np.int32)
    np.add.at(hits, (idx[:, 0], idx[:, 1], idx[:, 2]), 1)

    free = np.zeros(shape, np.int16)
    cam_center = {c["frame"]: np.asarray(c["center"], float) for c in cameras}
    pid_of = {int(p): int(q) for p, q in zip(obs_pid, pid_ok)}

    mapped = 0
    for p, f in zip(obs_pid, obs_frame):
        q = pid_of.get(int(p))
        if q is None:
            continue
        C = cam_center.get(int(f))
        if C is None:
            continue
        Xi = np.floor((C - lo) / voxel).astype(np.int64)
        if not np.all((Xi >= 0) & (Xi < np.array(shape))):
            continue
        vox = dda_voxels(C, points[q], lo, voxel, shape)
        if len(vox) > 3:
            vox = vox[:-2]
        np.add.at(free, (vox[:, 0], vox[:, 1], vox[:, 2]), 1)
        mapped += 1

    seen_through = free >= np.maximum(3, hits * 3)
    occ = (hits >= 1) & (~seen_through)
    occ = ndimage.binary_closing(occ, np.ones((3, 3, 3)), iterations=1)

    log(f"occupancy: grid {shape} @ {voxel:.3f} m, {int(occ.sum())} occupied voxels, "
        f"{mapped} rays carved")
    return {"origin": lo, "voxel": voxel, "shape": shape, "hits": hits.astype(np.int16),
            "free_hits": free, "occ": occ, "n_rays": mapped}


# ------------------------------------------------------------------ floor plan
def floor_plan(points: np.ndarray, cell: float = 0.10) -> dict:
    """Room footprint from the vertical structure (walls/objects), as a convex hull.

    Sparse SfM rarely samples the floor densely, so a grid traced over floor
    points would collapse. The footprint of everything standing between the
    floor and head height is a much more stable signal; the hull is an
    over-approximation for L-shaped rooms and is labelled as such.
    """
    from scipy.spatial import ConvexHull, QhullError

    z_hi = float(np.percentile(points[:, 2], 98))
    sel = points[(points[:, 2] > FLOOR_BAND) & (points[:, 2] < max(z_hi, 0.5))]
    if len(sel) < 30:
        sel = points[points[:, 2] > FLOOR_BAND]
    if len(sel) < 12:
        return {"polygon": [], "area": 0.0, "method": "none", "cell": cell}
    xy = sel[:, :2]
    center = np.median(xy, 0)
    d = np.linalg.norm(xy - center, axis=1)
    keep = d <= np.percentile(d, 97)
    xy = xy[keep]
    try:
        hull = ConvexHull(xy)
    except (QhullError, ValueError):
        return {"polygon": [], "area": 0.0, "method": "none", "cell": cell}
    poly = xy[hull.vertices]
    poly = simplify_polygon(poly, tol=cell * 2)
    area = 0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], -1)) -
                     np.dot(poly[:, 1], np.roll(poly[:, 0], -1)))
    return {"polygon": np.round(poly, 3).tolist(), "area": round(float(area), 3),
            "method": "convex-hull of vertical structure", "cell": cell,
            "points_used": int(len(xy))}


# ------------------------------------------------------------------ objects
def _classify(dims: np.ndarray, n: int, height_above_floor: float) -> tuple[str, float]:
    a, b, c = sorted(dims, reverse=True)               # c = smallest
    if height_above_floor < 0.12:
        return "ground-patch", 0.4
    if c < 0.15 and a > 1.2:
        return "wall-or-panel", 0.55
    if c < 0.25 and a > 0.8:
        return "sheet-or-panel", 0.4
    if 0.35 < a < 0.85 and 0.35 < b < 0.85 and c > 0.55:
        return "table-or-desk", 0.45
    if 0.35 < a < 0.75 and 0.35 < b < 0.75 and 0.75 < c < 1.15:
        return "chair-or-stool", 0.4
    if a < 0.5 and b < 0.5 and c < 0.6:
        return "small-object", 0.35
    if c > 1.2 and a < 3.0:
        return "tall-furniture", 0.3
    return "unknown-cluster", 0.2


def detect_objects(points: np.ndarray, cameras: list[dict], *, eps: float = 0.22,
                   min_points: int = 40) -> list[dict]:
    above = points[points[:, 2] > FLOOR_BAND + 0.02]
    if len(above) < min_points:
        return []
    tree = cKDTree(np.array([c["center"] for c in cameras]))
    objs = []
    for cl in cluster(above, eps=eps, min_points=min_points):
        Q = above[cl]
        lo, hi = Q.min(0), Q.max(0)
        dims = hi - lo
        cen = Q.mean(0)
        near_d, _ = tree.query(cen)
        label, conf = _classify(dims, len(Q), float(lo[2]))
        objs.append({
            "id": len(objs),
            "label": label,
            "label_confidence": conf,
            "label_note": "geometric heuristic, not a learned classifier",
            "n_points": int(len(Q)),
            "centroid": np.round(cen, 3).tolist(),
            "bbox_min": np.round(lo, 3).tolist(),
            "bbox_max": np.round(hi, 3).tolist(),
            "size": np.round(dims, 3).tolist(),
            "height_m": round(float(hi[2] - max(lo[2], 0.0)), 3),
            "footprint_m2": round(float(dims[0] * dims[1]), 3),
            "distance_to_path": round(float(near_d), 3),
        })
    objs.sort(key=lambda o: -o["n_points"])
    for i, o in enumerate(objs):
        o["id"] = i
    return objs


# ------------------------------------------------------------------ assembly
def oriented_extent(points: np.ndarray, step_deg: float = 1.0) -> list[float]:
    """Horizontal extent measured in the frame that fits the scene tightest.

    The world frame keeps the reconstruction's arbitrary heading, so an
    axis-aligned bbox of a rectangular room reads up to sqrt(2) too wide. The
    smallest-area horizontal rectangle gives a number that matches a floor plan.
    """
    P = np.asarray(points, float)
    if len(P) < 8:
        return np.round(P.max(0) - P.min(0), 3).tolist()
    xy = P[:, :2]
    best = None
    for deg in np.arange(0.0, 90.0, step_deg):
        a = np.radians(deg)
        c_, s_ = np.cos(a), np.sin(a)
        R = np.array([[c_, -s_], [s_, c_]])
        q = xy @ R.T
        lo, hi = np.percentile(q, [0.5, 99.5], axis=0)
        span = hi - lo
        area = float(span[0] * span[1])
        if best is None or area < best[0]:
            best = (area, span)
    span_xy = best[1]
    span_z = float(np.percentile(P[:, 2], 99.5) - np.percentile(P[:, 2], 0.5))
    xy_span = [float(span_xy[0]), float(span_xy[1])]
    xy_span.sort(reverse=True)
    return [round(xy_span[0], 3), round(xy_span[1], 3), round(span_z, 3)]


def build_world(points: np.ndarray, colors: np.ndarray, cameras: list[dict],
                calib: dict, K: np.ndarray, image_size: tuple[int, int],
                obs_pid: np.ndarray, obs_frame: np.ndarray, *,
                voxel: float = 0.06, cluster_eps: float = 0.22,
                min_object_points: int = 40, schema: str = "pointbridge.world/1") -> dict:
    occ = carve_free_space(points, cameras, obs_pid, obs_frame, voxel)
    plan = floor_plan(points)
    objects = detect_objects(points, cameras, eps=cluster_eps, min_points=min_object_points)

    traj = np.array([c["center"] for c in cameras])
    up = traj[:, 2]
    stats = {
        "points": int(len(points)),
        "cameras": len(cameras),
        "trajectory_length_m": round(polyline_length(traj), 3),
        "trajectory_height_mean_m": round(float(up.mean()), 3),
        "extent_m": np.round(points.max(0) - points.min(0), 3).tolist(),
        "extent_oriented_m": oriented_extent(points),
        "occupied_voxels": int(occ["occ"].sum()),
        "voxel_m": round(float(occ["voxel"]), 4),
        "floor_area_m2": plan["area"],
        "objects": len(objects),
        "z_range_m": np.round([float(points[:, 2].min()), float(points[:, 2].max())], 3).tolist(),
    }
    model = {
        "schema": schema,
        "frame": calib["frame"],
        "calibration": calib,
        "intrinsics": {"width": int(image_size[0]), "height": int(image_size[1]),
                       "K": np.round(np.asarray(K, float), 4).tolist()},
        "layers": {
            "points": {"file": "world/points.npz", "count": int(len(points))},
            "occupancy": {"file": "world/occupancy.npz", "voxel_m": occ["voxel"],
                          "shape": list(occ["shape"]), "origin": np.round(occ["origin"], 4).tolist()},
            "floor_plan": plan,
            "objects": objects,
            "trajectory": [{"frame": c["frame"], "time": c["t"],
                            "center": c["center"],
                            "yaw_deg": round(float(np.degrees(np.arctan2(
                                np.asarray(c["R"], float)[0, 1], np.asarray(c["R"], float)[0, 0]))), 2)}
                           for c in cameras],
        },
        "stats": stats,
    }
    return {"model": model, "occupancy": occ, "floor_plan": plan, "objects": objects,
            "stats": stats}


# ------------------------------------------------------------------ queries
def q_objects(world: dict, *, near: list[float] | None = None, radius: float = 3.0,
              label: str | None = None, limit: int = 20) -> dict:
    objs = world["layers"]["objects"]
    out = []
    for o in objs:
        if label and label not in o["label"]:
            continue
        if near is not None:
            d = float(np.linalg.norm(np.array(o["centroid"]) - np.array(near, float)))
            if d > radius:
                continue
            o = {**o, "distance_to_query": round(d, 3)}
        out.append(o)
    out.sort(key=lambda x: -x["n_points"])
    return {"count": len(out), "objects": out[:limit]}


def q_height(points: np.ndarray, x: float, y: float, radius: float = 0.35) -> dict:
    """Highest occupied surface (ceiling/table top) above a horizontal cell."""
    d = np.linalg.norm(points[:, :2] - np.array([x, y]), axis=1)
    sel = points[d < radius]
    if len(sel) == 0:
        return {"x": x, "y": y, "hit": False, "samples": 0}
    return {"x": x, "y": y, "hit": True, "samples": int(len(sel)),
            "max_z": round(float(sel[:, 2].max()), 3),
            "median_z": round(float(np.median(sel[:, 2])), 3),
            "min_z": round(float(sel[:, 2].min()), 3)}


def q_clearance(world: dict, a: list[float], b: list[float]) -> dict:
    """Is the straight path a->b free in the occupancy grid? Reports min gap."""
    occ = world["occupancy"]
    grid = occ["occ"]
    origin = np.asarray(occ["origin"], float)
    voxel = float(occ["voxel"])
    shape = grid.shape
    A = np.asarray(a, float)
    B = np.asarray(b, float)
    vox = dda_voxels(A, B, origin, voxel, shape)
    if len(vox) == 0:
        return {"free": False, "reason": "path outside grid", "length_m": round(float(np.linalg.norm(B - A)), 3)}
    blocked = grid[vox[:, 0], vox[:, 1], vox[:, 2]]
    first = None
    if blocked.any():
        k = int(np.flatnonzero(blocked)[0])
        first = np.round(origin + (vox[k] + 0.5) * voxel, 3)
    return {"free": bool(not blocked.any()),
            "length_m": round(float(np.linalg.norm(B - A)), 3),
            "voxels_crossed": int(len(vox)),
            "blocked_voxels": int(blocked.sum()),
            "first_block": None if first is None else first.tolist()}


def q_summary(world: dict) -> dict:
    m = world
    return {"schema": m.get("schema"), "frame_units": m["frame"]["units"],
            "stats": m["stats"],
            "calibration_scale": m["calibration"]["scale"],
            "top_objects": [{"label": o["label"], "size": o["size"], "id": o["id"]}
                            for o in m["layers"]["objects"][:5]]}
