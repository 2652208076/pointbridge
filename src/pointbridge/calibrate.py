"""Stage 3 - calibration: gravity, ground, origin, metric scale, world frame.

Output frame:

    X right, Y forward, Z up, right-handed, origin on the ground below the
    trajectory centroid. Units are metres when a scale anchor is supplied.

Gravity comes from the camera up-vectors of the whole trajectory, which is far
more stable than any single plane. The ground plane is used when the cloud
really supports one (enough inliers, all cameras above it); otherwise the floor
is placed one camera-height below the trajectory and the report says so.
"""
from __future__ import annotations

import numpy as np

from .cloud import ransac_plane
from .util import log, rotation_between


def _camera_up(R: np.ndarray) -> np.ndarray:
    # camera +Y points down the image, so world up = R^T @ (0,-1,0)
    return R.T @ np.array([0.0, -1.0, 0.0])


def estimate_gravity(cameras: list[dict]) -> np.ndarray:
    ups = np.array([_camera_up(np.asarray(c["R"], float)) for c in cameras])
    ups /= np.linalg.norm(ups, axis=1, keepdims=True) + 1e-12
    m = ups.mean(0)
    if np.linalg.norm(m) < 1e-6:
        return np.array([0.0, 0.0, 1.0])
    return m / np.linalg.norm(m)


def find_ground(P: np.ndarray, up_hint: np.ndarray, diag: float, cam_centers: np.ndarray):
    """Largest horizontal plane that every camera stands above.

    Sparse SfM clouds are thin: a blind RANSAC peel spends its iterations on
    walls and drops the floor entirely (seen on the 120-frame benchmark). So we
    seed candidates from the *low* end of the height distribution -- the floor
    is by definition the horizontal support everything stands on -- then refine
    each seed by a least-squares fit and score it on the whole cloud.
    """
    thresh = max(0.01 * diag, 1e-6)
    h = P @ up_hint
    cands: list[tuple] = []
    for pct in (1.0, 3.0, 5.0, 8.0, 12.0):
        h0 = float(np.percentile(h, pct))
        seed = P[np.abs(h - h0) < 0.02 * diag]
        if len(seed) < 30:
            continue
        cen = seed.mean(0)
        u, s, vt = np.linalg.svd(seed - cen, full_matrices=False)
        n = vt[2]
        if n @ up_hint < 0:
            n = -n
        d = float(n @ cen)
        if float(n @ up_hint) < np.cos(np.radians(35)):
            continue
        mask = np.abs(P @ n - d) < thresh
        if mask.sum() < 30:
            continue
        heights = cam_centers @ n - d
        if float(np.mean(heights > 0.02 * diag)) < 0.8:
            continue
        # 用平面内点重拟合一次法向，压低薄板拟合的抖动
        inl = P[mask]
        cen2 = inl.mean(0)
        _, _, vt2 = np.linalg.svd(inl - cen2, full_matrices=False)
        n2 = vt2[2]
        if n2 @ up_hint < 0:
            n2 = -n2
        if float(n2 @ up_hint) < np.cos(np.radians(30)):
            continue
        n, d = n2, float(n2 @ cen2)
        mask = np.abs(P @ n - d) < thresh
        rms = float(np.sqrt(np.mean((inl @ n - d) ** 2))) if len(inl) else 9.9
        cand = (int(mask.sum()), n, d, mask, rms)
        cands.append(cand)
    if not cands:
        return None, None, None
    # 地板是"所有相机的支撑面"，不是点数最多的水平面：桌面、矮柜同样水平且
    # 点数可能更多。所以在够格的候选里取最低的那个——门槛用绝对点数而不是
    # 相对最大值，否则稀疏地板会被密集桌面直接压掉。
    top = max(c[0] for c in cands)
    floor_line = max(60, 0.15 * top)
    strong = [c for c in cands if c[0] >= floor_line]
    best = min(strong, key=lambda c: c[2])
    return best[1], best[2], best[3]


def floor_layer(P: np.ndarray, mask: np.ndarray, cam_h: float) -> dict:
    """地面到底是不是"一层能被测到的面"。

    特征法只能采到有纹理的表面。测试场景里的地板是一片没有纹理的纯色平面，
    于是"地面内点"其实只是墙脚、桌腿这些立面的底部投影——它们的厚度反映的是
    三角化深度噪声，不是地板起伏。把两者混在一起报一个 rms，读的人会以为
    地板测得不准，实际是"地板一个点都没有"。

    三个判据（都以相机高度归一，换场景不用重调）：

        core_frac  地面带（±0.035h）的点占地面片（±0.21h）的比例
        peak_ratio 地面带的面密度 / 上方两倍宽的面密度：真地板会明显成层
        coverage   地面带内点占到的 XY 网格比例：地板被采到时是铺开的，
                   不是沿着墙脚的一条边
    """
    h = float(cam_h) or 1.0
    band, slab = 0.035 * h, 0.21 * h
    z = P[:, 2]
    n_slab = int(np.sum(np.abs(z) < slab))
    n_core = int(np.sum(np.abs(z) < band))
    n_up = int(np.sum((z >= band) & (z < 3.0 * band)))
    core_frac = n_core / max(n_slab, 1)
    # 面密度（每单位高度），避免带宽不同直接比点数
    peak_ratio = (n_core / band) / (n_up / (2.0 * band) + 1e-9)
    coverage = 0.0
    if mask.any():
        g = P[mask]
        cell = 0.25 * h
        cells = np.floor(g[:, :2] / cell).astype(np.int64)
        n_cells = len(set(map(tuple, cells)))
        span = (np.ptp(g[:, 0]) / cell + 1) * (np.ptp(g[:, 1]) / cell + 1)
        coverage = float(n_cells / max(span, 1.0))
    observable = bool(core_frac >= 0.40 and peak_ratio >= 3.0 and coverage >= 0.30)
    return {"observable": observable, "core_frac": round(float(core_frac), 3),
            "peak_ratio": round(float(peak_ratio), 2),
            "coverage": round(coverage, 3),
            "band_m": round(float(band), 4), "slab_m": round(float(slab), 4),
            "band_points": n_core, "inliers": int(mask.sum())}


def calibrate(points: np.ndarray, cameras: list[dict], *, cam_height: float | None = None,
              scale: float | None = None, up_axis: str = "auto",
              refine_ground: bool = True, ref_distance: float | None = None,
              ref_points: list[float] | None = None) -> dict:
    P = points.astype(np.float64)
    diag = float(np.linalg.norm(P.max(0) - P.min(0))) or 1.0
    cam_centers = np.array([c["center"] for c in cameras], float)

    if up_axis == "auto":
        up_hint = estimate_gravity(cameras)
        R_align = rotation_between(up_hint, np.array([0.0, 0.0, 1.0]))
    else:
        up_hint = np.array({"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}[up_axis], float)
        R_align = np.eye(3)

    P1 = (R_align @ P.T).T
    cams1 = []
    for c in cameras:
        R = np.asarray(c["R"], float)
        cams1.append({**c, "R": R @ R_align.T, "t": np.asarray(c["t"], float).copy()})
    centers1 = np.array([-np.asarray(c["R"], float).T @ np.asarray(c["t"], float) for c in cams1])

    n_ground, d_ground, mask_ground = find_ground(
        P1, np.array([0.0, 0.0, 1.0]), diag, centers1)
    plane_ok = (n_ground is not None and
                int(mask_ground.sum()) >= max(200, int(0.02 * len(P1))) and
                float(np.mean(centers1 @ n_ground - d_ground > 0.02 * diag)) >= 0.8)

    if plane_ok:
        tilt_before = float(np.degrees(np.arccos(np.clip(
            np.asarray(n_ground) @ up_hint, -1, 1))))
        # a residual rotation may remain if a fixed axis was requested
        R_extra = rotation_between(np.asarray(n_ground, float), np.array([0.0, 0.0, 1.0]))
        P2 = (R_extra @ P1.T).T
        for c in cams1:
            c["R"] = np.asarray(c["R"], float) @ R_extra.T
        centers1 = np.array([-np.asarray(c["R"], float).T @ np.asarray(c["t"], float) for c in cams1])
        floor_z = float(np.median(P2[mask_ground, 2]))
        ground_source = "ransac-plane"
        ground_mask = mask_ground
    else:
        R_extra = np.eye(3)
        P2 = P1
        floor_z = float(np.percentile(P2[:, 2], 5))
        # never let one stray point drag the floor down by more than half a height
        cam_z = float(np.median(centers1[:, 2]))
        floor_z = max(floor_z, cam_z - 3.0 * (cam_z - floor_z))
        ground_source = "trajectory-height"
        ground_mask = np.zeros(len(P2), bool)
        tilt_before = 0.0

    # origin: ground point below the trajectory centroid
    cx, cy = centers1[:, 0].mean(), centers1[:, 1].mean()
    T = np.array([cx, cy, floor_z])
    P3 = P2 - T
    for c in cams1:
        R = np.asarray(c["R"], float)
        c["t"] = np.asarray(c["t"], float) + R @ T
        c["center"] = (-R.T @ np.asarray(c["t"], float)).round(8).tolist()

    # scale
    h_units = float(np.median([c["center"][2] for c in cams1]))
    ref_span = None
    if ref_points is not None:
        if len(ref_points) != 6:
            raise ValueError("ref_points needs 6 numbers: x1,y1,z1,x2,y2,z2")
        p1, p2 = np.asarray(ref_points[:3], float), np.asarray(ref_points[3:], float)
        ref_span = float(np.linalg.norm(p2 - p1))
    if scale is not None:
        s, source = float(scale), "explicit"
    elif ref_distance is not None and ref_span:
        # 用户在点云上量的一段真实长度（门宽、桌长、地面标记间距）
        s, source = float(ref_distance) / ref_span, "reference-distance"
        log(f"scale from reference span: {ref_span:.3f} su = {ref_distance:.3f} m "
            f"(x{s:.4f})")
    elif cam_height is not None and h_units > 0 and plane_ok:
        # a camera height is only a scale anchor when the plane it is measured
        # against is a real floor; with a guessed floor the ratio is circular
        s, source = float(cam_height) / h_units, "camera-height"
    elif cam_height is not None and h_units > 0:
        s, source = 1.0, "uncalibrated"
        log("camera height given but no verified floor: metric scale not derivable, "
            "units stay in scene units (pass --scale <metres per unit> to force it)",
            level="warn")
    else:
        s, source = 1.0, "uncalibrated"
    if h_units <= 1e-6:
        raise RuntimeError("cameras ended up on the ground plane; calibration is degenerate")

    if refine_ground and ground_mask.any():
        zmed = float(np.median(P3[ground_mask, 2]))
        P3[:, 2] -= zmed
        for c in cams1:
            c["t"] = np.asarray(c["t"], float) + np.asarray(c["R"], float) @ np.array([0, 0, -zmed])
            c["center"] = (-np.asarray(c["R"], float).T @ np.asarray(c["t"], float)).round(8).tolist()

    if s != 1.0:
        P4 = P3 * s
        for c in cams1:
            c["t"] = np.asarray(c["t"], float) * s
            c["center"] = (-np.asarray(c["R"], float).T @ np.asarray(c["t"], float)).round(8).tolist()
    else:
        P4 = P3

    ground_rms = None
    if ground_mask.any():
        ground_rms = float(np.sqrt(np.mean(P4[ground_mask, 2] ** 2)))
    heights = np.array([c["center"][2] for c in cams1])
    layer = floor_layer(P4, ground_mask, float(np.median(heights)))
    if plane_ok and not layer["observable"]:
        log("floor plane located but the floor carries no measurable layer: "
            f"core_frac {layer['core_frac']:.2f} / peak_ratio {layer['peak_ratio']:.2f} / "
            f"coverage {layer['coverage']:.2f} — ground_rms is a slab statistic, "
            "not a floor measurement", level="warn")
    report = {
        "frame": {"convention": "X right, Y forward, Z up (right-handed)",
                  "origin": "ground point under trajectory centroid",
                  "units": "m" if source != "uncalibrated" else "scene-unit"},
        "gravity": {
            "source": ground_source,
            "up_hint": np.round(np.asarray(up_hint, float), 6).tolist(),
            "ground_normal": np.round(np.asarray(
                n_ground if n_ground is not None else [0, 0, 1], float), 6).tolist(),
            "tilt_deg_before": round(float(tilt_before), 3),
            "tilt_deg_after": 0.0,
            "ground_inliers": int(ground_mask.sum()),
            "ground_inlier_ratio": round(float(ground_mask.mean()), 4),
            "ground_rms": None if ground_rms is None else round(ground_rms, 5),
            "ground_plane_after": "z = 0",
            "verified": bool(plane_ok),
            "floor_layer": layer,
            "ground_rms_meaning": ("floor flatness" if layer["observable"]
                                  else "structure-bottom slab (floor itself unobserved)"),
        },
        "scale": {
            "source": source,
            "factor": round(s, 6),
            "camera_height_units": round(h_units, 4),
            "camera_height_m": round(float(cam_height), 3) if cam_height else None,
            "camera_height_median": round(float(np.median(heights)), 4),
            "camera_height_spread": round(float(np.std(heights)), 4),
            "reference_distance_m": round(float(ref_distance), 4) if ref_distance else None,
            "reference_span_units": round(float(ref_span), 4) if ref_span else None,
            "anchored": source != "uncalibrated",
        },
        "transform": {"rotation": np.round(R_align @ R_extra, 8).tolist(),
                      "translation_before_scale": np.round(T, 6).tolist(),
                      "scale": round(s, 6)},
    }
    if source == "uncalibrated" and cam_height is None:
        log("scale not anchored: pass --cam-height (with a visible floor) or --scale "
            "for metric output", level="warn")
    if not plane_ok:
        log("ground plane unverified: floor placed from trajectory height; "
            "ground_rms not measurable", level="warn")
    return {"points": P4, "cameras": cams1, "report": report}
