"""Exporters: PLY / OBJ / GLB / NPZ / GeoJSON / CSV."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage import measure

from .util import log


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray | None = None,
              normals: np.ndarray | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    N = len(points)
    props = ["float x", "float y", "float z"]
    if normals is not None:
        props += ["float nx", "float ny", "float nz"]
    if colors is not None:
        props += ["uchar red", "uchar green", "uchar blue"]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {N}"]
    header += ["property " + p for p in props]
    header += ["end_header"]
    dt = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if normals is not None:
        dt += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    if colors is not None:
        dt += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    arr = np.zeros(N, dtype=dt)
    arr["x"], arr["y"], arr["z"] = points[:, 0], points[:, 1], points[:, 2]
    if normals is not None:
        arr["nx"], arr["ny"], arr["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    if colors is not None:
        arr["red"], arr["green"], arr["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(arr.tobytes())
    return path


def mesh_from_occupancy(occ: dict, *, level: float = 0.2, smoothing: float = 1.0,
                        max_faces: int = 400_000, point_colors: np.ndarray | None = None,
                        point_xyz: np.ndarray | None = None):
    grid = occ["occ"].astype(np.float32)
    if grid.sum() < 20:
        return None, None, None
    grid = gaussian_filter(grid, smoothing)
    step = 1
    while True:
        try:
            verts, faces, _, _ = measure.marching_cubes(grid, level=level, step_size=step)
            break
        except (ValueError, RuntimeError) as e:
            log(f"marching cubes failed: {e}", level="warn")
            return None, None, None
    if len(faces) > max_faces:
        step = 2
        verts, faces, _, _ = measure.marching_cubes(grid, level=level, step_size=step)
    verts = occ["origin"] + verts * occ["voxel"]
    cols = None
    if point_colors is not None and point_xyz is not None and len(point_xyz):
        tree = cKDTree(point_xyz)
        _, idx = tree.query(verts)
        cols = point_colors[idx].astype(np.uint8)
    log(f"mesh: {len(verts)} verts / {len(faces)} faces (step {step})")
    return verts, faces.astype(np.int32), cols


def write_obj(path: Path, points: np.ndarray, colors: np.ndarray | None = None,
              faces: np.ndarray | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# pointbridge OBJ export\n")
        if colors is None:
            for p in points:
                f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        else:
            for p, c in zip(points, colors):
                f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                        f"{c[0] / 255.0:.4f} {c[1] / 255.0:.4f} {c[2] / 255.0:.4f}\n")
        if faces is not None:
            for t in faces:
                f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
    return path


def _glb(path: Path, positions: np.ndarray, colors: np.ndarray | None,
         indices: np.ndarray | None, mode: int) -> Path:
    pos = positions.astype(np.float32).tobytes()
    views = [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos), "target": 34962}]
    accessors = [{"bufferView": 0, "componentType": 5126, "count": int(len(positions)),
                  "type": "VEC3", "min": positions.min(0).astype(float).tolist(),
                  "max": positions.max(0).astype(float).tolist()}]
    attrs = {"POSITION": 0}
    bin_parts = [pos]
    off = len(pos)
    if colors is not None:
        col = (colors.astype(np.float32) / 255.0).tobytes()
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(col), "target": 34962})
        accessors.append({"bufferView": 1, "componentType": 5126,
                          "count": int(len(colors)), "type": "VEC3"})
        attrs["COLOR_0"] = 1
        bin_parts.append(col)
        off += len(col)
    ind = None
    if indices is not None and len(indices):
        ind = indices.astype(np.uint32).tobytes()
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(ind), "target": 34963})
        accessors.append({"bufferView": len(views) - 1, "componentType": 5125,
                          "count": int(indices.size), "type": "SCALAR"})
        bin_parts.append(ind)
    prim = {"attributes": attrs, "mode": mode}
    if indices is not None and len(indices):
        prim["indices"] = len(accessors) - 1
    gltf = {
        "asset": {"version": "2.0", "generator": "pointbridge"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "pointbridge-scene"}],
        "meshes": [{"primitives": [prim]}],
        "buffers": [{"byteLength": sum(len(b) for b in bin_parts)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad = (-len(js)) % 4
    js += b" " * pad
    binary = b"".join(bin_parts)
    bpad = (-len(binary)) % 4
    binary += b"\x00" * bpad
    total = 12 + 8 + len(js) + 8 + len(binary)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A))
        f.write(js)
        f.write(struct.pack("<II", len(binary), 0x004E4942))
        f.write(binary)
    return path


def write_glb_points(path: Path, points: np.ndarray, colors: np.ndarray | None) -> Path:
    return _glb(path, points, colors, None, mode=0)


def write_glb_mesh(path: Path, verts: np.ndarray, faces: np.ndarray,
                   colors: np.ndarray | None) -> Path:
    return _glb(path, verts, colors, faces.ravel(), mode=4)


def write_las(path: Path, points: np.ndarray, colors: np.ndarray | None = None,
              *, scale_factor: float = 0.001, system_id: str = "pointbridge",
              software: str = "PointBridge") -> Path:
    """LAS 1.2 / point format 2 (XYZ + RGB)：CAD/GIS 通用的点云交换格式。

    CloudCompare / QGIS / Revit / 点云后处理软件都能直接打开，不用再让
    对方去装 PLY 插件。104/105 字节处的格式号与记录长度按 spec 写死，
    scale 0.001 m 让 10 km 范围内的 int32 量化不溢出。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    P = np.asarray(points, float)
    n = len(P)
    off = P.min(0)
    sc = float(scale_factor)
    ixyz = np.round((P - off) / sc).astype(np.int32)
    lo = P.min(0)
    hi = P.max(0)
    now = __import__("datetime").datetime.utcnow()
    header = bytearray(227)
    header[0:4] = b"LASF"
    struct.pack_into("<H", header, 4, 0)              # file source id
    struct.pack_into("<H", header, 6, 0)              # global encoding
    header[24] = 1                                    # version major
    header[25] = 2                                    # version minor
    header[26:58] = system_id.encode("ascii", "replace")[:32].ljust(32)
    header[58:90] = software.encode("ascii", "replace")[:32].ljust(32)
    struct.pack_into("<H", header, 90, max(1, now.timetuple().tm_yday))
    struct.pack_into("<H", header, 92, now.year)
    struct.pack_into("<H", header, 94, 227)           # header size
    struct.pack_into("<I", header, 96, 227)           # offset to point data
    struct.pack_into("<I", header, 100, 0)            # number of VLRs
    header[104] = 2                                   # point data format id
    struct.pack_into("<H", header, 105, 26)           # point data record length
    struct.pack_into("<I", header, 107, n)            # legacy point count
    struct.pack_into("<I", header, 111, n)            # points by return 1
    struct.pack_into("<ddd", header, 131, sc, sc, sc)
    struct.pack_into("<ddd", header, 155, float(off[0]), float(off[1]), float(off[2]))
    struct.pack_into("<dddddd", header, 179, float(hi[0]), float(lo[0]),
                     float(hi[1]), float(lo[1]), float(hi[2]), float(lo[2]))

    rgb = colors.astype(np.uint16) * 257 if colors is not None else np.zeros((n, 3), np.uint16)
    rec = np.zeros(n, dtype=[("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("intensity", "<u2"),
                             ("flags", "u1"), ("cls", "u1"), ("scan", "i1"),
                             ("user", "u1"), ("psid", "<u2"),
                             ("red", "<u2"), ("green", "<u2"), ("blue", "<u2")])
    rec["x"], rec["y"], rec["z"] = ixyz[:, 0], ixyz[:, 1], ixyz[:, 2]
    rec["flags"] = 9                                  # return 1 of 1, scan direction +
    rec["cls"] = 0
    rec["red"], rec["green"], rec["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        f.write(bytes(header))
        f.write(rec.tobytes())
    return path


def point_stats(P: np.ndarray, floor_area: float | None = None) -> dict:
    """工程验收用的点云统计：范围、密度、每平米点数。"""
    P = np.asarray(P, float)
    if len(P) == 0:
        return {"points": 0}
    lo, hi = P.min(0), P.max(0)
    ext = hi - lo
    area = float(floor_area) if floor_area else float(ext[0] * ext[1]) or 1.0
    return {"points": int(len(P)),
            "extent_m": [round(float(v), 3) for v in ext],
            "bbox_volume_m3": round(float(np.prod(ext)), 3),
            "floor_area_m2": round(area, 3),
            "density_ppm2": int(round(len(P) / max(area, 1e-6))),
            "density_pm3": int(round(len(P) / max(float(np.prod(ext)), 1e-6)))}


def write_per_frame_csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    head = ["frame", "file", "centre_x", "centre_y", "centre_z", "points",
            "median_reproj_px", "p90_reproj_px"]
    lines = [",".join(head)]
    for r in rows:
        lines.append(",".join(str(r.get(k, "")) for k in head))
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_geojson(path: Path, plan: dict) -> Path:
    poly = plan.get("polygon") or []
    ring = list(poly) + ([poly[0]] if poly else [])
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature",
         "properties": {"area_m2": plan.get("area", 0.0), "source": "pointbridge",
                        "crs": "local-planar-metres (X right / Y forward)"},
         "geometry": {"type": "Polygon", "coordinates": [ring]}}
    ]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fc, indent=2), encoding="utf-8")
    return path


def write_objects_csv(path: Path, objects: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    head = ["id", "label", "label_confidence", "n_points", "cx", "cy", "cz",
            "size_x", "size_y", "size_z", "height_m", "distance_to_path"]
    lines = [",".join(head)]
    for o in objects:
        lines.append(",".join(str(v) for v in [
            o["id"], o["label"], o["label_confidence"], o["n_points"],
            o["centroid"][0], o["centroid"][1], o["centroid"][2],
            o["size"][0], o["size"][1], o["size"][2], o["height_m"], o["distance_to_path"]]))
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
