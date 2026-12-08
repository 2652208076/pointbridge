"""Shared helpers: json io, logging, timing, geometry, hashing."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


VERSION = "0.19.1"
SCHEMA = "pointbridge.world/1"


# ---------------------------------------------------------------- logging
def log(msg: str = "", *, level: str = "info") -> None:
    """All diagnostics go to stderr so stdout stays machine readable."""
    prefix = {"info": "", "warn": "! ", "err": "x "}.get(level, "")
    print(f"[pbridge] {prefix}{msg}", file=sys.stderr, flush=True)


class Timer:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    @property
    def ms(self) -> int:
        return int((time.perf_counter() - self.t0) * 1000)


# ---------------------------------------------------------------- json io
def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not json serialisable: {type(o)}")


def jdump(path: Path | str, obj) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default), encoding="utf-8")
    return p


def jload(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())


def rnd(v, nd: int = 6) -> float:
    return float(round(float(v), nd))


def rnd_list(arr, nd: int = 4) -> list:
    return [rnd(float(x), nd) for x in np.asarray(arr).ravel()]


# ---------------------------------------------------------------- geometry
def rt_from_rvec(rvec, tvec) -> np.ndarray:
    R, _ = __import__("cv2").Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = np.asarray(tvec, dtype=np.float64).ravel()
    return M


def inv_rt(M: np.ndarray) -> np.ndarray:
    R = M[:3, :3]
    t = M[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def look_at_R(cam_pos, target, up=(0, 0, 1)) -> np.ndarray:
    """World->camera rotation in OpenCV convention (camera looks down +Z_cam)."""
    f = np.asarray(target, float) - np.asarray(cam_pos, float)
    f = f / (np.linalg.norm(f) + 1e-12)
    r = np.cross(f, np.asarray(up, float))
    if np.linalg.norm(r) < 1e-8:
        r = np.array([1.0, 0.0, 0.0])
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, -u, f])  # rows: x_cam, y_cam(down), z_cam(forward)
    return R


def rotation_between(a, b) -> np.ndarray:
    """Rotation R such that R @ a ~ b."""
    a = np.asarray(a, float) / (np.linalg.norm(a) + 1e-12)
    b = np.asarray(b, float) / (np.linalg.norm(b) + 1e-12)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        # 180 degree flip around any perpendicular axis
        axis = np.array([1.0, 0.0, 0.0])
        if abs(a[0]) > 0.9:
            axis = np.array([0.0, 1.0, 0.0])
        axis = axis - np.dot(axis, a) * a
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    s = np.linalg.norm(v)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / (s * s))


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Similarity transform (s,R,t) mapping src->dst. Returns s, R, t, aligned."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    n = len(src)
    mu_s = src.mean(0)
    mu_d = dst.mean(0)
    cs = src - mu_s
    cd = dst - mu_d
    cov = (cd.T @ cs) / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    if with_scale:
        var_s = (cs ** 2).sum() / n
        s = float(np.trace(np.diag(D) @ S) / (var_s + 1e-12))
    else:
        s = 1.0
    t = mu_d - s * R @ mu_s
    aligned = (s * (R @ src.T)).T + t
    return s, R, t, aligned


def polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(np.asarray(pts, float), axis=0), axis=1).sum())


def simplify_polygon(pts: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker on a closed/open 2D polyline."""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return pts
    keep = np.zeros(len(pts), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        seg = pts[j] - pts[i]
        L = np.linalg.norm(seg)
        if L < 1e-12:
            d = np.linalg.norm(pts[i + 1 : j] - pts[i], axis=1)
        else:
            n = np.array([-seg[1], seg[0]]) / L
            d = np.abs((pts[i + 1 : j] - pts[i]) @ n)
        k = int(np.argmax(d))
        if d[k] > tol:
            idx = i + 1 + k
            keep[idx] = True
            stack.append((i, idx))
            stack.append((idx, j))
    return pts[keep]


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return super().default(o)

