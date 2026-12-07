"""Template explainer pages (full-building point cloud) + job overlay.

The Notre-Dame page is a *template*: its geometry is generated in the browser
from parametric parts (materials x component masks x sampling density), exactly
like the reference site we benchmarked.  This module strips the embedded scan,
keeps it as a reusable asset, and injects an optional measured cloud from a job
so the real facade sits on top of the procedural building.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

TEMPLATE_DIR = Path(__file__).with_name("templates")
TEMPLATES = {"notre-dame": "notre_dame_explainer.html"}

TARGET_WIDTH_M = 43.5  # 西立面宽，作为自动尺度锚


def template_path(name: str) -> Path:
    try:
        return TEMPLATE_DIR / TEMPLATES[name]
    except KeyError as e:
        raise ValueError(f"unknown template {name!r}; have {sorted(TEMPLATES)}") from e


def load_template(name: str = "notre-dame") -> str:
    html = template_path(name).read_text(encoding="utf-8")
    if "__DATA__" not in html:
        raise ValueError("template is missing the __DATA__ placeholder")
    return html


def _robust_span(v: np.ndarray) -> float:
    lo, hi = np.percentile(v, [1, 99])
    return float(max(hi - lo, 1e-6))


def frame_params(points: np.ndarray, width_ref: float = TARGET_WIDTH_M,
                 scale: float | None = None) -> dict[str, float]:
    """Similarity + translation that maps a scan onto the template frame."""
    p = np.asarray(points, dtype=np.float64)
    s = float(scale) if scale else width_ref / _robust_span(p[:, 0])
    q = p * s
    return {"s": s, "cx": float(np.median(q[:, 0])),
            "y0": float(np.percentile(q[:, 1], 0.5)), "z0": float(np.median(q[:, 2]))}


def _apply(p: np.ndarray, fp: dict[str, float],
           offset: tuple[float, float, float]) -> np.ndarray:
    q = np.asarray(p, dtype=np.float64) * fp["s"]
    q[:, 0] -= fp["cx"]
    q[:, 1] -= fp["y0"]
    q[:, 2] -= fp["z0"]
    return q + np.asarray(offset, dtype=np.float64)


def align_points(points: np.ndarray, width_ref: float = TARGET_WIDTH_M,
                 scale: float | None = None, offset: tuple[float, float, float] = (0, 0, 0),
                 ) -> np.ndarray:
    """Put an arbitrary scan into the template frame (x centred, y on the ground, z at the facade).

    The template is authored in metres: west facade near z=0, ground y=0, width 43.5 m.
    A measured cloud is normalised by its robust width, then shifted so its
    ground plane and facade plane land on the template's.
    """
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("points must be Nx3")
    if not len(p):
        return p
    return _apply(p, frame_params(p, width_ref=width_ref, scale=scale), offset)


def _pack(points: np.ndarray, colors: np.ndarray, max_points: int = 0) -> list[list[float]]:
    if max_points and len(points) > max_points:
        idx = np.linspace(0, len(points) - 1, max_points).astype(np.int64)
        points, colors = points[idx], colors[idx]
    out = []
    for (x, y, z), (r, g, b) in zip(points, colors):
        out.append([round(float(x), 2), round(float(y), 2), round(float(z), 2),
                    int(r), int(g), int(b)])
    return out


def read_job_points(job: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the calibrated cloud when present, else the raw sparse cloud.

    `calib/cloud.npz` is Y-up and (when a scale anchor was given) metric, so it
    is the right input for a template overlay; the raw sparse cloud keeps the
    SfM pose frame and may be arbitrarily rotated.
    """
    root = Path(job).expanduser().resolve()
    npz = root / "calib" / "cloud.npz"
    if not npz.exists():
        npz = root / "sparse" / "sparse.npz"
    if not npz.exists():
        raise FileNotFoundError(f"{npz} (run pbridge run/import-bundler first)")
    z = np.load(npz, allow_pickle=True)
    pts = np.asarray(z["points"], dtype=np.float64)
    cols = np.asarray(z["colors"], dtype=np.uint8) if "colors" in z else np.full((len(pts), 3), 200, np.uint8)
    return pts, cols


def render_page(html: str, data: dict[str, Any], title: str | None = None) -> str:
    payload = json.dumps(data, separators=(",", ":"))
    out = html.replace("__DATA__", payload)
    if title:
        out = out.replace("巴黎圣母院 · 全建筑点云 | Notre-Dame de Paris",
                          f"{title} | PointBridge explainer", 1)
        out = out.replace("<h1>巴黎圣母院</h1>", f"<h1>{title}</h1>", 1)
    return out


def build(out_path: str | Path, job: str | Path | None = None, template: str = "notre-dame",
          title: str | None = None, scale: float | None = None,
          offset: tuple[float, float, float] = (0, 0, 0),
          max_points: int = 0) -> dict[str, Any]:
    html = load_template(template)
    points: list[list[float]] = []
    cameras: list[list[float]] = []
    if job:
        pts, cols = read_job_points(job)
        fp = frame_params(pts, scale=scale)
        pts = _apply(pts, fp, offset)
        points = _pack(pts, cols, max_points=max_points)
        cams_path = Path(job).expanduser().resolve() / "sparse" / "cameras.json"
        if cams_path.exists():
            try:
                cams = json.loads(cams_path.read_text(encoding="utf-8"))
                frames = cams.get("frames", cams) if isinstance(cams, dict) else cams
                for f in frames:
                    c = f.get("center") if isinstance(f, dict) else f
                    if c:
                        q = _apply(np.array([c], dtype=np.float64), fp, offset)[0]
                        cameras.append([round(float(q[0]), 2), round(float(q[1]), 2), round(float(q[2]), 2)])
            except Exception:
                cameras = []
    data = {"points": points, "cameras": cameras}
    page = render_page(html, data, title=title)
    out = Path(out_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return {"ok": True, "out": str(out), "points": len(points), "cameras": len(cameras),
            "bytes": len(page.encode("utf-8")), "template": template}
