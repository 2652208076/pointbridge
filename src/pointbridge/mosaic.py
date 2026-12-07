"""Multi-face mosaic: fit several clouds to named facades, merge, and report coverage.

Only faces that were actually photographed get a measured panel. Everything else
is reported as "no data" - a mosaic does not invent geometry, it stitches what
exists and says where the holes are.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import faces, fit
from .procgen import read_job_points


def fit_face(job: str | Path, face: str, step: float = 0.5) -> dict[str, Any]:
    pts, cols = read_job_points(job)
    plane = fit.fit_facade_plane(pts)
    up = fit._up_from_cameras(Path(job).expanduser().resolve(), plane["normal"])
    fr = fit.plane_frame(pts, plane["normal"], up, plane["offset"])
    uv = fit.project(pts, fr)
    feats = faces.features(face, step)
    width = faces.FACES[face][0]
    r = fit.fit_facade(uv, feats, width=width)
    keep = r["src_keep"]
    s = r["scale"]
    cloud_uv = r["cloud_uv"]                       # metres in face coordinates
    depth = uv[keep, 2] * s
    return {"face": face, "uv": cloud_uv, "depth": depth, "colors": cols[keep],
            "features": feats, "fit": r, "plane": plane, "scale": s,
            "points": int(keep.sum()), "points_total": int(len(pts))}


def _ply(path: Path, pts: np.ndarray, cols: np.ndarray) -> None:
    n = len(pts)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {n}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "end_header\n")
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec = np.empty(n, dtype=dt)
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["red"], rec["green"], rec["blue"] = cols[:, 0], cols[:, 1], cols[:, 2]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        rec.tofile(f)


def _field_svg(uv: np.ndarray, feats: np.ndarray, width: float, height: float,
               cell: float = 2.0) -> str:
    """Coverage field: cell colour = measured point density; dots = edge deviation."""
    from scipy.spatial import cKDTree

    fdist = cKDTree(uv).query(feats, k=1)[0] if len(uv) else np.full(len(feats), 99.0)
    nx, ny = max(2, int(width / cell)), max(2, int(height / cell))
    counts: dict[tuple[int, int], int] = {}
    for u, v in uv[:, :2]:
        i, j = int((u + width / 2) // cell), int(v // cell)
        if 0 <= i < nx and 0 <= j < ny:
            counts[(i, j)] = counts.get((i, j), 0) + 1
    W, H = 360, int(360 * height / max(width, 1))
    sx, sy = W / width, H / height
    out = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']
    for i in range(nx):
        for j in range(ny):
            n = counts.get((i, j), 0)
            if n == 0:
                col, op = "#eef0f2", "1"
            elif n <= 5:
                col, op = "#d5e2ee", "1"
            elif n <= 25:
                col, op = "#8fb3d1", "1"
            else:
                col, op = "#4f86b0", "1"
            x = i * cell * sx
            y = H - (j + 1) * cell * sy
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell * sx:.1f}" '
                       f'height="{cell * sy:.1f}" fill="{col}" opacity="{op}"/>')
    for k in range(len(feats)):
        d = fdist[k]
        col = "#2f9e6f" if d <= 0.1 else ("#d6a13a" if d <= 0.3 else "#c4553f")
        x = (feats[k, 0] + width / 2) * sx
        y = H - feats[k, 1] * sy
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.4" fill="{col}"/>')
    out.append("</svg>")
    return "".join(out)


def build(specs: list[str], out_dir: str | Path, *, title: str = "多立面拼合与偏差场",
          step: float = 0.5) -> dict[str, Any]:
    jobs: dict[str, str] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"face spec must be face=job, got {spec!r}")
        face, job = spec.split("=", 1)
        face = face.strip().lower()
        if face not in faces.FACES:
            raise ValueError(f"unknown face {face!r}; have {sorted(faces.FACES)}")
        jobs[face] = job.strip()

    fitted: dict[str, dict] = {}
    for face, job in jobs.items():
        fitted[face] = fit_face(job, face, step=step)

    allp, allc, allf = [], [], []
    for f, r in fitted.items():
        p = faces.place(f, r["uv"], r["depth"])
        allp.append(p)
        allc.append(r["colors"])
        allf.append(np.full(len(p), list(faces.FACES).index(f), np.uint8))
    pts = np.concatenate(allp) if allp else np.zeros((0, 3))
    cols = np.concatenate(allc) if allc else np.zeros((0, 3), np.uint8)
    fids = np.concatenate(allf) if allf else np.zeros(0, np.uint8)

    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "mosaic.npz", points=pts.astype(np.float32),
                        colors=cols.astype(np.uint8), face=fids)
    _ply(out / "mosaic.ply", pts, cols)

    covered = [f for f in fitted if fitted[f]["points"] > 0]
    summary = {}
    for f, r in fitted.items():
        m = r["fit"]
        cov = {tol: float((m["feat_dist"] <= tol).mean()) for tol in (0.1, 0.3, 0.5)}
        summary[f] = {"points": r["points"], "scale_m_per_unit": round(float(r["scale"]), 3),
                      "p50_m": round(float(m["p50"]), 3) if np.isfinite(m["p50"]) else None,
                      "coverage_50cm": round(cov[0.5], 3)}

    panels = []
    for f, (w, h, _kind) in faces.FACES.items():
        if f in fitted:
            svg = _field_svg(fitted[f]["uv"], fitted[f]["features"], w, h)
            meta = summary[f]
            sub = f"{meta['points']:,} 点 · p50 {meta['p50_m']} m · 覆盖 {meta['coverage_50cm'] * 100:.0f}%"
        else:
            svg = (f'<svg viewBox="0 0 360 300" xmlns="http://www.w3.org/2000/svg">'
                   f'<rect width="360" height="300" fill="#f1f2f4"/>'
                   f'<text x="180" y="155" text-anchor="middle" fill="#8b929b" '
                   f'font-size="14">无实测数据</text></svg>')
            sub = "未拍摄 / 未导入"
        panels.append(f'<div class="panel"><h3>{f} <small>{w} × {h} m</small></h3>{svg}'
                      f'<p>{sub}</p></div>')

    doc = _html(title, panels, summary, covered, len(pts))
    (out / "mosaic_report.html").write_text(doc, encoding="utf-8")
    (out / "mosaic.json").write_text(json.dumps(
        {"faces": summary, "covered": covered, "points": int(len(pts)),
         "files": {"npz": str(out / "mosaic.npz"), "ply": str(out / "mosaic.ply")}},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "out": str(out), "points": int(len(pts)), "covered": covered,
            "faces": summary, "files": {"npz": str(out / "mosaic.npz"),
                                        "ply": str(out / "mosaic.ply"),
                                        "report": str(out / "mosaic_report.html")}}


def _html(title, panels, summary, covered, points) -> str:
    rows = "".join(
        f"<tr><td>{f}</td><td>{m['points']:,}</td><td>{m['p50_m'] if m['p50_m'] is not None else '-'}</td>"
        f"<td>{m['coverage_50cm'] * 100:.0f}%</td></tr>"
        for f, m in summary.items())
    return f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>{title}</title>
<style>:root{{--ink:#1b1e23;--mut:#6a7280;--line:#dce1e8;--bg:#faf9f6}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.7 -apple-system,"Segoe UI","Noto Sans SC",sans-serif}}
.wrap{{max-width:1120px;margin:0 auto;padding:52px 40px 72px}}
h1{{font-size:32px;margin:0 0 6px;letter-spacing:-.02em}}.sub{{color:var(--mut);margin-bottom:24px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:26px}}
.panel{{background:#fff;border:1px solid var(--line);padding:18px}}
.panel h3{{margin:0 0 10px;font-size:16px;text-transform:uppercase;letter-spacing:.08em}}
.panel h3 small{{color:var(--mut);font-weight:400;text-transform:none;letter-spacing:0}}
.panel svg{{width:100%;height:auto}}.panel p{{margin:8px 0 0;color:var(--mut);font-size:13px}}
table{{width:100%;border-collapse:collapse;margin-top:28px;font-size:14px}}
td{{padding:8px 0;border-bottom:1px solid var(--line)}}td:last-child{{text-align:right;font-family:ui-monospace,monospace}}
.note{{border-left:3px solid #d6a13a;background:#fff;padding:12px 16px;margin-top:22px;font-size:14px}}
</style></head><body><div class="wrap">
<h1>{title}</h1><div class="sub">已覆盖 {len(covered)} / 4 个立面 · 合并 {points:,} 点 · 网格 2 m</div>
<div class="grid">{"".join(panels)}</div>
<table><tr><td>立面</td><td>点数</td><td>p50</td><td>0.5 m 覆盖</td></tr>{rows}</table>
<div class="note"><b>说明：</b>网格颜色表示实测密度（越深越密，白色为无数据）；边缘小点是特征偏差：绿色 ≤10 cm、琥珀 ≤30 cm、红色 &gt;30 cm。
未被拍摄的立面保持"无实测数据"，不用模板几何补数。</div>
</div></body></html>"""
