"""Facade fitting: register a measured cloud to a template facade and report deviation.

What this is for
----------------
A photo set that only walks the west front reconstructs a *relief*, not a solid:
the cloud is a few centimetres thick in depth and metres wide in the facade plane.
So the honest measurement is 2.5D - fit the facade plane, solve a 2D similarity
(scale + rotation + translation) against template features, then report residuals
and coverage. This is the "deviation report" step between a viewer page and an
engineering deliverable.
"""
from __future__ import annotations

import html as _html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

TEMPLATE_WIDTH = 43.5   # west front outer width, m
TEMPLATE_HEIGHT = 69.0  # tower top, m


# ---------------------------------------------------------------- template
def facade_features(step: float = 0.5) -> tuple[np.ndarray, list[tuple[str, np.ndarray]]]:
    """Edges of the west front: wall outline, towers, portals, rose, galleries.

    Returns (uv points Nx2, named groups). Only features are sampled - a solid
    wall would let a 2D ICP slide freely, edges are what pins it down.
    """
    groups: list[tuple[str, list[list[float]]]] = []

    def push(name: str, pts: list[list[float]]):
        groups.append((name, pts))

    def line(name, x0, y0, x1, y1):
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / step) + 1)
        t = np.linspace(0, 1, n)
        push(name, [[x0 + (x1 - x0) * k, y0 + (y1 - y0) * k] for k in t])

    def rect(name, x0, x1, y0, y1):
        line(name, x0, y0, x1, y0); line(name, x1, y0, x1, y1)
        line(name, x1, y1, x0, y1); line(name, x0, y1, x0, y0)

    def arc(name, cx, cy, r, a0, a1):
        n = max(2, int(abs(a1 - a0) * r / step) + 1)
        t = np.linspace(a0, a1, n)
        push(name, [[cx + r * math.cos(k), cy + r * math.sin(k)] for k in t])

    # 外墙 + 双塔
    rect("wall", -TEMPLATE_WIDTH / 2, TEMPLATE_WIDTH / 2, 0, 45)
    rect("tower_n", -21.4, -7.6, 45, TEMPLATE_HEIGHT)
    rect("tower_s", 7.6, 21.4, 45, TEMPLATE_HEIGHT)
    line("parapet", -21.4, TEMPLATE_HEIGHT, 21.4, TEMPLATE_HEIGHT)
    # 塔身百叶窗（每塔四条竖缝）
    for cx in (-14.5, 14.5):
        for dx in (-4.6, -1.6, 1.6, 4.6):
            rect("louvre", cx + dx - 0.55, cx + dx + 0.55, 50.5, 63.5)
    # 玫瑰窗
    arc("rose", 0, 21.5, 6.3, 0, 2 * math.pi)
    arc("rose_in", 0, 21.5, 2.3, 0, 2 * math.pi)
    # 国王廊 / 柱廊横线
    for y in (18.4, 20.6, 33.2, 35.4):
        line("gallery", -21.4, y, 21.4, y)
    for x in np.arange(-21.0, 21.1, 3.0):
        line("gallery_v", float(x), 18.4, float(x), 20.6)
    # 三座门：中门 + 侧门（矩形 + 半圆拱）
    for name, cx, w, h in (("portal_c", 0.0, 7.4, 13.0),
                           ("portal_n", -12.2, 4.9, 10.6),
                           ("portal_s", 12.2, 4.9, 10.6)):
        line(name, cx - w / 2, 0, cx - w / 2, h - w / 4)
        line(name, cx + w / 2, 0, cx + w / 2, h - w / 4)
        arc(name, cx, h - w / 4, w / 2, 0, math.pi)
    # 扶壁（外缘与塔间）
    for x0, x1 in ((-21.75, -20.4), (20.4, 21.75), (-8.2, -7.6), (7.6, 8.2)):
        rect("buttress", x0, x1, 0, 45)

    pts: list[list[float]] = []
    out: list[tuple[str, np.ndarray]] = []
    for name, arr in groups:
        if not arr:
            continue
        a = np.asarray(arr, dtype=np.float64)
        out.append((name, a))
        pts.extend(a.tolist())
    uniq = np.unique(np.round(np.asarray(pts, dtype=np.float64), 3), axis=0)
    return uniq, out


# ---------------------------------------------------------------- plane + frame
def fit_facade_plane(points: np.ndarray, iterations: int = 400,
                     seed: int = 0) -> dict[str, Any]:
    """RANSAC the dominant plane, then SVD-refine it and return frame vectors."""
    p = np.asarray(points, dtype=np.float64)
    rng = np.random.default_rng(seed)
    diag = float(np.linalg.norm(np.ptp(p, axis=0))) or 1.0
    th = 0.002 * diag
    best = (-1, None)
    for _ in range(iterations):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        d = -float(n @ a)
        cnt = int((np.abs(p @ n + d) < th).sum())
        if cnt > best[0]:
            best = (cnt, (n, d))
    n, d = best[1]
    inl = p[np.abs(p @ n + d) < 3 * th]
    if len(inl) >= 3:
        cen = inl.mean(axis=0)
        u, s, vt = np.linalg.svd(inl - cen, full_matrices=False)
        n = vt[-1] / np.linalg.norm(vt[-1])
        d = -float(n @ cen)
    return {"normal": n, "offset": d, "inliers": int(best[0]),
            "ratio": float(best[0] / len(p)), "thickness_m": float(th)}


def _up_from_cameras(job: Path | None, normal: np.ndarray) -> np.ndarray | None:
    if not job:
        return None
    path = Path(job) / "calib" / "cameras.json"
    if not path.exists():
        return None
    frames = json.loads(path.read_text(encoding="utf-8")).get("cameras", [])
    ups = []
    for f in frames:
        R = np.asarray(f["R"], dtype=np.float64)
        up = -R[1, :]  # R^T * [0,-1,0]
        n = up - normal * float(up @ normal)
        if np.linalg.norm(n) > 1e-6:
            ups.append(n / np.linalg.norm(n))
    if not ups:
        return None
    v = np.mean(ups, axis=0)
    if v @ np.array([0, 1, 0]) * 0 + v[1] < 0:  # prefer world-up when ambiguous
        v = -v
    return v / np.linalg.norm(v)


def plane_frame(points: np.ndarray, normal: np.ndarray, up_hint: np.ndarray | None,
                offset: float) -> dict[str, np.ndarray]:
    """u = horizontal in plane, v = up in plane, w = normal."""
    n = normal / np.linalg.norm(normal)
    if up_hint is None:
        # fall back: longest in-plane direction is horizontal for a facade
        basis = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float)
        tmp = basis - np.outer(n, n) @ basis.T
        up_hint = tmp[np.argmax(np.linalg.norm(tmp, axis=0))]
    v = up_hint - n * float(up_hint @ n)
    v /= np.linalg.norm(v)
    u = np.cross(v, n)
    u /= np.linalg.norm(u)
    cen = points.mean(axis=0)
    return {"u": u, "v": v, "n": n, "origin": cen, "offset": offset}


def project(points: np.ndarray, fr: dict[str, np.ndarray]) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64) - fr["origin"]
    return np.stack([p @ fr["u"], p @ fr["v"], p @ fr["n"]], axis=1)


# ---------------------------------------------------------------- 2D ICP
def _umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    cs, cd = src - mu_s, dst - mu_d
    cov = cd.T @ cs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1
    R = U @ S @ Vt
    var_s = (cs ** 2).sum() / len(src)
    s = float((D * np.diag(S)).sum() / var_s) if with_scale and var_s > 0 else 1.0
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def fit_facade(points_uv: np.ndarray, features: np.ndarray, *, iterations: int = 30,
               ) -> dict[str, Any]:
    """Similarity (s, R, t) mapping cloud uv -> template uv.

    Init by coarse grid search over rotation/scale (a facade has a strong
    preferred orientation), refine with trimmed feature-to-cloud ICP. Only
    feature correspondences drive the solve; wall interior points would
    otherwise pull the fit sideways.
    """
    from scipy.spatial import cKDTree

    uv = np.asarray(points_uv, dtype=np.float64)
    lo = np.percentile(uv[:, :2], 0.5, axis=0)
    hi = np.percentile(uv[:, :2], 99.5, axis=0)
    keep = np.all((uv[:, :2] >= lo) & (uv[:, :2] <= hi), axis=1)
    src = uv[keep][:, :2]
    dst = np.asarray(features, dtype=np.float64)
    su = float(hi[0] - lo[0]) or 1.0
    s0 = TEMPLATE_WIDTH / su
    c_src = np.median(src, axis=0)
    c_dst = dst.mean(axis=0)

    fsub = dst[np.linspace(0, len(dst) - 1, min(2500, len(dst))).astype(int)]
    best = (1e9, 0.0, s0, np.zeros(2))
    for deg in np.arange(-8, 8.1, 2.0):
        th = math.radians(deg)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        for s in s0 * np.array([0.85, 0.92, 1.0, 1.08, 1.15]):
            t = c_dst - s * (R @ c_src)
            q = s * (src @ R.T) + t
            tree = cKDTree(q)
            d = tree.query(fsub, k=1)[0]
            score = float(np.median(np.sort(d)[: int(len(d) * 0.8)]) ) if len(d) else 1e9
            if score < best[0]:
                best = (score, th, float(s), t)
    _, th, s, t = best
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    hist = []
    for it in range(iterations):
        q = s * (src @ R.T) + t
        tree = cKDTree(q)
        d, idx = tree.query(dst, k=1)
        good = d <= max(1.2, float(np.quantile(d, 0.75)))
        if good.sum() < 30:
            break
        ds, dR, dt = _umeyama(q[idx[good]], dst[good])
        ds = float(np.clip(ds, 0.9, 1.1))
        s_new = ds * s
        R_new = dR @ R
        t_new = ds * (dR @ t) + dt
        change = abs(s_new - s) / s + float(np.linalg.norm(t_new - t)) / max(TEMPLATE_WIDTH, 1)
        s, R, t = s_new, R_new, t_new
        hist.append({"iter": it, "s": round(s, 4), "change": round(change, 5)})
        if change < 1e-4:
            break
    cloud = s * (src @ R.T) + t
    tree = cKDTree(cloud)
    d_feat = tree.query(dst, k=1)[0]
    near = d_feat[d_feat <= 2.0]
    return {"scale": float(s), "R": R, "t": t, "cloud_uv": cloud,
            "feat_dist": d_feat, "near": near,
            "rms": float(np.sqrt((near ** 2).mean())) if len(near) else float("nan"),
            "p50": float(np.median(near)) if len(near) else float("nan"),
            "p95": float(np.percentile(near, 95)) if len(near) else float("nan"),
            "hist": hist, "src_keep": keep}


def deviation_color(d: np.ndarray, scale_m: float) -> list[str]:
    """green <=5 cm, amber <=20 cm, red beyond (thresholds relative to facade size)."""
    g = _html.escape
    out = []
    for v in d:
        vm = v * scale_m
        if vm <= 0.05:
            out.append("#2f9e6f")
        elif vm <= 0.2:
            out.append("#d6a13a")
        else:
            out.append("#c4553f")
    return out


def _svg(points_uv: np.ndarray, features: np.ndarray, fdist: np.ndarray, width: int = 900,
         height: int = 760) -> str:
    feat_min, feat_max = features.min(axis=0), features.max(axis=0)
    pad = 4.0
    lo = np.minimum(feat_min, points_uv[:, :2].min(axis=0)) - pad
    hi = np.maximum(feat_max, points_uv[:, :2].max(axis=0)) + pad
    span = np.maximum(hi - lo, 1.0)
    sx = width / span[0]
    sy = height / span[1]
    sc = min(sx, sy)

    def to_px(x, y):
        return (x - lo[0]) * sc + (width - span[0] * sc) / 2, \
               height - ((y - lo[1]) * sc + (height - span[1] * sc) / 2)

    # cloud as muted dots (subsample)
    idx = np.linspace(0, len(points_uv) - 1, min(12000, len(points_uv))).astype(int)
    dots = []
    for i in idx:
        x, y = to_px(points_uv[i, 0], points_uv[i, 1])
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="0.9" fill="#9aa3ad" opacity=".55"/>')
    # features coloured by distance to cloud (in metres, via caller scaling done outside)
    cols = deviation_color(fdist, 1.0)
    feats = []
    for k in range(len(features)):
        x, y = to_px(features[k, 0], features[k, 1])
        feats.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.6" fill="{cols[k]}"/>')
    return (f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
            + "".join(dots) + "".join(feats) + "</svg>")


# ---------------------------------------------------------------- report
def build(job: str | Path, out: str | Path, *, template: str = "notre-dame",
          title: str = "立面配准与偏差报告", step: float = 0.5) -> dict[str, Any]:
    from .procgen import read_job_points

    pts, _cols = read_job_points(job)
    plane = fit_facade_plane(pts)
    up = _up_from_cameras(Path(job).expanduser().resolve(), plane["normal"])
    fr = plane_frame(pts, plane["normal"], up, plane["offset"])
    uv = project(pts, fr)
    feats, groups = facade_features(step)

    fitr = fit_facade(uv, feats)
    s = fitr["scale"]
    keep = fitr["src_keep"]
    cloud_m = fitr["cloud_uv"]
    fdist_m = fitr["feat_dist"]
    coverage = {tol: float((fdist_m <= tol).mean()) for tol in (0.1, 0.3, 0.5, 1.0)}

    metrics = {
        "points": int(keep.sum()) if keep is not None else int(len(pts)),
        "points_total": int(len(pts)),
        "features": int(len(feats)),
        "plane_inlier_ratio": round(plane["ratio"], 3),
        "relief_thickness_m_p95": round(float(np.percentile(np.abs(uv[keep, 2]) * s, 95)), 3),
        "scale_m_per_unit": round(float(s), 4),
        "rotation_deg": round(float(np.degrees(np.arctan2(fitr["R"][1, 0], fitr["R"][0, 0]))), 3),
        "rms_m": round(float(fitr["rms"]), 3) if np.isfinite(fitr["rms"]) else None,
        "p50_m": round(float(fitr["p50"]), 3) if np.isfinite(fitr["p50"]) else None,
        "p95_m": round(float(fitr["p95"]), 3) if np.isfinite(fitr["p95"]) else None,
        "bbox_m": [round(float(x), 2) for x in np.ptp(cloud_m, axis=0)],
        "coverage": coverage,
    }
    p50 = metrics["p50_m"] if metrics["p50_m"] is not None else 99.0
    p95 = metrics["p95_m"] if metrics["p95_m"] is not None else 99.0
    verdict = "pass" if (p50 <= 0.12 and p95 <= 0.6 and coverage[0.5] >= 0.7) else \
              ("warn" if p50 <= 0.35 and coverage[0.3] >= 0.3 else "fail")

    svg = _svg(cloud_m, feats, fdist_m)
    html_doc = _report_html(title, metrics, verdict, svg, template)
    outp = Path(out).expanduser().resolve()
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(html_doc, encoding="utf-8")
    js = outp.with_suffix(".json")
    js.write_text(json.dumps({"metrics": metrics, "verdict": verdict,
                              "template": template}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "report": str(outp), "metrics": metrics, "verdict": verdict,
            "json": str(js), "bytes": len(html_doc.encode("utf-8"))}


def _report_html(title: str, m: dict, verdict: str, svg: str, template: str) -> str:
    color = {"pass": "#2f9e6f", "warn": "#d6a13a", "fail": "#c4553f"}[verdict]
    rows = [
        ("实测点", f"{m['points']:,}"),
        ("立面平面内点比", f"{m['plane_inlier_ratio'] * 100:.1f}%"),
        ("点云浮雕厚度 P95", f"{m['relief_thickness_m_p95']} m"),
        ("解出尺度", f"1 单位 = {m['scale_m_per_unit']} m"),
        ("立面内旋转", f"{m['rotation_deg']}°"),
        ("配准 RMS", f"{m['rms_m']} m"),
        ("残差中位 / P95", f"{m['p50_m']} / {m['p95_m']} m"),
        ("实测包围盒", f"{m['bbox_m'][0]} × {m['bbox_m'][1]} m"),
    ]
    cov = m["coverage"]
    cov_rows = "".join(
        f"<div class='cov'><b>{tol} m</b><span>{v * 100:.0f}%</span></div>"
        for tol, v in cov.items())
    table = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    return f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>{title}</title><style>
:root{{--ink:#1c1f24;--mut:#6a7280;--line:#d9dee6;--bg:#fbfaf7}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.7 -apple-system,"Segoe UI","Noto Sans SC",sans-serif}}
.wrap{{max-width:1180px;margin:0 auto;padding:56px 40px 80px}}
h1{{font-size:34px;line-height:1.25;margin:0 0 8px;letter-spacing:-.02em}}
.sub{{color:var(--mut);margin-bottom:28px}}
.verdict{{display:inline-block;padding:5px 12px;border-radius:3px;color:#fff;background:{color};
font:600 12px/1 ui-monospace,monospace;letter-spacing:.14em;text-transform:uppercase}}
.grid{{display:grid;grid-template-columns:1.05fr .95fr;gap:36px;margin-top:28px}}
svg{{width:100%;height:auto;background:#fff;border:1px solid var(--line)}}
table{{width:100%;border-collapse:collapse;font-size:14px}}
td{{padding:9px 0;border-bottom:1px solid var(--line)}}td:last-child{{text-align:right;
font-family:ui-monospace,monospace}}
.cov{{display:flex;justify-content:space-between;border-bottom:1px solid var(--line);padding:6px 0;
font-family:ui-monospace,monospace;font-size:13px}}
h2{{font-size:15px;letter-spacing:.12em;text-transform:uppercase;color:var(--mut);
margin:36px 0 10px;font-weight:600}}
.note{{border-left:3px solid {color};padding:12px 16px;background:#fff;margin-top:24px;font-size:14px}}
.legend{{display:flex;gap:18px;font-size:13px;color:var(--mut);margin-top:10px}}
.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}}
@media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body><div class="wrap">
<span class="verdict">{verdict}</span>
<h1>{title}</h1>
<div class="sub">模板 {template} · 西立面 {TEMPLATE_WIDTH} × {TEMPLATE_HEIGHT} m · 程序化特征配准，非全楼扫描比对</div>
<div class="grid"><div>{svg}
<div class="legend"><span><i class="dot" style="background:#2f9e6f"></i>≤5 cm</span>
<span><i class="dot" style="background:#d6a13a"></i>≤20 cm</span>
<span><i class="dot" style="background:#c4553f"></i>&gt;20 cm</span>
<span><i class="dot" style="background:#9aa3ad"></i>实测点</span></div></div>
<div><table>{table}</table><h2>特征覆盖率</h2>{cov_rows}</div></div>
<div class="note"><b>怎么读：</b>这不是全楼精度。照片只覆盖西立面，点云在深度方向只有
{m['relief_thickness_m_p95']} m 厚，属于 2.5D 浮雕；配准解的是立面内的尺度、旋转与平移，
残差和覆盖率只对西立面成立。塔楼、中殿、后殿、街区仍是模板几何，不能用于竣工测量。</div>
</div></body></html>"""
