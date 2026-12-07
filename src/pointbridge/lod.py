"""Progressive LOD viewer: one HTML file, coarse level first, finer levels streamed in.

Not a tiled network client - a single-file viewer that starts from ~2% of the
cloud and appends chunks, so a 700k-point building opens immediately instead of
blocking on one 9 MB buffer.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np

LEVEL_FRACTIONS = (0.02, 0.06, 0.15, 0.40, 1.0)
THREE_PATH = Path(__file__).with_name("templates") / "three.min.js"


def _b64(arr: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode()


def make_levels(pts: np.ndarray, cols: np.ndarray,
                fractions: tuple[float, ...] = LEVEL_FRACTIONS) -> list[dict[str, Any]]:
    """Cumulative chunks: each level only carries points not yet sent.

    Level 0 is a uniform 2% sample; every next level appends a slice of one fixed
    random permutation, so the sum of all chunks equals the cloud exactly.
    """
    n = len(pts)
    rng = np.random.default_rng(7)
    perm = rng.permutation(n)
    targets = sorted({min(n, max(300, int(round(n * f)))) for f in fractions} | {n})
    levels: list[dict[str, Any]] = []
    prev = 0
    for i, t in enumerate(targets):
        if t <= prev:
            continue
        idx = np.sort(perm[prev:t])
        p = pts[idx].astype(np.float32)
        c = cols[idx].astype(np.uint8)
        levels.append({"label": f"L{i}", "n": int(len(p)), "total": int(t),
                       "pos": _b64(p, "<f4"), "col": _b64(c, "<u1")})
        prev = t
    return levels


def read_cloud(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    p = Path(path).expanduser().resolve()
    if p.suffix == ".npz":
        z = np.load(p, allow_pickle=True)
        return np.asarray(z["points"], np.float64), np.asarray(z["colors"], np.uint8)
    if p.suffix.lower() == ".ply":
        with open(p, "rb") as f:
            head = f.read(3000).decode("ascii", "ignore")
            n = int([l for l in head.splitlines() if l.startswith("element vertex")][0].split()[-1])
            body = f.read()
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                       ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        rec = np.frombuffer(body[: n * dt.itemsize], dtype=dt)
        pts = np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(np.float64)
        cols = np.stack([rec["red"], rec["green"], rec["blue"]], axis=1)
        return pts, cols
    raise ValueError(f"unsupported cloud format {p.suffix}")


def build(src: str | Path, out: str | Path, *, title: str = "点云 LOD 浏览器") -> dict[str, Any]:
    pts, cols = read_cloud(src)
    if len(pts) == 0:
        raise ValueError("empty cloud")
    levels = make_levels(pts, cols)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    center = ((lo + hi) / 2).tolist()
    diag = float(np.linalg.norm(hi - lo))
    three = THREE_PATH.read_text(encoding="utf-8")
    html = (_TEMPLATE.replace("__THREE__", three)
            .replace("__TITLE__", title)
            .replace("__LEVELS__", json.dumps(levels, separators=(",", ":")))
            .replace("__CENTER__", json.dumps([round(float(x), 2) for x in center]))
            .replace("__DIAG__", f"{diag:.2f}")
            .replace("__TOTAL__", f"{len(pts):,}")
            .replace("__TOTALNUM__", str(len(pts))))
    outp = Path(out).expanduser().resolve()
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(html, encoding="utf-8")
    return {"ok": True, "out": str(outp), "points": int(len(pts)),
            "levels": [lv["total"] for lv in levels], "bytes": len(html.encode("utf-8"))}


_TEMPLATE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
html,body{margin:0;height:100%;background:#0d1014;overflow:hidden;color:#e7ebf0;
font:14px/1.6 -apple-system,"Segoe UI","Noto Sans SC",sans-serif}
#c{position:fixed;inset:0;display:block;z-index:0}
.hud{position:fixed;left:28px;top:26px;pointer-events:none;z-index:2}
.hud h1{font-size:20px;margin:0 0 4px;letter-spacing:.02em}
.hud .meta{color:#8b96a5;font:12px/1.7 ui-monospace,monospace}
#levels{position:fixed;right:28px;top:26px;z-index:2;text-align:right;font:12px/1.9 ui-monospace,monospace;color:#8b96a5}
#levels b{color:#e7ebf0}
.bar{position:fixed;left:0;right:0;bottom:0;z-index:2;height:2px;background:#1b2028}
.bar i{display:block;height:100%;width:0;background:#6ea8ff;transition:width .4s}
</style></head><body>
<div class="hud"><h1>__TITLE__</h1><div class="meta">__TOTAL__ 点 · 拖拽旋转 · 滚轮缩放 · 双击复位</div></div>
<div id="levels"></div><div class="bar"><i id="bar"></i></div>
<script>__THREE__</script>
<script>
const LEVELS = __LEVELS__, CENTER = __CENTER__, DIAG = __DIAG__;
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
renderer.setSize(innerWidth, innerHeight);
renderer.domElement.id = 'c';
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d1014);
const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 1, DIAG * 40);
const target = new THREE.Vector3(CENTER[0], CENTER[1], CENTER[2]);
let theta = 0.55, phi = 1.12, radius = DIAG * 0.62;
function placeCamera(){
  camera.position.set(
    target.x + radius * Math.sin(phi) * Math.cos(theta),
    target.y + radius * Math.cos(phi),
    target.z + radius * Math.sin(phi) * Math.sin(theta));
  camera.lookAt(target);
}
placeCamera();
addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight); });

function dec(b64){const s=atob(b64), n=s.length, u=new Uint8Array(n); for(let i=0;i<n;i++)u[i]=s.charCodeAt(i); return u;}
function f32(b64){return new Float32Array(dec(b64).buffer);}

let loaded = 0, next = 0, total = __TOTALNUM__;
const levelsEl = document.getElementById('levels'), bar = document.getElementById('bar');
function addLevel(i){
  const lv = LEVELS[i];
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(f32(lv.pos), 3));
  geo.setAttribute('color', new THREE.BufferAttribute(dec(lv.col), 3, true));
  const mat = new THREE.PointsMaterial({ size: 2.2, vertexColors: true, sizeAttenuation: false });
  const pts = new THREE.Points(geo, mat);
  scene.add(pts);
  loaded += lv.n;
  levelsEl.innerHTML = '<b>' + lv.label + '</b> ' + lv.total.toLocaleString() +
    ' 点<br>已载入 ' + loaded.toLocaleString() + ' / ' + total.toLocaleString();
  bar.style.width = ((i + 1) / LEVELS.length * 100) + '%';
}
function pump(){ if(next >= LEVELS.length) return; addLevel(next++); setTimeout(pump, 420); }
pump();

let drag = null;
renderer.domElement.addEventListener('pointerdown', e => { drag = {x:e.clientX, y:e.clientY};
  renderer.domElement.setPointerCapture(e.pointerId); });
renderer.domElement.addEventListener('pointermove', e => {
  if(!drag) return;
  theta -= (e.clientX - drag.x) * 0.006;
  phi = Math.max(0.15, Math.min(1.55, phi + (e.clientY - drag.y) * 0.005));
  drag = {x:e.clientX, y:e.clientY}; placeCamera();
});
renderer.domElement.addEventListener('pointerup', () => drag = null);
renderer.domElement.addEventListener('wheel', e => {
  e.preventDefault();
  radius = Math.max(DIAG * 0.18, Math.min(DIAG * 4, radius * Math.exp(e.deltaY * 0.0012)));
  placeCamera();
}, {passive:false});
renderer.domElement.addEventListener('dblclick', () => { theta = 0.55; phi = 1.12; radius = DIAG * 0.62; placeCamera(); });
function frame(){ renderer.render(scene, camera); requestAnimationFrame(frame); }
frame();
</script></body></html>"""
