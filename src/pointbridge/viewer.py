"""Stage 5 - deliverable: a dependency-free WebGL viewer (single HTML file).

No CDN, no three.js: hand-written WebGL so the file opens offline and can be
mailed or published as-is.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
  :root{--bg:#0b0d10;--panel:rgba(18,21,26,.86);--line:#252b33;--tx:#e7ebf0;--dim:#8b95a3;--acc:#4ad0a8}
  *{box-sizing:border-box}
  html,body{margin:0;height:100%;background:var(--bg);color:var(--tx);overflow:hidden;
    font-family:"Segoe UI",-apple-system,"Microsoft YaHei",sans-serif;font-size:13px}
  #cv{position:fixed;inset:0;width:100%;height:100%;display:block;touch-action:none;cursor:grab}
  .panel{position:fixed;background:var(--panel);border:1px solid var(--line);border-radius:10px;
    backdrop-filter:blur(8px);padding:12px 14px}
  #hud{top:14px;left:14px;max-width:300px}
  #hud h1{margin:0 0 2px;font-size:15px;font-weight:600;letter-spacing:.2px}
  #hud .sub{color:var(--dim);font-size:11px;margin-bottom:10px}
  #hud .kv{display:grid;grid-template-columns:auto 1fr;gap:3px 10px;font-variant-numeric:tabular-nums}
  #hud .kv b{font-weight:500;color:#fff}
  #hud .kv span{color:var(--dim)}
  #ctrl{bottom:14px;left:14px;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
  #ctrl label{display:flex;gap:5px;align-items:center;color:var(--dim);cursor:pointer;user-select:none}
  #ctrl input{accent-color:var(--acc)}
  #objs{top:14px;right:14px;width:250px;max-height:60vh;overflow:auto}
  #objs h2{margin:0 0 8px;font-size:12px;letter-spacing:.6px;color:var(--dim);text-transform:uppercase}
  .o{padding:6px 8px;border:1px solid transparent;border-radius:7px;cursor:pointer}
  .o:hover{border-color:var(--line);background:#171b21}
  .o .n{display:flex;justify-content:space-between;gap:8px}
  .o .l{color:var(--acc);font-weight:500}
  .o .s{color:var(--dim);font-size:11px;font-variant-numeric:tabular-nums}
  #tip{position:fixed;pointer-events:none;background:#000c;border:1px solid var(--line);
    border-radius:6px;padding:4px 7px;font-size:11px;display:none;white-space:nowrap}
  #badge{position:fixed;bottom:14px;right:14px;color:#5d6673;font-size:11px;text-align:right;line-height:1.5}
</style>
</head>
<body>
<canvas id="cv"></canvas>
<div id="hud" class="panel">
  <h1>__TITLE__</h1>
  <div class="sub">点云世界 · __SUB__</div>
  <div class="kv" id="kv"></div>
</div>
<div id="objs" class="panel"><h2>Detected clusters</h2><div id="olist"></div></div>
<div id="ctrl" class="panel">
  <label><input type="checkbox" id="cPts" checked>点云</label>
  <label><input type="checkbox" id="cFloor" checked>地面/楼层</label>
  <label><input type="checkbox" id="cPath" checked>相机轨迹</label>
  <label><input type="checkbox" id="cObj" checked>对象包围盒</label>
  <label><input type="checkbox" id="cHeight">按高度着色</label>
  <label><input type="checkbox" id="cGrid" checked>网格</label>
</div>
<div id="tip"></div>
<div id="badge">拖拽旋转 · 滚轮缩放 · 右键平移<br>pointbridge WebGL viewer</div>
<script>
const DATA = __DATA__;
const cv = document.getElementById('cv');
const gl = cv.getContext('webgl', {antialias:true, premultipliedAlpha:false});
if(!gl){ document.body.innerHTML = '<p style="color:#f66;padding:20px">WebGL not available.</p>'; }

const VS_PT = `attribute vec3 aPos; attribute vec3 aCol; uniform mat4 uVP; uniform float uSize;
varying vec3 vCol; void main(){ vec4 p = uVP * vec4(aPos,1.0); gl_Position = p;
vCol = aCol; gl_PointSize = clamp(uSize * 24.0 / max(p.w, 0.4), 1.2, 9.0); }`;
const FS_PT = `precision mediump float; varying vec3 vCol;
void main(){ vec2 d = gl_PointCoord - vec2(0.5); if(dot(d,d) > 0.25) discard;
gl_FragColor = vec4(vCol, 1.0); }`;
const VS_LN = `attribute vec3 aPos; uniform mat4 uVP; void main(){ gl_Position = uVP * vec4(aPos,1.0); }`;
const FS_LN = `precision mediump float; uniform vec3 uCol; void main(){ gl_FragColor = vec4(uCol,1.0); }`;

function sh(t, src){ const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s);
  if(!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(s));
  return s; }
function prog(vs, fs){ const p = gl.createProgram(); gl.attachShader(p, sh(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p); return p; }
const pPt = prog(VS_PT, FS_PT), pLn = prog(VS_LN, FS_LN);

function buf(arr){ const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(arr), gl.STATIC_DRAW); return b; }

// ---- point cloud
const nPts = DATA.points.length;
const pos = new Float32Array(nPts * 3), col = new Float32Array(nPts * 3);
const hcol = new Float32Array(nPts * 3);
const zmin = DATA.meta.zmin, zmax = DATA.meta.zmax;
for(let i = 0; i < nPts; i++){
  const p = DATA.points[i];
  pos[i*3] = p[0]; pos[i*3+1] = p[1]; pos[i*3+2] = p[2];
  const c = [p[3]/255, p[4]/255, p[5]/255];
  col[i*3] = c[0]; col[i*3+1] = c[1]; col[i*3+2] = c[2];
  const t = (p[2] - zmin) / Math.max(zmax - zmin, 1e-6);
  // blue -> cyan -> yellow ramp
  hcol[i*3] = Math.min(1, 0.15 + t * 1.1);
  hcol[i*3+1] = Math.min(1, 0.35 + t * 0.7);
  hcol[i*3+2] = Math.max(0, 1.0 - t * 0.85);
}
const bPos = buf(pos), bCol = buf(col), bH = buf(hcol);

// ---- lines helpers
function lineBuf(segs){ const a = []; for(const s of segs){ a.push(...s[0], ...s[1]); } return a; }
const gridSegs = [];
const ext = DATA.meta.extent, st = Math.max(0.5, Math.round(Math.max(ext[0], ext[1]) / 12 * 2) / 2);
const gx0 = Math.floor(-ext[0] / 2 / st) * st, gx1 = Math.ceil(ext[0] / 2 / st) * st;
const gy0 = Math.floor(-ext[1] / 2 / st) * st, gy1 = Math.ceil(ext[1] / 2 / st) * st;
for(let x = gx0; x <= gx1 + 1e-6; x += st) gridSegs.push([[x, gy0, 0], [x, gy1, 0]]);
for(let y = gy0; y <= gy1 + 1e-6; y += st) gridSegs.push([[gx0, y, 0], [gx1, y, 0]]);
const bGrid = buf(lineBuf(gridSegs));

const pathSegs = [];
for(let i = 1; i < DATA.cameras.length; i++) pathSegs.push([DATA.cameras[i-1], DATA.cameras[i]]);
const bPath = buf(lineBuf(pathSegs));
const camMarks = [];
for(const c of DATA.cameras){ const s = DATA.meta.camSize;
  camMarks.push([[c[0], c[1], c[2]], [c[0], c[1], c[2] + s]]); }
const bCam = buf(lineBuf(camMarks));

const objSegs = [];
for(const o of DATA.objects){
  const a = o.min, b = o.max;
  const c = [[a[0],a[1],a[2]],[b[0],a[1],a[2]],[b[0],b[1],a[2]],[a[0],b[1],a[2]]];
  for(let i = 0; i < 4; i++){
    objSegs.push([c[i], c[(i+1)%4]]);
    objSegs.push([[c[i][0],c[i][1],b[2]], [c[(i+1)%4][0],c[(i+1)%4][1],b[2]]]);
    objSegs.push([[c[i][0],c[i][1],a[2]], [c[i][0],c[i][1],b[2]]]);
  }
}
const bObj = buf(lineBuf(objSegs));

const floorSegs = [];
if(DATA.floor.length > 1){
  for(let i = 0; i < DATA.floor.length; i++){
    const p = DATA.floor[i], q = DATA.floor[(i+1)%DATA.floor.length];
    floorSegs.push([[p[0],p[1],0.004],[q[0],q[1],0.004]]);
  }
}
const bFloor = buf(lineBuf(floorSegs));

// ---- camera / orbit
const view = {yaw: -2.2, pitch: 0.42, dist: DATA.meta.dist, target: DATA.meta.center.slice(), fov: 45};
function lookAt(eye, tgt, up){
  const z = [eye[0]-tgt[0], eye[1]-tgt[1], eye[2]-tgt[2]];
  const nz = Math.hypot(...z) || 1; z[0]/=nz; z[1]/=nz; z[2]/=nz;
  const x = [up[1]*z[2]-up[2]*z[1], up[2]*z[0]-up[0]*z[2], up[0]*z[1]-up[1]*z[0]];
  const nx = Math.hypot(...x) || 1; x[0]/=nx; x[1]/=nx; x[2]/=nx;
  const y = [z[1]*x[2]-z[2]*x[1], z[2]*x[0]-z[0]*x[2], z[0]*x[1]-z[1]*x[0]];
  return [x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
          -(x[0]*eye[0]+x[1]*eye[1]+x[2]*eye[2]),
          -(y[0]*eye[0]+y[1]*eye[1]+y[2]*eye[2]),
          -(z[0]*eye[0]+z[1]*eye[1]+z[2]*eye[2]), 1];
}
function perspective(fovy, aspect, near, far){
  const f = 1/Math.tan(fovy/2), nf = 1/(near-far);
  return [f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0];
}
function mul(a,b){ const o = new Float32Array(16);
  for(let i=0;i<4;i++) for(let j=0;j<4;j++){ let s=0; for(let k=0;k<4;k++) s += a[k*4+j]*b[i*4+k]; o[i*4+j]=s; } return o; }

function vp(){
  const cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
  const eye = [view.target[0] + view.dist*cp*Math.cos(view.yaw),
               view.target[1] + view.dist*cp*Math.sin(view.yaw),
               view.target[2] + view.dist*sp];
  const V = lookAt(eye, view.target, [0,0,1]);
  const P = perspective(view.fov*Math.PI/180, cv.width/cv.height, 0.05, view.dist*40);
  return {VP: mul(P, V), V, P, eye};
}

function resize(){
  const r = window.devicePixelRatio || 1;
  cv.width = Math.floor(innerWidth*r); cv.height = Math.floor(innerHeight*r);
  cv.style.width = innerWidth+'px'; cv.style.height = innerHeight+'px';
  gl.viewport(0,0,cv.width,cv.height); draw();
}

function bindPos(pr, b){ const loc = gl.getAttribLocation(pr, 'aPos');
  gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0); }

function drawLines(pr, b, count, rgb, VP){
  if(count === 0) return;
  gl.useProgram(pr);
  gl.uniformMatrix4fv(gl.getUniformLocation(pr,'uVP'), false, VP);
  gl.uniform3fv(gl.getUniformLocation(pr,'uCol'), rgb);
  bindPos(pr, b); gl.drawArrays(gl.LINES, 0, count);
}

function draw(){
  const {VP} = vp();
  gl.clearColor(0.043,0.051,0.063,1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);

  if(document.getElementById('cGrid').checked)
    drawLines(pLn, bGrid, gridSegs.length*2, [0.11,0.13,0.16], VP);
  if(document.getElementById('cFloor').checked)
    drawLines(pLn, bFloor, floorSegs.length*2, [0.32,0.82,0.66], VP);
  if(document.getElementById('cPath').checked){
    drawLines(pLn, bPath, pathSegs.length*2, [0.95,0.72,0.30], VP);
    drawLines(pLn, bCam, camMarks.length*2, [0.55,0.45,0.26], VP);
  }
  if(document.getElementById('cObj').checked)
    drawLines(pLn, bObj, objSegs.length*2, [0.35,0.55,0.85], VP);

  if(document.getElementById('cPts').checked && nPts){
    gl.useProgram(pPt);
    gl.uniformMatrix4fv(gl.getUniformLocation(pPt,'uVP'), false, VP);
    gl.uniform1f(gl.getUniformLocation(pPt,'uSize'), Math.max(0.6, view.dist/70));
    const lc = gl.getAttribLocation(pPt,'aCol');
    gl.bindBuffer(gl.ARRAY_BUFFER, document.getElementById('cHeight').checked ? bH : bCol);
    gl.enableVertexAttribArray(lc); gl.vertexAttribPointer(lc, 3, gl.FLOAT, false, 0, 0);
    bindPos(pPt, bPos); gl.drawArrays(gl.POINTS, 0, nPts);
  }
}

// ---- interaction
let drag = 0, lx = 0, ly = 0;
cv.addEventListener('pointerdown', e => { drag = e.button === 2 ? 2 : 1; lx = e.clientX; ly = e.clientY;
  cv.setPointerCapture(e.pointerId); cv.style.cursor = 'grabbing'; });
cv.addEventListener('pointerup', e => { drag = 0; cv.style.cursor = 'grab'; });
cv.addEventListener('pointermove', e => {
  if(!drag) return;
  const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
  if(drag === 1){ view.yaw -= dx * 0.006; view.pitch = Math.max(-1.45, Math.min(1.45, view.pitch + dy * 0.005)); }
  else {
    const v = vp().V;
    const right = [v[0], v[4], v[8]], fwd = [-v[2], -v[6], -v[10]];
    const k = view.dist * 0.0016;
    for(let i = 0; i < 3; i++) view.target[i] += (-right[i]*dx + fwd[i]*dy) * k;
  }
  draw();
});
cv.addEventListener('wheel', e => { e.preventDefault();
  view.dist *= Math.exp(Math.sign(e.deltaY) * 0.12);
  view.dist = Math.max(0.4, Math.min(4000, view.dist)); draw(); }, {passive:false});
cv.addEventListener('contextmenu', e => e.preventDefault());

// ---- hud
const kv = document.getElementById('kv');
const rows = DATA.meta.kv;
kv.innerHTML = rows.map(([k,v]) => `<span>${k}</span><b>${v}</b>`).join('');

const ol = document.getElementById('olist');
DATA.objects.slice(0, 24).forEach(o => {
  const el = document.createElement('div'); el.className = 'o';
  el.innerHTML = `<div class="n"><span class="l">${o.label}</span><span class="s">#${o.id}</span></div>
    <div class="s">${o.size.map(x => x.toFixed(2)).join(' × ')} m · ${o.n_points} pts</div>`;
  el.onclick = () => { view.target = o.center.slice(); view.dist = Math.max(1.2, view.dist*0.55); draw(); };
  ol.appendChild(el);
});
if(DATA.objects.length === 0) ol.innerHTML = '<div class="s" style="color:#8b95a3">none</div>';

addEventListener('resize', resize);
resize();
draw();
</script>
</body>
</html>
"""


def write_viewer(path: Path, world: dict, points: np.ndarray, colors: np.ndarray,
                 cameras: list[dict], *, max_points: int = 120_000, title: str = "PointBridge scene") -> Path:
    if len(points) > max_points:
        idx = np.linspace(0, len(points) - 1, max_points).round().astype(int)
        P, C = points[idx], colors[idx]
    else:
        P, C = points, colors
    meta_extent = (P.max(0) - P.min(0))
    center = ((P.max(0) + P.min(0)) / 2.0)
    radius = float(np.linalg.norm(meta_extent) / 2.0) or 1.0
    stats = world.get("stats", {})
    cal = world.get("calibration", {})

    packed = []
    for p, c in zip(P, C):
        packed.append([round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3),
                       int(c[0]), int(c[1]), int(c[2])])

    payload = {
        "points": packed,
        "cameras": [[round(float(v), 3) for v in c["center"]] for c in cameras],
        "objects": [{"id": o["id"], "label": o["label"], "min": o["bbox_min"],
                     "max": o["bbox_max"], "center": o["centroid"],
                     "size": o["size"], "n_points": o["n_points"]}
                    for o in world["layers"]["objects"]],
        "floor": world["layers"]["floor_plan"].get("polygon", []),
        "meta": {
            "center": [round(float(v), 3) for v in center],
            "dist": round(radius * 2.6 + 1.0, 3),
            "extent": [round(float(v), 3) for v in meta_extent],
            "zmin": round(float(P[:, 2].min()), 3),
            "zmax": round(float(P[:, 2].max()), 3),
            "camSize": round(max(0.12, radius * 0.05), 3),
            "kv": [
                ["点", f"{stats.get('points', 0):,}"],
                ["相机", str(stats.get("cameras", 0))],
                ["轨迹", f"{stats.get('trajectory_length_m', 0)} m"],
                ["地面", f"{stats.get('floor_area_m2', 0)} m²"],
                ["对象簇", str(stats.get("objects", 0))],
                ["尺度", cal.get("scale", {}).get("source", "?")],
                ["单位", cal.get("frame", {}).get("units", "?")],
            ],
        },
    }
    html = _TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    html = html.replace("__TITLE__", title).replace("__SUB__", cal.get("frame", {}).get("units", ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
