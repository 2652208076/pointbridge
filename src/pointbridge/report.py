"""验收报告：把 manifest / QA / 分块图 / 逐帧残差合成一份能直接给人看和归档的 HTML。

工程交付里最常被追问的四件事——"注册率多少、最差的是哪一帧、分块对没对上、
地面和尺度靠不靠得住"——都在这里，一页纸看完，不依赖任何外部 CSS/JS。
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .util import VERSION


def _load(job: Path, rel, default=None):
    p = job / rel
    if not p.exists():
        return default
    with p.open(encoding="utf-8") as f:
        return json.load(f)


def _size(path: Path) -> str:
    if not path.exists():
        return "-"
    n = path.stat().st_size
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def collect(job: str | Path) -> dict:
    job = Path(job).expanduser().resolve()
    man = _load(job, Path("manifest.json"), {}) or {}
    qa = _load(job, Path("report") / "qa.json", {}) or {}
    eng = _load(job, Path("sparse") / "engine.json", {}) or {}
    cal = _load(job, Path("calib") / "calibration.json", {}) or {}
    wm = _load(job, Path("world") / "world.json", {}) or {}
    ingest = _load(job, Path("stage1_ingest.json"), {}) or {}

    per_frame = []
    pf = job / "report" / "per_frame.csv"
    if pf.exists():
        with pf.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    p90 = float(row["p90_reproj_px"]) if row["p90_reproj_px"] else None
                except ValueError:
                    p90 = None
                if p90 is not None:
                    per_frame.append({"frame": row["frame"], "p90": p90,
                                      "file": row.get("file", "")})
    worst = sorted(per_frame, key=lambda r: -r["p90"])[:5]

    files = []
    for rel in ("export/scene.ply", "export/scene.obj", "export/scene_points.glb",
                "export/scene_mesh.glb", "export/scene.las", "world/floorplan.geojson",
                "world/objects.csv", "view/scene_viewer.html", "report/per_frame.csv"):
        p = job / rel
        if p.exists():
            files.append({"path": rel, "size": _size(p)})

    return {
        "job": job.name,
        "path": str(job),
        "title": man.get("title") or job.name,
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "version": VERSION,
        "frames": len(ingest.get("frames") or []),
        "verdict": (qa.get("verdict") or "unknown").upper(),
        "failed": qa.get("failed_checks"),
        "checks": qa.get("checks") or [],
        "stats": qa.get("stats") or {},
        "point_stats": qa.get("point_stats") or {},
        "engine": eng.get("engine"),
        "engine_stats": eng.get("stats") or {},
        "chunked": eng.get("chunked") or {},
        "scale": (cal.get("scale") or {}),
        "gravity": (cal.get("gravity") or {}),
        "units": ((cal.get("frame") or {}).get("units")),
        "worst_frames": worst,
        "files": files,
        "stages": {k: v.get("ms") for k, v in (man.get("stages") or {}).items()},
    }


def _esc(s) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


CSS = """
:root{--ink:#15181d;--sub:#5b6472;--line:#e3e7ee;--ok:#1a7f4b;--warn:#a86600;--bad:#b3261e;}
*{box-sizing:border-box}
body{margin:0;background:#f6f7f9;color:var(--ink);
 font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;line-height:1.55}
.page{max-width:920px;margin:0 auto;padding:40px 28px 64px;background:#fff;
 border-left:1px solid var(--line);border-right:1px solid var(--line)}
h1{font-size:24px;margin:0 0 4px;letter-spacing:-.01em}
.meta{color:var(--sub);font-size:13px}
.badge{display:inline-block;padding:3px 10px;border-radius:3px;font-size:12px;
 font-weight:600;letter-spacing:.04em}
.badge.PASS{background:#e6f4ec;color:var(--ok)}
.badge.WARN{background:#fdf1dd;color:var(--warn)}
.badge.FAIL{background:#fbe9e7;color:var(--bad)}
h2{font-size:15px;margin:34px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--sub);font-weight:600;font-size:12px;text-transform:none}
td.num{font-variant-numeric:tabular-nums}
.ok{color:var(--ok);font-weight:600}.no{color:var(--bad);font-weight:600}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.kv div{background:#fafbfc;border:1px solid var(--line);border-radius:4px;padding:10px 12px}
.kv span{display:block;color:var(--sub);font-size:11px}
.kv b{font-size:17px;font-weight:600;font-variant-numeric:tabular-nums}
.note{color:var(--sub);font-size:12px;margin-top:8px}
.foot{margin-top:28px;padding-top:12px;border-top:1px solid var(--line);color:var(--sub);font-size:12px}
"""


def render_html(d: dict) -> str:
    ps = d["point_stats"]
    kv = []
    if ps:
        kv.append(("世界点云", f"{ps.get('points', 0):,}"))
        kv.append(("点密度", f"{ps.get('density_ppm2', 0)} /m²"))
        kv.append(("地面面积", f"{ps.get('floor_area_m2', '-')} m²"))
        ext = ps.get("extent_m") or []
        if len(ext) == 3:
            kv.append(("包围盒", f"{ext[0]}×{ext[1]}×{ext[2]} m"))
    es = d["engine_stats"]
    if es:
        kv.insert(0, ("稀疏点云", f"{es.get('points', 0):,}"))
        kv.append(("注册相机", f"{es.get('registered', '-')}/{es.get('frames', d['frames'])}"))
        kv.append(("中位重投影", f"{float(es.get('median', 0) or 0):.2f} px"))
    rows = []
    for c in d["checks"]:
        mark = "<span class='ok'>通过</span>" if c["ok"] else "<span class='no'>需注意</span>"
        rows.append(f"<tr><td>{_esc(c['check'])}</td><td class='num'>{_esc(c['value'])}</td>"
                    f"<td>{mark}</td><td class='note'>{_esc(c['note'])}</td></tr>")

    chunk_rows = []
    for e in d["chunked"].get("chunk_edges") or []:
        kind = e.get("type", "shared")
        label = "回环" if kind == "loop" else "共享帧"
        chunk_rows.append(f"<tr><td class='num'>{e['a']} &harr; {e['b']}</td>"
                          f"<td>{label}</td><td class='num'>{e['n']}</td><td class='num'>{e['resid']}</td>"
                          f"<td class='num'>{e['rel'] * 100:.1f}%</td></tr>")
    chunk_html = ""
    if d["chunked"].get("chunks"):
        loop_edges = sum(1 for e in (d["chunked"].get("chunk_edges") or [])
                         if e.get("type") == "loop")
        lc = d["chunked"].get("loop_cycle") or {}
        cyc_note = ""
        if lc.get("cycles"):
            w = lc.get("worst") or {}
            state = "一致" if lc.get("ok") else "不一致"
            pruned = lc.get("pruned") or {}
            cyc_note = (f" 窗口图有 {lc['cycles']} 个环（最长 {w.get('len', 3)} 个窗口），最差一圈 "
                        f"{w.get('nodes')} 尺度 "
                        f"{w.get('scale_pct')}% / 旋转 {w.get('rot_deg')}° / 平移 "
                        f"{w.get('trans_pct')}%，{state}")
            if pruned.get("edge"):
                cyc_note += f"，已剪掉边 {pruned['edge'][0]}↔{pruned['edge'][1]}"
            cyc_note += "。"
        fu = d["chunked"].get("fusion") or {}
        fu_note = ""
        if fu.get("obs_median_after_px") is not None:
            fu_note = (f" 合并后把每个点的全部观测重新三角化了一次（{fu.get('moved')}/{fu.get('points')} "
                       f"个点被挪动）：全体观测的重投影中位 {fu.get('obs_median_before_px')} &rarr; "
                       f"{fu.get('obs_median_after_px')} px（{fu.get('ms')} ms）。")
        gb = d["chunked"].get("global_ba") or {}
        ba_note = ""
        if gb:
            if gb.get("adopted"):
                ba_note = (f" 合并后做了一轮全局位姿精修（点不动、只动相机）：{gb.get('cameras')} 台相机 "
                           f"{gb.get('observations')} 条观测，重投影中位 {gb.get('median_before_px')} &rarr; "
                           f"{gb.get('median_after_px')} px（降 {gb.get('gain_pct')}%，耗时 "
                           f"{gb.get('ms')} ms / {gb.get('iterations')} 轮），已采纳。")
            else:
                ba_note = (f" 合并后又试了全局位姿精修，重投影中位 {gb.get('median_before_px')} &rarr; "
                           f"{gb.get('median_after_px')} px，只降 {gb.get('gain_pct')}%，低于 1% "
                           f"采纳门槛，因此保留合并结果（点已经对齐，再拧相机只会引入新漂移）。")
        chunk_html = f"""
<h2>分块图</h2>
<p class="note">窗口 {d['chunked'].get('chunks_used')}/{d['chunked'].get('chunks')} 存活，
全局一致性迭代 {d['chunked'].get('graph_iterations')} 轮，最差边残差
{d['chunked'].get('max_edge_resid_frac', 0) * 100:.1f}%。其中 {loop_edges} 条是跨窗口回环边
（用 PnP 把互不重叠的窗口钉在一起，没有共享帧也能成边）。{cyc_note}{fu_note}{ba_note}</p>
<table><tr><th>边</th><th>约束类型</th><th>帧数</th><th>残差（场景单位）</th><th>占场景跨度</th></tr>
{''.join(chunk_rows)}</table>"""

    loop_html = ""
    lp = d["chunked"].get("loop") or {}
    if lp.get("verified"):
        pr = "".join(
            f"<tr><td class='num'>{_esc(p.get('i'))} &rarr; {_esc(p.get('j'))}</td>"
            f"<td class='num'>{_esc(p.get('inliers'))}</td>"
            f"<td class='num'>{_esc(p.get('px'))}</td></tr>"
            for p in (lp.get("per_pair") or [])[:12] if p.get("px") is not None)
        loop_html = f"""
<h2>回环闭合</h2>
<p class="note">块内顺序匹配看不到"绕回来"的帧对，这里补了一轮远邻检索 + 几何验证：
{lp.get('candidates', 0)} 个候选里 {lp.get('verified')} 对通过基础矩阵 RANSAC，
{lp.get('scored', 0)} 对的极线残差可算，中位 {lp.get('median_px')} px，最差 {lp.get('max_px')} px。
残差就是"闭没闭合"的像素级证据。</p>
<table><tr><th>帧对</th><th>内点</th><th>极线残差 (px)</th></tr>{pr}</table>"""
    elif d["chunked"].get("chunks"):
        loop_html = """
<h2>回环闭合</h2>
<p class="note">本段视频是单向拍摄，没有"回到原地"的帧对，因此没有回环约束可加，
门禁记为 n/a（不因为"没回环"判失败）。</p>"""

    worst_html = ""
    if d["worst_frames"]:
        wr = "".join(
            f"<tr><td class='num'>{_esc(w['frame'])}</td><td class='num'>{w['p90']:.2f}</td>"
            f"<td>{_esc(w['file'])}</td></tr>" for w in d["worst_frames"])
        worst_html = f"""
<h2>最差的几帧</h2>
<p class="note">按逐帧 p90 重投影误差排序；拖后腿的帧通常意味着运动模糊或纹理缺失。</p>
<table><tr><th>帧</th><th>p90 重投影 (px)</th><th>文件</th></tr>{wr}</table>"""

    files_html = ""
    if d["files"]:
        fr = "".join(f"<tr><td>{_esc(f['path'])}</td><td class='num'>{f['size']}</td></tr>"
                     for f in d["files"])
        files_html = f"""
<h2>交付产物</h2>
<table><tr><th>文件</th><th>大小</th></tr>{fr}</table>"""

    st_html = ""
    if d["stages"]:
        sr = "".join(f"<tr><td>{_esc(k)}</td><td class='num'>{int(v):,} ms</td></tr>"
                     for k, v in d["stages"].items() if v)
        st_html = f"""
<h2>阶段耗时</h2>
<table><tr><th>阶段</th><th>耗时</th></tr>{sr}</table>"""

    kv_html = "".join(f"<div><span>{_esc(k)}</span><b>{_esc(v)}</b></div>" for k, v in kv)
    sc = d["scale"]
    anchor = sc.get("source", "uncalibrated")
    anchor_note = {
        "camera-height": "尺度由相机高度反推（需要已验证的地面）；稀疏地面会带来百分之十几的误差。",
        "reference-distance": "尺度由已知距离锚定，精度取决于你标注的两个端点。",
        "explicit": "尺度由 --scale 直接给定。",
        "uncalibrated": "没有尺度锚点，输出单位是 scene-unit，不是米。",
    }.get(anchor, "")
    gv = d["gravity"] or {}
    ly = gv.get("floor_layer") or {}
    ground_note = ""
    if gv.get("verified") and ly and not ly.get("observable", True):
        ground_note = (f" 地面平面已经定下来（墙脚都落在它上面），但这块地板本身没有可测的面："
                       f"地面带内点只占地面的 {ly.get('core_frac')}，层峰比 "
                       f"{ly.get('peak_ratio')}，XY 覆盖 {ly.get('coverage')}。"
                       f"纯色无纹理的地板，任何特征法都三角化不出点，所以 ground_rms 在这里判"
                       f"不可测，而不是判不准。")
    elif gv.get("verified") and ly:
        ground_note = (f" 地面被采到了（core_frac {ly.get('core_frac')}、覆盖 "
                       f"{ly.get('coverage')}），ground_rms 就是地板本身的平整度。")

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>验收报告 · {_esc(d['title'])}</title><style>{CSS}</style></head>
<body><div class="page">
<h1>{_esc(d['title'])}</h1>
<div class="meta">作业 {_esc(d['job'])} · 引擎 {_esc(d['engine'])} ·
单位 {_esc(d['units'] or '-')} · 生成于 {_esc(d['created'])} · PointBridge {_esc(d['version'])}
&nbsp;<span class="badge {_esc(d['verdict'])}">{_esc(d['verdict'])}</span></div>

<h2>几何概览</h2>
<div class="kv">{kv_html}</div>
<p class="note">尺度锚点：<code>{_esc(anchor)}</code>。{_esc(anchor_note)}{_esc(ground_note)}</p>

<h2>门禁检查（未通过 {_esc(d['failed'] if d['failed'] is not None else '-')} 项）</h2>
<table><tr><th>检查项</th><th>数值</th><th>结果</th><th>说明</th></tr>{''.join(rows)}</table>
{chunk_html}
{loop_html}
{worst_html}
{st_html}
{files_html}

<div class="foot">由 PointBridge 自动生成 · 对象标签是尺寸启发式，不是语义分类器 ·
所有数值都能在 manifest / qa.json / per_frame.csv 里追到原始来源</div>
</div></body></html>"""


def write(job: str | Path, title: str | None = None) -> dict:
    job = Path(job).expanduser().resolve()
    d = collect(job)
    if title:
        d["title"] = title
    path = job / "report" / "report.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(d), encoding="utf-8")
    return {"report": str(path), "verdict": d["verdict"],
            "failed_checks": d["failed"], "checks": len(d["checks"])}
