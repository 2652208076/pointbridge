"""Command line interface. Every command prints machine-readable JSON with --json."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from . import benchmark, budget, pipeline, world
from .util import VERSION, jload, log


def _out(obj, as_json: bool, human: str | None = None) -> None:
    if as_json or human is None:
        print(json.dumps(obj, ensure_ascii=False, indent=2, default=_js))
    else:
        print(human)


def _js(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return float(o) if isinstance(o, np.floating) else int(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _fmt_run(s: dict) -> str:
    lines = [
        f"job      {s['job']}",
        f"verdict  {s['verdict']}",
        f"frames   {s['frames']} keyframes  |  {s['points']} points  |  {s['cameras']} cameras",
        f"reproj   {s['median_reproj_px']} px median",
        f"scale    {s['scale']}  ({s['units']})",
        f"world    {s['trajectory_m']} m trajectory, {s['floor_area_m2']} m2 floor, {s['objects']} clusters",
        f"time     {s['total_s']} s",
        f"viewer   {s['files'].get('viewer')}",
        f"ply      {s['files'].get('ply')}",
    ]
    return "\n".join(lines)


def _status_text(st: dict) -> str:
    lines = [f"job {st['job']}  ({st.get('version')})"]
    for k in pipeline.STAGE_ORDER:
        v = st["stages"].get(k)
        if not v:
            lines.append(f"  {k:<12} -")
            continue
        flag = "ok" if v.get("ok") else "failed"
        stale = "  [stale]" if v.get("stale") else ""
        lines.append(f"  {k:<12} {flag:<6} {v.get('ms', '?')} ms{stale}")
    if st.get("summary"):
        lines.append(f"  -> {st['summary'].get('points')} points, "
                     f"verdict {st['summary'].get('verdict')}, scale {st['summary'].get('scale')}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pbridge",
        description="PointBridge: video -> point cloud -> calibrated, queryable 3D world.",
        epilog="Run `pbridge mcp` to expose the same operations to an LLM via MCP (stdio).")
    p.add_argument("--json", action="store_true", help="machine-readable JSON on stdout")
    p.add_argument("--version", action="version", version=f"pointbridge {VERSION}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def _budget_flags(sp):
        # 每个子命令都认这几个开关：低配不是"另一种模式"，是随时可以调的气门。
        for kw in (dict(flags=("--profile",), choices=sorted(budget.PROFILES), default=None,
                        help="resource profile (default balanced)"),
                   dict(flags=("--threads",), type=int, default=None,
                        help="thread ceiling; 0 = leave it to the OS"),
                   dict(flags=("--dilate",), type=float, default=None,
                        help="seconds of deliberate idle between stages"),
                   dict(flags=("--no-gpu",), action="store_true",
                        help="hide the GPU from OpenCV / numpy"),
                   dict(flags=("--low",), action="store_true",
                        help="shorthand for --profile low"),
                   dict(flags=("--fast",), action="store_true",
                        help="shorthand for --profile fast")):
            try:
                sp.add_argument(*kw.pop("flags"), **kw)
            except Exception:
                pass

    def _sub(name, **kw):
        sp = sub.add_parser(name, **kw)
        _budget_flags(sp)
        return sp

    def add_job_args(sp):
        sp.add_argument("job", help="job directory")
        sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    # run
    sp = _sub("run", help="video -> full world (all stages)")
    sp.add_argument("video")
    sp.add_argument("job", nargs="?", help="job directory (same as -o)")
    sp.add_argument("-o", "--out", help="job directory")
    sp.add_argument("--fps", type=float, default=None)
    sp.add_argument("--max-frames", type=int, default=None)
    sp.add_argument("--proc-max-dim", type=int, default=None)
    sp.add_argument("--fov-h", type=float, default=65.0, help="horizontal FOV in degrees")
    sp.add_argument("--cam-height", type=float, help="camera height above floor (m) -> metric scale")
    sp.add_argument("--scale", type=float, help="metres per scene unit")
    sp.add_argument("--ref-distance", type=float, help="known real length (m) between --ref-points")
    sp.add_argument("--ref-points", type=float, nargs=6,
                    help="x1 y1 z1 x2 y2 z2 in the aligned cloud (scene units)")
    sp.add_argument("--voxel", type=float, default=0.06)
    sp.add_argument("--no-densify", action="store_true",
                    help="skip the CPU semi-dense pass")
    sp.add_argument("--densify", action="store_true",
                    help="force the semi-dense pass on (low profile turns it off)")
    sp.add_argument("--no-clean", action="store_true",
                    help="skip outlier cleaning (radial envelope + SOR + error tail)")
    sp.add_argument("--clean-envelope", type=float, default=2.2,
                    help="keep points within this multiple of the camera-trajectory span")
    sp.add_argument("--clean-sigma", type=float, default=3.0,
                    help="SOR threshold in robust sigmas")
    sp.add_argument("--chunk", type=int, default=0,
                    help="split long videos into overlapping windows of N keyframes (0 = off)")
    sp.add_argument("--chunk-overlap", type=int, default=18)
    sp.add_argument("--no-loop", action="store_true",
                    help="skip loop closure (no revisit detection, no extra COLMAP pairs)")
    sp.add_argument("--loop-min-gap", type=int, default=12,
                    help="ignore frame pairs closer than N in time when looking for revisits")
    sp.add_argument("--no-global-ba", action="store_true",
                    help="skip the global pose-only refinement after merging chunk windows")
    sp.add_argument("--cluster-eps", type=float, default=0.22)
    sp.add_argument("--title")
    sp.add_argument("--engine", choices=["auto", "native", "colmap"], default="auto",
                    help="reconstruction backend (auto = colmap when installed)")
    sp.add_argument("--no-resume", action="store_true",
                    help="re-run every stage even when it is already done")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    # import-bundler
    sp = _sub("import-bundler", help="import an external Bundler (.out) reconstruction as a job")
    sp.add_argument("bundle", help="bundle.out")
    sp.add_argument("images", help="image folder (or pass --list-file)")
    sp.add_argument("job")
    sp.add_argument("--max-dim", type=int, default=900, help="long side of the working canvas")
    sp.add_argument("--min-track", type=int, default=3, help="drop points seen by fewer cameras")
    sp.add_argument("--list-file", help="Bundler list.txt (default: sibling of the image folder)")
    sp.add_argument("--densify", action="store_true", help="run the CPU densify pass right away")
    sp.add_argument("--features", type=int, default=6000)

    # densify
    sp = _sub("densify", help="add points to an existing job using its poses")
    sp.add_argument("job")
    sp.add_argument("--features", type=int, default=6000)
    sp.add_argument("--max-points", type=int, default=120_000)
    sp.add_argument("--pairs-per-frame", type=int, default=3)
    sp.add_argument("--voxel-frac", type=float, default=0.002,
                    help="体素边长 = 该值 × 点云跨度；外部稠密云可下调到 0.0005")
    sp.add_argument("--ncc", type=float, default=0.55)
    sp.add_argument("--max-reproj", type=float, default=1.2)
    sp.add_argument("--min-parallax", type=float, default=1.5)
    sp.add_argument("--spatial", action="store_true",
                    help="photos have no time order: pick partners by baseline + view angle")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    # batch
    sp = _sub("batch", help="many videos at once: concurrent, resume, failure isolation")
    sp.add_argument("videos", nargs="+")
    sp.add_argument("-o", "--out-root", help="job root directory (default ./jobs)")
    sp.add_argument("--workers", type=int, default=None,
                    help="concurrent jobs (default: from the resource profile)")
    sp.add_argument("--no-resume", action="store_true",
                    help="re-run jobs that are already complete")
    sp.add_argument("--batch-out", help="where to write batch.json / batch.md")
    sp.add_argument("--fps", type=float, default=None)
    sp.add_argument("--max-frames", type=int, default=None)
    sp.add_argument("--cam-height", type=float, help="camera height above floor (m)")
    sp.add_argument("--scale", type=float)

    # ingest
    sp = _sub("ingest", help="stage 1: keyframes + intrinsics")
    sp.add_argument("video")
    sp.add_argument("-o", "--out", dest="job", required=True)
    sp.add_argument("--fps", type=float, default=None)
    sp.add_argument("--max-frames", type=int, default=None)
    sp.add_argument("--proc-max-dim", type=int, default=None)
    sp.add_argument("--fov-h", type=float, default=65.0)
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    # reconstruct
    sp = _sub("reconstruct", help="stage 2: sparse SfM")
    add_job_args(sp)
    sp.add_argument("--nfeatures", type=int, default=4000)
    sp.add_argument("--window", type=int, default=6)
    sp.add_argument("--no-densify", action="store_true")
    sp.add_argument("--dense-features", type=int, default=6000)
    sp.add_argument("--max-points", type=int, default=200_000)
    sp.add_argument("--engine", choices=["auto", "native", "colmap"], default="auto")
    sp.add_argument("--chunk", type=int, default=0)
    sp.add_argument("--chunk-overlap", type=int, default=18)
    sp.add_argument("--no-loop", action="store_true")
    sp.add_argument("--loop-min-gap", type=int, default=12)
    sp.add_argument("--no-global-ba", action="store_true")
    sp.add_argument("--no-clean", action="store_true")
    sp.add_argument("--clean-envelope", type=float, default=2.2)
    sp.add_argument("--clean-sigma", type=float, default=3.0)

    # calibrate
    sp = _sub("calibrate", help="stage 3: gravity / origin / scale")
    add_job_args(sp)
    sp.add_argument("--cam-height", type=float)
    sp.add_argument("--scale", type=float)
    sp.add_argument("--ref-distance", type=float)
    sp.add_argument("--ref-points", type=float, nargs=6)
    sp.add_argument("--up-axis", choices=["auto", "x", "y", "z"], default="auto")
    sp.add_argument("--no-refine-ground", action="store_true")

    # world
    sp = _sub("world", help="stage 4: occupancy / floor plan / objects")
    add_job_args(sp)
    sp.add_argument("--voxel", type=float, default=0.06)
    sp.add_argument("--cluster-eps", type=float, default=0.22)
    sp.add_argument("--min-object-points", type=int, default=40)

    # export
    sp = _sub("export", help="stage 5: PLY/OBJ/GLB/LAS/GeoJSON/viewer/QA")
    add_job_args(sp)
    sp.add_argument("--title")
    sp.add_argument("--no-mesh", action="store_true")
    sp.add_argument("--no-las", action="store_true")
    sp.add_argument("--max-view-points", type=int, default=120_000)

    # qa
    sp = _sub("qa", help="re-run the quality gates (exit 2 on fail with --strict)")
    add_job_args(sp)
    sp.add_argument("--strict", action="store_true")
    sp.add_argument("--gate", action="append", default=[],
                    help="override a threshold, e.g. --gate min_density_ppm2=300")

    # report
    sp = _sub("report", help="one-page acceptance report (HTML)")
    add_job_args(sp)
    sp.add_argument("--title")

    # fullpage
    sp = _sub("fullpage", help="full-building point cloud explainer (template + measured overlay)")
    sp.add_argument("--template", default="notre-dame",
                    help="template name (notre-dame)")
    sp.add_argument("--job", help="optional job whose sparse cloud is overlaid on the facade")
    sp.add_argument("--out", required=True, help="HTML output path")
    sp.add_argument("--title")
    sp.add_argument("--scale", type=float, help="metres per scene unit (default: fit to 43.5 m facade)")
    sp.add_argument("--offset", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                    help="dx dy dz after alignment")
    sp.add_argument("--max-points", type=int, default=0, help="thin the measured cloud (0 = keep all)")

    # fit
    sp = _sub("fit", help="register the measured facade to the template and report deviation")
    add_job_args(sp)
    sp.add_argument("--out", required=True, help="HTML report output path")
    sp.add_argument("--template", default="notre-dame")
    sp.add_argument("--title", default="立面配准与偏差报告")
    sp.add_argument("--step", type=float, default=0.5, help="template feature spacing (m)")

    # mosaic
    sp = _sub("mosaic", help="fit several facades and merge them into one building cloud")
    sp.add_argument("--face", action="append", required=True,
                    help="face=job, repeatable; faces: west|north|south|east")
    sp.add_argument("--out", required=True, help="output directory")
    sp.add_argument("--title", default="多立面拼合与偏差场")
    sp.add_argument("--step", type=float, default=0.5)

    # lod
    sp = _sub("lod", help="progressive LOD viewer (one HTML, coarse first)")
    sp.add_argument("input", help="mosaic.npz or PLY")
    sp.add_argument("--out", required=True, help="HTML output path")
    sp.add_argument("--title", default="点云 LOD 浏览器")
    sp.add_argument("--style", choices=["paper", "classic", "color"], default="paper",
                    help="paper = material colours on slate; color = material colours on black; classic = silver scan")
    sp.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                    help="crop to an axis-aligned box before building levels")
    sp.add_argument("--note", default="拖拽旋转 · 滚轮缩放 · 双击复位")

    # loop
    sp = _sub("loop", help="loop-closure audit on an existing reconstruction")
    add_job_args(sp)
    sp.add_argument("--min-gap", type=int, default=12,
                    help="ignore frame pairs closer than N in time")
    sp.add_argument("--min-sim", type=float, default=0.45)
    sp.add_argument("--top", type=int, default=10)

    # status
    sp = _sub("status", help="manifest / stage state")
    add_job_args(sp)

    # query
    sp = _sub("query", help="query a finished world")
    add_job_args(sp)
    sp.add_argument("--action", choices=["summary", "objects", "height", "clearance", "path"],
                    default="summary")
    sp.add_argument("--near", type=float, nargs=3)
    sp.add_argument("--radius", type=float, default=3.0)
    sp.add_argument("--label")
    sp.add_argument("--xy", type=float, nargs=2)
    sp.add_argument("--a", type=float, nargs=3)
    sp.add_argument("--b", type=float, nargs=3)
    sp.add_argument("--limit", type=int, default=20)

    # bench
    sp = _sub("bench", help="score a job against ground truth")
    add_job_args(sp)
    sp.add_argument("--gt", required=True)

    # demo
    sp = _sub("demo", help="synthetic self-test (render + reconstruct + score)")
    sp.add_argument("-o", "--out", required=True, help="output directory")
    sp.add_argument("--frames", type=int, default=60)
    sp.add_argument("--voxel", type=float, default=0.06)
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    # mcp
    sub.add_parser("mcp", help="run MCP server on stdio")

    # info
    sp = _sub("info", help="capabilities, conventions, version")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    js = bool(getattr(args, "json", False))
    b = budget.activate(args)
    if args.cmd not in ("info", "mcp", "status", "list", "query", "demo"):
        print(budget.summary_line(b), file=sys.stderr)

    try:
        if args.cmd == "mcp":
            from .mcp_server import serve
            return serve()

        if args.cmd == "info":
            from .mcp_server import TOOLS, INSTRUCTIONS
            info = {
                "name": "pointbridge", "version": VERSION,
                "python": sys.version.split()[0],
                "frame": "X right, Y forward, Z up (right-handed); origin on ground under trajectory centroid",
                "units": "metres when scale is anchored (--cam-height / --scale), else scene-units",
                "stages": pipeline.STAGE_ORDER,
                "mcp_tools": [t["name"] for t in TOOLS],
                "instructions": INSTRUCTIONS,
            }
            _out(info, True)
            return 0

        if args.cmd == "import-bundler":
            from .importers import import_bundler
            r = import_bundler(args.bundle, args.images, args.job, max_dim=args.max_dim,
                               min_track=args.min_track, list_file=args.list_file)
            if getattr(args, "densify", False):
                from .importers import view_partners
                cams = jload(Path(args.job) / "sparse" / "cameras.json")["cameras"]
                d = pipeline.densify_job(args.job, features=args.features,
                                         partners=view_partners(cams))
                r["added"] = d["added"]
                r["points_total"] = d["points"]
            _out(r, js, f"imported {r['cameras']} cameras / {r['points']} points -> {r['job']}"
                        + (f"\n+dense {r.get('added', 0)} points (total {r.get('points_total')})"
                           if getattr(args, "densify", False) else ""))
            return 0

        if args.cmd == "densify":
            partners = None
            if args.spatial:
                from .importers import view_partners
                cams = jload(Path(args.job) / "sparse" / "cameras.json")["cameras"]
                partners = view_partners(cams, k=args.pairs_per_frame)
            d = pipeline.densify_job(args.job, features=args.features,
                                     max_points=args.max_points,
                                     pairs_per_frame=args.pairs_per_frame,
                                     partners=partners, voxel_frac=args.voxel_frac,
                                     ncc_thresh=args.ncc, max_reproj=args.max_reproj,
                                     min_parallax_deg=args.min_parallax)
            _out(d, js, f"densify: +{d['added']} points -> {d['points']} total")
            return 0

        if args.cmd == "run":
            job_dir = args.out or args.job
            s = pipeline.run(args.video, job_dir, fps=args.fps, max_frames=args.max_frames,
                             proc_max_dim=args.proc_max_dim, fov_h=args.fov_h,
                             cam_height=args.cam_height, scale=args.scale,
                             ref_distance=args.ref_distance, ref_points=args.ref_points,
                             voxel=args.voxel, densify=(args.densify or not args.no_densify),
                             chunk=args.chunk, chunk_overlap=args.chunk_overlap,
                             cluster_eps=args.cluster_eps, title=args.title,
                             engine=args.engine, loop_closure=not args.no_loop,
                             loop_min_gap=args.loop_min_gap,
                             global_ba=not args.no_global_ba,
                             resume=not args.no_resume, dilate=b["dilate"])
            _out(s, js, _fmt_run(s))
            return 0

        if args.cmd == "batch":
            from .batch import batch
            root = Path(args.out_root or (Path.cwd() / "jobs"))
            items = [{"video": str(Path(v).expanduser().resolve()),
                      "job": str((root / Path(v).stem.replace(" ", "_")[:40]).resolve())}
                     for v in args.videos]
            r = batch(items, workers=args.workers, resume=not args.no_resume,
                      out_dir=args.batch_out, fps=args.fps, max_frames=args.max_frames,
                      cam_height=args.cam_height, scale=args.scale,
                      proc_max_dim=args.proc_max_dim, nfeatures=args.nfeatures,
                      densify=not args.no_densify, dilate=b["dilate"])
            _out(r, js, f"batch: {r['succeeded']}/{r['jobs']} ok, "
                        f"{len(r['skipped'])} skipped, wall {r['wall_s']} s "
                        f"(serial {r['serial_s']} s, x{r['speedup']})")
            return 0

        if args.cmd == "ingest":
            r = pipeline.ingest(args.video, args.job, fps=args.fps, max_frames=args.max_frames,
                                proc_max_dim=args.proc_max_dim, fov_h=args.fov_h)
            _out(r, js, f"job {r['job']}\nkeyframes {r['frames']} @ "
                        f"{r['proc']['width']}x{r['proc']['height']}\nintrinsics {r['intrinsics']}")
            return 0

        if args.cmd == "reconstruct":
            r = pipeline.reconstruct(args.job, nfeatures=args.nfeatures, window=args.window,
                                      densify=(args.densify or not args.no_densify),
                                      max_points=args.max_points,
                                      engine=args.engine, chunk=args.chunk,
                                      chunk_overlap=args.chunk_overlap,
                                      dense_features=args.dense_features,
                                      loop_closure=not args.no_loop,
                                      loop_min_gap=args.loop_min_gap,
                                      global_ba=not args.no_global_ba)
            _out(r, js, f"points {r['points']}  cameras {r['cameras']}  "
                        f"median reproj {r['median_reproj_px']} px  "
                        f"registered {r['registered_ratio'] * 100:.0f}%")
            return 0

        if args.cmd == "calibrate":
            r = pipeline.calibrate(args.job, cam_height=args.cam_height, scale=args.scale,
                                    up_axis=args.up_axis,
                                    refine_ground=not args.no_refine_ground,
                                    ref_distance=args.ref_distance,
                                    ref_points=args.ref_points)
            txt = (f"scale {r['scale']['source']} (x{r['scale']['factor']})  "
                   f"units {r['frame']['units']}\n"
                   f"ground {r['gravity']['ground_inliers']} inliers, rms {r['gravity']['ground_rms']} m, "
                   f"tilt fixed {r['gravity']['tilt_deg_before']} deg")
            _out(r, js, txt)
            return 0

        if args.cmd == "world":
            r = pipeline.world_model(args.job, voxel=args.voxel, cluster_eps=args.cluster_eps,
                                      min_object_points=args.min_object_points)
            st = r["stats"]
            _out(r, js, f"occupied voxels {st['occupied_voxels']} @ {st['voxel_m']} m\n"
                        f"floor {st['floor_area_m2']} m2, objects {st['objects']}, "
                        f"extent {st['extent_m']}")
            return 0

        if args.cmd == "export":
            r = pipeline.export(args.job, title=args.title, mesh=not args.no_mesh,
                                 max_view_points=args.max_view_points, las=not args.no_las)
            _out(r, js, "\n".join(f"{k:<14} {v}" for k, v in r["files"].items()) +
                        f"\nqa {r['qa']['verdict']}  |  {r['stats'].get('density_ppm2')} points/m2")
            return 0

        if args.cmd == "qa":
            gates = {}
            for kv in args.gate:
                if "=" not in kv:
                    raise SystemExit(f"--gate expects name=value, got {kv!r}")
                k, v = kv.split("=", 1)
                gates[k.strip()] = float(v)
            qa = pipeline.qa_report(args.job, gates=gates)
            txt = (f"verdict {qa['verdict'].upper()}  ({qa['failed_checks']} gate(s) missed)\n" +
                   "\n".join(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['check']:<24} {c['value']}"
                             for c in qa["checks"]))
            _out(qa, js, txt)
            if args.strict and qa["verdict"] != "pass":
                log(f"strict mode: verdict {qa['verdict']} -> exit 2", level="err")
                return 2
            return 0

        if args.cmd == "report":
            r = pipeline.generate_report(args.job, title=args.title)
            _out(r, js, f"report {r['report']}\nverdict {r['verdict']}  "
                        f"({r['failed_checks']} gate(s) missed, {r['checks']} checks)")
            return 0

        if args.cmd == "fullpage":
            from . import procgen
            r = procgen.build(args.out, job=args.job, template=args.template,
                              title=args.title, scale=args.scale,
                              offset=tuple(args.offset), max_points=args.max_points)
            _out(r, js, f"page  {r['out']}\n{r['points']} measured points, "
                        f"{r['bytes'] / 1e6:.2f} MB, template {r['template']}")
            return 0

        if args.cmd == "fit":
            from . import fit
            r = fit.build(args.job, args.out, template=args.template,
                          title=args.title, step=args.step)
            m = r["metrics"]
            _out(r, js, f"fit  {r['verdict'].upper()}  1 unit = {m['scale_m_per_unit']} m  "
                        f"rot {m['rotation_deg']} deg  p50 {m['p50_m']} m  "
                        f"coverage@0.5m {m['coverage'][0.5] * 100:.0f}%\nreport {r['report']}")
            return 0

        if args.cmd == "mosaic":
            from . import mosaic
            r = mosaic.build(args.face, args.out, title=args.title, step=args.step)
            _out(r, js, f"mosaic  {r['points']} points  covered {len(r['covered'])}/4 "
                        f"({', '.join(r['covered']) or 'none'})\n"
                        f"ply {r['files']['ply']}\nreport {r['files']['report']}")
            return 0

        if args.cmd == "lod":
            from . import lod
            r = lod.build(args.input, args.out, title=args.title, style=args.style,
                         box=args.box, note=args.note)
            _out(r, js, f"lod  {r['points']} points  style {r['style']}  levels {r['levels']}  "
                        f"{r['bytes'] / 1e6:.1f} MB\npage {r['out']}")
            return 0

        if args.cmd == "loop":
            r = pipeline.loop_audit(args.job, min_gap=args.min_gap, min_sim=args.min_sim,
                                    top_n=args.top)
            txt = (f"candidates {r['candidates']}  verified {r['verified']}  "
                   f"used at reconstruct {r['constraints_used_at_reconstruct']}\n")
            if r["verified"]:
                txt += (f"closure median {r['closure']['median_px']} px  "
                        f"p90 {r['closure']['p90_px']} px  "
                        f"worst {r['closure']['max_px']} px over {r['closure']['scored']} pairs")
            else:
                txt += "no verified revisit: single-pass footage, nothing to close"
            for p in r["pairs"]:
                txt += f"\n  frames {p['i']:>3} -> {p['j']:>3}  sim {p['sim']}  inliers {p['inliers']}"
            _out(r, js, txt)
            return 0

        if args.cmd == "status":
            st = pipeline.status(args.job)
            _out(st, js, _status_text(st))
            return 0

        if args.cmd == "query":
            W = pipeline.load_world(args.job)
            wm = {**W["model"], "occupancy": W["occ"]}
            if args.action == "summary":
                r = world.q_summary(wm)
            elif args.action == "objects":
                r = world.q_objects(W["model"], near=args.near, radius=args.radius,
                                     label=args.label, limit=args.limit)
            elif args.action == "height":
                if not args.xy:
                    raise SystemExit("--xy X Y is required for action=height")
                r = world.q_height(W["points"], args.xy[0], args.xy[1], args.radius)
            elif args.action == "clearance":
                if not args.a or not args.b:
                    raise SystemExit("--a X Y Z and --b X Y Z are required for action=clearance")
                r = world.q_clearance(wm, args.a, args.b)
            else:
                r = {"cameras": len(W["model"]["layers"]["trajectory"]),
                     "trajectory": W["model"]["layers"]["trajectory"][:8]}
            _out(r, js)
            return 0

        if args.cmd == "bench":
            r = benchmark.score_job(args.job, args.gt)
            _out(r, js, f"ATE(sim) {r['metric']['ate_rmse_m']} m  "
                        f"rel {r['metric']['relative_error_pct']}%  "
                        f"scale x{r['metric']['similarity_scale']}")
            return 0

        if args.cmd == "demo":
            from . import synthetic
            out = Path(args.out).expanduser().resolve()
            out.mkdir(parents=True, exist_ok=True)
            vid = out / "demo_scene.mp4"
            synthetic.make_scene_video(vid, n_frames=args.frames,
                                        ground_truth=out / "demo_ground_truth.json")
            job = out / "demo_job"
            s = pipeline.run(vid, job, scale=1.0, voxel=args.voxel)
            sc = benchmark.score_job(job, out / "demo_ground_truth.json")
            r = {"summary": s, "benchmark": sc, "video": str(vid)}
            _out(r, js, _fmt_run(s) + f"\nATE {sc['metric']['ate_rmse_m']} m "
                                                f"(scale x{sc['metric']['similarity_scale']})")
            return 0

        raise SystemExit(f"unknown command {args.cmd}")
    except KeyboardInterrupt:
        log("interrupted", level="warn")
        return 130
    except Exception as e:
        import traceback
        log(f"error: {e}", level="err")
        if os.environ.get("PB_DEBUG"):
            traceback.print_exc()
        if js:
            print(json.dumps({"ok": False, "error": str(e), "type": type(e).__name__},
                             ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
