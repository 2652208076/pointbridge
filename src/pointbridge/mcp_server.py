"""MCP server (stdio, JSON-RPC 2.0) exposing the pipeline as tools.

Protocol: one JSON object per line on stdin/stdout, notifications are ignored,
diagnostics go to stderr. No third-party MCP SDK required.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np

from . import budget, pipeline, world
from . import benchmark, synthetic
from .util import VERSION, jload, log

SERVER_NAME = "pointbridge"
INSTRUCTIONS = (
    "PointBridge turns a video into a calibrated, software-readable 3D world "
    "(point cloud + occupancy + floor plan + object clusters).\n"
    "Workflow: pb_run(video) does everything. For control, run the stage tools in order: "
    "pb_ingest -> pb_reconstruct -> pb_calibrate -> pb_world_model -> pb_export, checking "
    "pb_status between steps.\n"
    "Units are scene-units unless pb_calibrate receives cam_height (metres) or scale. "
    "Object labels are geometric heuristics, not semantic recognition. "
    "Loop closure is on by default for chunked runs; pb_loop audits revisits and their "
    "epipolar residual without rebuilding. "
    "Re-running an early stage marks later stages stale - check status before trusting files."
)

TOOLS = [
    {
        "name": "pb_run",
        "description": "One-shot: video file -> calibrated point-cloud world + exports. "
                       "Returns job dir, QA verdict, stats and artifact paths.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "video": {"type": "string", "description": "absolute path to mp4/mov/avi"},
                "out": {"type": "string", "description": "job directory (created if missing)"},
                "fps": {"type": "number", "description": "keyframes per second to sample (default 2)"},
                "max_frames": {"type": "integer", "description": "cap on keyframes (default 100)"},
                "fov_h": {"type": "number", "description": "horizontal FOV of the lens in degrees (default 65)"},
                "cam_height": {"type": "number", "description": "camera height above the floor in metres; anchors metric scale"},
                "scale": {"type": "number", "description": "metres per scene-unit override"},
                "voxel": {"type": "number", "description": "occupancy voxel size in metres (default 0.06)"},
                "densify": {"type": "boolean", "description": "extra guided triangulation pass (default true)"},
                "chunk": {"type": "integer",
                          "description": "split long videos into overlapping windows of N keyframes; 0 = single pass (default 0)"},
                "chunk_overlap": {"type": "integer", "description": "overlap between windows (default 18)"},
                "ref_distance": {"type": "number", "description": "known real length in metres between ref_points"},
                "ref_points": {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6,
                               "description": "x1,y1,z1,x2,y2,z2 in the aligned cloud"},
                "engine": {"type": "string", "enum": ["auto", "native", "colmap"],
                           "description": "reconstruction backend; auto = COLMAP if pycolmap is installed"},
                "global_ba": {"type": "boolean",
                              "description": "after merging chunk windows, run a pose-only global "
                                             "refinement (points fixed); adopted only when the median "
                                             "reprojection drops by >= 1% (default true)"},
            },
            "required": ["video"],
        },
    },
    {
        "name": "pb_ingest",
        "description": "Stage 1. Decode the video and keep sharp, moving keyframes; derives intrinsics "
                       "from the horizontal FOV.",
        "inputSchema": {"type": "object",
                        "properties": {"video": {"type": "string"}, "job": {"type": "string"},
                                       "fps": {"type": "number"}, "max_frames": {"type": "integer"},
                                       "proc_max_dim": {"type": "integer"}, "fov_h": {"type": "number"}},
                        "required": ["video", "job"]},
    },
    {
        "name": "pb_reconstruct",
        "description": "Stage 2. Structure from motion: pycolmap/COLMAP with bundle adjustment when "
                       "available, otherwise the built-in ORB + PnP engine. `chunk`>0 splits long "
                       "videos into overlapping windows and merges them by similarity. Returns "
                       "point/camera counts and median reprojection error.",
        "inputSchema": {"type": "object",
                        "properties": {"job": {"type": "string"}, "nfeatures": {"type": "integer"},
                                       "window": {"type": "integer"}, "densify": {"type": "boolean"},
                                       "max_points": {"type": "integer"},
                                       "chunk": {"type": "integer"},
                                       "chunk_overlap": {"type": "integer"},
                                       "dense_features": {"type": "integer"},
                                       "engine": {"type": "string",
                                                  "enum": ["auto", "native", "colmap"]},
                                       "global_ba": {"type": "boolean",
                                                     "description": "pose-only global refinement after "
                                                                    "the chunk merge (default true)"}},
                        "required": ["job"]},
    },
    {
        "name": "pb_calibrate",
        "description": "Stage 3. Gravity/ground alignment, origin at the floor under the trajectory, and "
                       "metric scale from cam_height, an explicit scale factor, or a measured "
                       "reference distance (ref_points + ref_distance). Output frame is Z-up, "
                       "Y-forward, X-right.",
        "inputSchema": {"type": "object",
                        "properties": {"job": {"type": "string"},
                                       "cam_height": {"type": "number"},
                                       "scale": {"type": "number"},
                                       "ref_distance": {"type": "number"},
                                       "ref_points": {"type": "array", "items": {"type": "number"},
                                                      "minItems": 6, "maxItems": 6},
                                       "up_axis": {"type": "string", "enum": ["auto", "x", "y", "z"]},
                                       "refine_ground": {"type": "boolean"}},
                        "required": ["job"]},
    },
    {
        "name": "pb_world_model",
        "description": "Stage 4. Voxel occupancy with free-space carving, floor-plan polygon, object "
                       "clusters with geometric labels. Returns world statistics.",
        "inputSchema": {"type": "object",
                        "properties": {"job": {"type": "string"}, "voxel": {"type": "number"},
                                       "cluster_eps": {"type": "number"},
                                       "min_object_points": {"type": "integer"}},
                        "required": ["job"]},
    },
    {
        "name": "pb_export",
        "description": "Stage 5. Writes PLY/OBJ/GLB (points + marching-cubes mesh), LAS 1.2 (CAD/GIS), "
                       "GeoJSON floor plan, objects CSV, per-frame residual CSV, a dependency-free "
                       "WebGL viewer HTML, and the QA report.",
        "inputSchema": {"type": "object",
                        "properties": {"job": {"type": "string"}, "title": {"type": "string"},
                                       "mesh": {"type": "boolean"}, "las": {"type": "boolean"},
                                       "max_view_points": {"type": "integer"}},
                        "required": ["job"]},
    },
    {
        "name": "pb_qa",
        "description": "Engineering acceptance gates: registration ratio, reprojection percentiles, "
                       "point density per m2, worst frame, ground verification, scale anchor. "
                       "Returns pass/warn/fail plus the raw checks; override thresholds via gates.",
        "inputSchema": {"type": "object",
                        "properties": {"job": {"type": "string"},
                                       "gates": {"type": "object",
                                                 "description": "threshold overrides, e.g. {\"min_density_ppm2\": 300}"}},
                        "required": ["job"]},
    },
    {
        "name": "pb_report",
        "description": "One-page HTML acceptance report for a finished job: geometry at a glance, "
                       "every gate with pass/warn, the chunk graph edges and their residuals, the "
                       "worst frames by p90 reprojection, and the list of delivered files.",
        "inputSchema": {"type": "object",
                        "properties": {"job": {"type": "string"}, "title": {"type": "string"}},
                        "required": ["job"]},
    },
    {
        "name": "pb_fullpage",
        "description": "Full-building point-cloud explainer page (single HTML, no CDN). Template "
                       "geometry (stone/lead/glass/oak/context/water layers) with an optional measured "
                       "overlay from the job's calib/cloud.npz; six chapters, material toggles, clipping, "
                       "exploded view. Use this when the scan only covers one facade but the user wants "
                       "the whole building.",
        "inputSchema": {"type": "object",
                        "properties": {"job": {"type": "string",
                                               "description": "job with calib/cloud.npz (optional; omit for template only)"},
                                       "out": {"type": "string", "description": "HTML output path"},
                                       "title": {"type": "string"},
                                       "template": {"type": "string", "description": "notre-dame (default)"},
                                       "scale": {"type": "number", "description": "metres per scene unit"},
                                       "offset": {"type": "array", "items": {"type": "number"},
                                                  "description": "dx dy dz after alignment"},
                                       "max_points": {"type": "integer"}},
                        "required": ["out"]},
    },
    {
        "name": "pb_fit",
        "description": "Register the measured facade to the template and report deviation: RANSAC the "
                       "facade plane, solve 2D scale/rotation/translation against template features, "
                       "then write an HTML report with residual percentiles and feature coverage. This is "
                       "the measurement step: use it before claiming any accuracy in metres.",
        "inputSchema": {"type": "object",
                        "properties": {"job": {"type": "string"},
                                       "out": {"type": "string", "description": "HTML report path"},
                                       "title": {"type": "string"},
                                       "template": {"type": "string"},
                                       "step": {"type": "number"}},
                        "required": ["job", "out"]},
    },
    {
        "name": "pb_mosaic",
        "description": "Fit several facades (west/north/south/east) and merge them into one building "
                       "cloud, with a per-face deviation field report. Uncovered faces stay 'no data' - "
                       "the mosaic never fills holes with template geometry.",
        "inputSchema": {"type": "object",
                        "properties": {"faces": {"type": "array", "items": {"type": "string"},
                                                 "description": "face=job entries, e.g. west=/path/job"},
                                       "out": {"type": "string", "description": "output directory"},
                                       "title": {"type": "string"},
                                       "step": {"type": "number"}},
                        "required": ["faces", "out"]},
    },
    {
        "name": "pb_lod",
        "description": "Progressive LOD viewer: one HTML file, coarse level drawn first, finer levels "
                       "streamed in chunks. Use for clouds that are too heavy to open as one buffer.",
        "inputSchema": {"type": "object",
                        "properties": {"input": {"type": "string", "description": "mosaic.npz or PLY"},
                                       "out": {"type": "string", "description": "HTML output path"},
                                       "title": {"type": "string"},
                                       "style": {"type": "string", "enum": ["paper", "classic"],
                                                 "description": "classic = first-render silver-on-black look"},
                                       "box": {"type": "array", "items": {"type": "number"},
                                               "minItems": 6, "maxItems": 6,
                                               "description": "crop box x0,y0,z0,x1,y1,z1"},
                                       "note": {"type": "string"}},
                        "required": ["input", "out"]},
    },
    {
        "name": "pb_loop",
        "description": "Loop-closure audit on a finished reconstruction: scans the whole sequence for "
                       "appearance-similar frames far apart in time, verifies them with ORB + fundamental "
                       "matrix RANSAC, and reports the epipolar residual for each pair. Low residual = "
                       "the trajectory closes; large residual = drift between the two visits.",
        "inputSchema": {"type": "object",
                        "properties": {"job": {"type": "string"},
                                       "min_gap": {"type": "integer",
                                                   "description": "ignore pairs closer than N frames in time (default 12)"},
                                       "min_sim": {"type": "number"},
                                       "top_n": {"type": "integer"}},
                        "required": ["job"]},
    },
    {
        "name": "pb_status",
        "description": "Read manifest: which stages ran, timings, stale flags, summary and artifacts.",
        "inputSchema": {"type": "object", "properties": {"job": {"type": "string"}},
                        "required": ["job"]},
    },
    {
        "name": "pb_query",
        "description": "Query a finished world: summary, objects near a point, height at (x,y), or "
                       "straight-line clearance between two points.",
        "inputSchema": {"type": "object",
                        "properties": {
                            "job": {"type": "string"},
                            "action": {"type": "string",
                                       "enum": ["summary", "objects", "height", "clearance", "path"]},
                            "near": {"type": "array", "items": {"type": "number"}},
                            "radius": {"type": "number"},
                            "label": {"type": "string"},
                            "x": {"type": "number"}, "y": {"type": "number"},
                            "a": {"type": "array", "items": {"type": "number"}},
                            "b": {"type": "array", "items": {"type": "number"}},
                            "limit": {"type": "integer"}},
                        "required": ["job", "action"]},
    },
    {
        "name": "pb_list_jobs",
        "description": "List pointbridge jobs (manifest.json found) under a directory.",
        "inputSchema": {"type": "object", "properties": {"root": {"type": "string"}}},
    },
    {
        "name": "pb_demo",
        "description": "Self-test: renders a synthetic textured room with a known trajectory, runs the "
                       "full pipeline and scores the reconstruction (ATE, scale error). Use it to verify "
                       "the installation or to calibrate expectations before using real footage.",
        "inputSchema": {"type": "object",
                        "properties": {"out": {"type": "string"}, "n_frames": {"type": "integer"},
                                       "voxel": {"type": "number"}},
                        "required": ["out"]},
    },
    {
        "name": "pb_budget",
        "description": "Read or set the resource ceiling before a long run. Returns the three "
                       "profiles (low / balanced / fast) and what is actually in force now. "
                       "Calling it with a profile pins the process to that many cores, caps "
                       "OpenMP/OpenBLAS threads and sets the stage-to-stage idle (time dilation). "
                       "It is read-only when called without arguments.",
        "inputSchema": {"type": "object",
                        "properties": {
                            "profile": {"type": "string", "enum": ["low", "balanced", "fast"],
                                        "description": "low = laptop-safe preview, balanced = default, fast = unlimited"},
                            "threads": {"type": "integer", "description": "core / thread ceiling"},
                            "dilate": {"type": "number", "description": "seconds of deliberate idle between stages"},
                            "no_gpu": {"type": "boolean", "description": "hide the GPU from OpenCV / numpy"}},
                        "required": []},
    },
    {
        "name": "pb_bench",
        "description": "Score an existing job against a ground-truth JSON (synthetic.py format).",
        "inputSchema": {"type": "object",
                        "properties": {"job": {"type": "string"}, "gt": {"type": "string"}},
                        "required": ["job", "gt"]},
    },
]


# ------------------------------------------------------------------ dispatch
def _budget(a: dict) -> dict:
    """读/设资源上限。不带参数就是读——调用它是安全的。"""
    b = budget.apply_early(profile=a.get("profile"), threads=a.get("threads"),
                           dilate=a.get("dilate"), no_gpu=bool(a.get("no_gpu")))
    return {"in_force": {"profile": b["profile"], "threads": b["threads"],
                         "cores": b.get("cores"), "dilate_s": b["dilate"]},
            "describe": budget.describe(b),
            "profiles": {k: {kk: vv for kk, vv in v.items() if kk != "note"} | {"note": v["note"]}
                         for k, v in budget.PROFILES.items()},
            "env": b["env"]}


def _run_all(a: dict) -> dict:
    b = _budget(a)                                   # 让模型能按机器"降档"再跑
    spec = budget.PROFILES[b["in_force"]["profile"]]
    return pipeline.run(a["video"], a.get("out"),
                        fps=a.get("fps") or spec["fps"],
                        max_frames=a.get("max_frames") or spec["max_frames"],
                        proc_max_dim=a.get("proc_max_dim") or spec["proc_max_dim"],
                        fov_h=a.get("fov_h", 65.0), cam_height=a.get("cam_height"),
                        scale=a.get("scale"), voxel=a.get("voxel", 0.06),
                        densify=a.get("densify") if a.get("densify") is not None else spec["dense"],
                        dilate=b["in_force"]["dilate_s"],
                        cluster_eps=a.get("cluster_eps", 0.22),
                        chunk=a.get("chunk", 0), chunk_overlap=a.get("chunk_overlap", 18),
                        ref_distance=a.get("ref_distance"), ref_points=a.get("ref_points"),
                        engine=a.get("engine", "auto"),
                        global_ba=a.get("global_ba", True))


def _query(a: dict) -> dict:
    job = Path(a["job"]).expanduser().resolve()
    W = pipeline.load_world(job)
    action = a["action"]
    if action == "summary":
        return world.q_summary({**W["model"], "occupancy": W["occ"]})
    if action == "objects":
        return world.q_objects(W["model"], near=a.get("near"), radius=a.get("radius", 3.0),
                               label=a.get("label"), limit=a.get("limit", 20))
    if action == "height":
        return world.q_height(W["points"], float(a["x"]), float(a["y"]), a.get("radius", 0.35))
    if action == "clearance":
        return world.q_clearance({**W["model"], "occupancy": W["occ"]}, a["a"], a["b"])
    if action == "path":
        return {"cameras": len(W["model"]["layers"]["trajectory"]),
                "trajectory": W["model"]["layers"]["trajectory"][:8]}
    raise ValueError(f"unknown action: {action}")


def _mosaic(a: dict) -> dict:
    from . import mosaic
    return mosaic.build(a["faces"], a["out"], title=a.get("title") or "多立面拼合与偏差场",
                        step=float(a.get("step", 0.5)))


def _lod(a: dict) -> dict:
    from . import lod
    return lod.build(a["input"], a["out"], title=a.get("title") or "点云 LOD 浏览器",
                     style=a.get("style") or "paper", box=a.get("box"),
                     note=a.get("note") or "拖拽旋转 · 滚轮缩放 · 双击复位")


def _fit(a: dict) -> dict:
    from . import fit
    return fit.build(a["job"], a["out"], template=a.get("template", "notre-dame"),
                     title=a.get("title") or "立面配准与偏差报告",
                     step=float(a.get("step", 0.5)))


def _fullpage(a: dict) -> dict:
    from . import procgen
    return procgen.build(a["out"], job=a.get("job"), template=a.get("template", "notre-dame"),
                         title=a.get("title"), scale=a.get("scale"),
                         offset=tuple(a.get("offset") or (0, 0, 0)),
                         max_points=int(a.get("max_points", 0)))


def _demo(a: dict) -> dict:
    out = Path(a["out"]).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    vid = out / "demo_scene.mp4"
    gt = synthetic.make_scene_video(vid, n_frames=a.get("n_frames", 60),
                                    ground_truth=out / "demo_ground_truth.json")
    job = out / "demo_job"
    # the synthetic clip is rendered with the same FOV the pipeline assumes, so\n    # the reconstruction is metric by construction: anchor the scale explicitly\n    summary = pipeline.run(vid, job, scale=1.0, voxel=a.get("voxel", 0.06))
    score = benchmark.score_job(job, out / "demo_ground_truth.json")
    return {"summary": summary, "benchmark": score,
            "video": str(vid), "ground_truth": str(out / "demo_ground_truth.json")}


def _jobs(a: dict) -> dict:
    root = Path(a.get("root") or Path.cwd()).expanduser().resolve()
    found = []
    for p in sorted(root.glob("*/manifest.json")):
        try:
            m = jload(p)
            found.append({"job": str(p.parent), "created": m.get("created"),
                          "summary": m.get("summary")})
        except Exception:
            continue
    return {"root": str(root), "count": len(found), "jobs": found[-30:]}


DISPATCH = {
    "pb_run": _run_all,
    "pb_ingest": lambda a: pipeline.ingest(a["video"], a["job"], fps=a.get("fps", 2.0),
                                           max_frames=a.get("max_frames", 100),
                                           proc_max_dim=a.get("proc_max_dim", 960),
                                           fov_h=a.get("fov_h", 65.0)),
    "pb_reconstruct": lambda a: pipeline.reconstruct(
        a["job"], nfeatures=a.get("nfeatures", 4000), window=a.get("window", 6),
        densify=a.get("densify", True), max_points=a.get("max_points", 200_000),
        engine=a.get("engine", "auto"), chunk=a.get("chunk", 0),
        chunk_overlap=a.get("chunk_overlap", 18),
        dense_features=a.get("dense_features", 6000),
        global_ba=a.get("global_ba", True)),
    "pb_calibrate": lambda a: pipeline.calibrate(
        a["job"], cam_height=a.get("cam_height"), scale=a.get("scale"),
        up_axis=a.get("up_axis", "auto"), refine_ground=a.get("refine_ground", True),
        ref_distance=a.get("ref_distance"), ref_points=a.get("ref_points")),
    "pb_world_model": lambda a: pipeline.world_model(
        a["job"], voxel=a.get("voxel", 0.06), cluster_eps=a.get("cluster_eps", 0.22),
        min_object_points=a.get("min_object_points", 40)),
    "pb_export": lambda a: pipeline.export(
        a["job"], title=a.get("title"), mesh=a.get("mesh", True),
        max_view_points=a.get("max_view_points", 120_000), las=a.get("las", True)),
    "pb_qa": lambda a: pipeline.qa_report(a["job"], gates=a.get("gates")),
    "pb_report": lambda a: pipeline.generate_report(a["job"], title=a.get("title")),
    "pb_fullpage": _fullpage,
    "pb_fit": _fit,
    "pb_mosaic": _mosaic,
    "pb_lod": _lod,
    "pb_loop": lambda a: pipeline.loop_audit(a["job"], min_gap=a.get("min_gap", 12),
                                             min_sim=a.get("min_sim", 0.45),
                                             top_n=a.get("top_n", 10)),
    "pb_status": lambda a: pipeline.status(a["job"]),
    "pb_query": _query,
    "pb_budget": _budget,
    "pb_list_jobs": _jobs,
    "pb_demo": _demo,
    "pb_bench": lambda a: benchmark.score_job(a["job"], a["gt"]),
}


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return float(o) if isinstance(o, np.floating) else int(o)
    if isinstance(o, Path):
        return str(o)
    return o


def handle(msg: dict) -> dict | None:
    method = msg.get("method")
    mid = msg.get("id")
    params = msg.get("params") or {}
    if method is None:
        return None
    if method.startswith("notifications/"):
        return None
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": params.get("protocolVersion", "2025-06-18"),
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": VERSION},
            "instructions": INSTRUCTIONS}}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"resources": []}}
    if method == "prompts/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"prompts": []}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        fn = DISPATCH.get(name)
        if fn is None:
            return {"jsonrpc": "2.0", "id": mid,
                    "error": {"code": -32601, "message": f"unknown tool: {name}"}}
        try:
            result = _jsonable(fn(args))
            text = json.dumps(result, ensure_ascii=False, indent=2)
            return {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": text}],
                "isError": False}}
        except Exception as e:  # surface failures to the model, not to a crash
            log(f"tool {name} failed: {e}", level="err")
            log(traceback.format_exc(), level="err")
            return {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}],
                "isError": True}}
    return {"jsonrpc": "2.0", "id": mid,
            "error": {"code": -32601, "message": f"method not found: {method}"}}


def serve() -> int:
    log(f"MCP server '{SERVER_NAME}' {VERSION} on stdio")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None,
                                         "error": {"code": -32700, "message": f"parse error: {e}"}}) + "\n")
            sys.stdout.flush()
            continue
        try:
            resp = handle(msg)
        except Exception as e:
            log(f"handler crashed: {e}", level="err")
            resp = {"jsonrpc": "2.0", "id": msg.get("id"),
                    "error": {"code": -32603, "message": str(e)}}
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0
