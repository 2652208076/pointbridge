"""Job orchestration.

Stages are individually callable so an LLM (via CLI or MCP) can drive the
pipeline step by step, inspect intermediate output, and re-run one stage
without paying for the rest:

    ingest -> reconstruct -> calibrate -> world_model -> export

Every stage persists its state under the job directory and records timing +
parameters in manifest.json. Re-running an earlier stage marks later stage
outputs stale.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import calibrate as calib_mod
from . import export as exp
from . import cloud, engine_colmap, slam, viewer, videoio, world
from .cloud import core_bounds
from .util import VERSION, jdump, jload, log, now_iso, sha256_file, Timer

STAGE_ORDER = ["ingest", "reconstruct", "calibrate", "world_model", "export"]


# ------------------------------------------------------------------ job bookkeeping
def _manifest_path(job: Path) -> Path:
    return job / "manifest.json"


def _load_manifest(job: Path) -> dict:
    p = _manifest_path(job)
    if p.exists():
        return jload(p)
    return {"tool": "pointbridge", "version": VERSION, "created": now_iso(),
            "job": str(job), "params": {}, "stages": {}}


def _save_manifest(job: Path, m: dict) -> None:
    m["updated"] = now_iso()
    _manifest_path(job).parent.mkdir(parents=True, exist_ok=True)
    jdump(_manifest_path(job), m)


def _stage(job: Path, name: str, params: dict | None = None):
    m = _load_manifest(job)
    idx = STAGE_ORDER.index(name)
    for later in STAGE_ORDER[idx + 1:]:
        if later in m["stages"]:
            m["stages"][later]["stale"] = True
    m["stages"][name] = {"at": now_iso(), "params": params or {}, "ok": False}
    _save_manifest(job, m)
    return m


def _finish(job: Path, name: str, t: Timer, outputs: dict | None = None) -> None:
    m = _load_manifest(job)
    m["stages"].setdefault(name, {})
    m["stages"][name].update({"ms": t.ms, "ok": True, "outputs": outputs or {}})
    _save_manifest(job, m)


def default_job_dir(video: Path, base: Path | None = None) -> Path:
    root = base or (Path.cwd() / "jobs")
    stem = video.stem.replace(" ", "_")[:40]
    return root / f"{stem}_{time.strftime('%Y%m%d-%H%M%S')}"


# ------------------------------------------------------------------ stages
def ingest(video: str | Path, job: str | Path, *, fps: float = 2.0, max_frames: int = 100,
           proc_max_dim: int = 960, fov_h: float = 65.0) -> dict:
    video = Path(video).expanduser().resolve()
    job = Path(job).expanduser().resolve()
    job.mkdir(parents=True, exist_ok=True)
    if not video.exists():
        raise FileNotFoundError(f"video not found: {video}")
    t = Timer()
    m = _stage(job, "ingest", {"fps": fps, "max_frames": max_frames,
                               "proc_max_dim": proc_max_dim, "fov_h": fov_h})
    m["video"] = str(video)
    m["video_sha256"] = sha256_file(video)
    m["params"].update({"fps": fps, "max_frames": max_frames,
                        "proc_max_dim": proc_max_dim, "fov_h": fov_h})
    _save_manifest(job, m)

    meta = videoio.sample_frames(video, job / "frames", fps=fps,
                                 max_frames=max_frames, proc_max_dim=proc_max_dim)
    # a short clip at 2 fps can yield a handful of frames: not enough for SfM.
    # Sample denser instead of failing later in reconstruction.
    probe = videoio.probe(video)
    n_probe = int(probe.get("frame_count") or 0)
    if len(meta["frames"]) < 24 and n_probe >= 24:
        dense_fps = min(30.0, max(4.0, fps * 24.0 / max(len(meta["frames"]), 1)))
        log(f"ingest: only {len(meta['frames'])} keyframes at {fps} fps, "
            f"resampling at {dense_fps:.1f} fps for enough overlap")
        meta = videoio.sample_frames(video, job / "frames", fps=dense_fps,
                                     max_frames=max_frames, proc_max_dim=proc_max_dim)
        m["params"]["fps"] = dense_fps
        _save_manifest(job, m)
    if len(meta["frames"]) < 8:
        raise RuntimeError(
            f"video yielded only {len(meta['frames'])} usable keyframes; "
            "record a longer/slower clip, or raise --max-frames")
    K = slam.estimate_intrinsics(meta["proc"]["width"], meta["proc"]["height"], fov_h)
    jdump(job / "sparse" / "intrinsics.json", {
        "K": K.tolist(), "fov_h_deg": fov_h,
        "width": meta["proc"]["width"], "height": meta["proc"]["height"],
        "source": "fov-derived", "note": "pass --fov-h if the lens is wider/narrower"})
    _finish(job, "ingest", t, {"frames": len(meta["frames"]), "meta": "stage1_ingest.json"})
    return {"job": str(job), "frames": len(meta["frames"]),
            "proc": meta["proc"], "intrinsics": K.round(3).tolist(),
            "stage_file": str(job / "stage1_ingest.json")}


def _require(job: Path, stage: str) -> None:
    m = _load_manifest(job)
    st = m["stages"].get(stage)
    if not st or not st.get("ok"):
        raise RuntimeError(f"stage '{stage}' has not run in {job}; run it first")
    if st.get("stale"):
        log(f"stage '{stage}' output is stale (an earlier stage re-ran)", level="warn")


def reconstruct(job: str | Path, *, nfeatures: int = 4000, window: int = 6,
                densify: bool = True, max_points: int = 200_000,
                engine: str = "auto", min_parallax_deg: float = 1.0,
                max_point_error_px: float = 3.0) -> dict:
    job = Path(job).expanduser().resolve()
    _require(job, "ingest")
    meta = jload(job / "stage1_ingest.json")
    K = np.asarray(jload(job / "sparse" / "intrinsics.json")["K"], float)
    t = Timer()
    eng = engine
    if eng == "auto":
        eng = "colmap" if engine_colmap.available() else "native"
    _stage(job, "reconstruct", {"nfeatures": nfeatures, "window": window,
                                "densify": densify, "max_points": max_points,
                                "engine": eng, "engine_requested": engine})
    if eng == "colmap":
        try:
            out = engine_colmap.reconstruct(meta["frames"], job / "frames", K, job / "colmap")
        except Exception as e:
            log(f"colmap engine failed ({e}); falling back to native", level="warn")
            eng = "native"
            out = slam.reconstruct(meta["frames"], job / "frames", K, nfeatures=nfeatures,
                                   window=window, densify=densify)
    else:
        out = slam.reconstruct(meta["frames"], job / "frames", K, nfeatures=nfeatures,
                               window=window, densify=densify)
    P, C = out["points"], out["colors"]
    n_raw = len(P)
    centers = {int(c["frame"]): np.asarray(c["center"], float) for c in out["cameras"]}
    keep = cloud.parallax_filter(P, out["obs_pid"], out["obs_frame"], centers,
                                 min_deg=min_parallax_deg,
                                 max_error=max_point_error_px,
                                 errors=out["errors"])
    if keep.sum() < 50:
        log("parallax filter rejected almost everything; keeping the unfiltered cloud",
            level="warn")
        keep = np.ones(n_raw, bool)
    raw_pid = np.asarray(out["obs_pid"], np.int64)
    obs_keep = keep[raw_pid]
    remap = np.full(n_raw, -1, np.int64)
    remap[keep] = np.arange(int(keep.sum()), dtype=np.int64)
    P, C = P[keep], C[keep]
    errs, tracks = out["errors"][keep], out["track_len"][keep]
    obs_pid, obs_frame = remap[raw_pid[obs_keep]], \
        np.asarray(out["obs_frame"], np.int64)[obs_keep]
    exp.write_ply(job / "sparse" / "points.ply", P, C)
    jdump(job / "sparse" / "cameras.json", {"cameras": out["cameras"]})
    np.savez_compressed(job / "sparse" / "sparse.npz", points=P, colors=C,
                        errors=errs, track_len=tracks,
                        obs_pid=obs_pid, obs_frame=obs_frame, K=K)
    st = out["stats"]
    st["engine"] = eng
    st["points_raw"] = int(n_raw)
    st["parallax_rejected"] = int(n_raw - len(P))
    st["points"] = int(len(P))
    st["mean_track_len"] = float(tracks.mean()) if len(tracks) else 0.0
    jdump(job / "sparse" / "engine.json", {"engine": eng, "requested": engine,
                                           "stats": {k: st[k] for k in
                                                     ("median", "registered", "points",
                                                      "frames", "points_raw",
                                                      "parallax_rejected")}})
    _finish(job, "reconstruct", t, {"points": int(len(P)), "cameras": st["registered"],
                                    "engine": eng})
    return {"job": str(job), "engine": eng, "points": int(len(P)), "cameras": st["registered"],
            "median_reproj_px": round(st["median"], 3),
            "mean_track_len": round(st["mean_track_len"], 2),
            "registered_ratio": round(st["registered"] / max(st["frames"], 1), 3),
            "retired_points": st.get("retired", 0)}


def calibrate(job: str | Path, *, cam_height: float | None = None,
              scale: float | None = None, up_axis: str = "auto",
              refine_ground: bool = True) -> dict:
    job = Path(job).expanduser().resolve()
    _require(job, "reconstruct")
    sp = np.load(job / "sparse" / "sparse.npz", allow_pickle=False)
    cams = jload(job / "sparse" / "cameras.json")["cameras"]
    t = Timer()
    _stage(job, "calibrate", {"cam_height": cam_height, "scale": scale,
                              "up_axis": up_axis, "refine_ground": refine_ground})
    cal = calib_mod.calibrate(sp["points"], cams, cam_height=cam_height, scale=scale,
                              up_axis=up_axis, refine_ground=refine_ground)
    jdump(job / "calib" / "calibration.json", cal["report"])
    jdump(job / "calib" / "cameras.json", {"cameras": cal["cameras"]})
    np.savez_compressed(job / "calib" / "cloud.npz",
                        points=cal["points"].astype(np.float32), colors=sp["colors"])
    _finish(job, "calibrate", t, {"scale": cal["report"]["scale"]["source"]})
    return {"job": str(job), **cal["report"]}


def world_model(job: str | Path, *, voxel: float = 0.06, cluster_eps: float = 0.22,
                min_object_points: int = 40, core_trim: float = 3.0) -> dict:
    job = Path(job).expanduser().resolve()
    _require(job, "calibrate")
    cl = np.load(job / "calib" / "cloud.npz", allow_pickle=False)
    sp = np.load(job / "sparse" / "sparse.npz", allow_pickle=False)
    cams = jload(job / "calib" / "cameras.json")["cameras"]
    cal = jload(job / "calib" / "calibration.json")
    K = np.asarray(jload(job / "sparse" / "intrinsics.json")["K"], float)
    meta = jload(job / "stage1_ingest.json")
    t = Timer()
    _stage(job, "world_model", {"voxel": voxel, "cluster_eps": cluster_eps,
                                "min_object_points": min_object_points})
    P_all = cl["points"].astype(float)
    C_all = cl["colors"]
    # trim the far triangulation strays: extent, floor and grid all depend on it
    lo, hi = core_bounds(P_all, trim=core_trim, iters=4)
    mask = np.all((P_all >= lo) & (P_all <= hi), axis=1)
    pts, cols = P_all[mask], C_all[mask]
    kept_ids = np.flatnonzero(mask)
    remap = -np.ones(len(P_all), np.int64)
    remap[kept_ids] = np.arange(len(kept_ids))
    obs_keep = mask[sp["obs_pid"]]
    obs_pid = remap[sp["obs_pid"]][obs_keep].astype(np.int32)
    obs_frame = sp["obs_frame"][obs_keep].astype(np.int32)
    log(f"world: trimmed {int((~mask).sum())} far points, keeping {len(pts)}")

    W = world.build_world(pts, cols, cams, cal, K,
                          (meta["proc"]["width"], meta["proc"]["height"]),
                          obs_pid, obs_frame, voxel=voxel,
                          cluster_eps=cluster_eps, min_object_points=min_object_points)
    m = _load_manifest(job)
    model = W["model"]
    model["provenance"] = {"tool": f"pointbridge {VERSION}", "created": now_iso(),
                           "video_sha256": m.get("video_sha256"),
                           "video": m.get("video"),
                           "intrinsics_source": "fov-derived",
                           "label_source": "geometric heuristic (not a learned classifier)",
                           "trimmed_points": int((~mask).sum())}
    model["stats"]["trimmed_points"] = int((~mask).sum())
    jdump(job / "world" / "world.json", model)
    jdump(job / "world" / "objects.json", {"count": len(W["objects"]),
                                           "classifier": "geometric-heuristic",
                                           "objects": W["objects"]})
    np.savez_compressed(job / "world" / "points.npz",
                        points=pts.astype(np.float32), colors=cols)
    occ = W["occupancy"]
    np.savez_compressed(job / "world" / "occupancy.npz", occ=occ["occ"], hits=occ["hits"],
                        free=occ["free_hits"], origin=occ["origin"], voxel=occ["voxel"])
    _finish(job, "world_model", t, {"objects": len(W["objects"]),
                                    "occupied_voxels": int(occ["occ"].sum())})
    return {"job": str(job), "stats": W["stats"],
            "objects": W["objects"][:10], "floor_area_m2": W["floor_plan"]["area"],
            "world_json": str(job / "world" / "world.json")}


def export(job: str | Path, *, title: str | None = None, max_view_points: int = 120_000,
           mesh: bool = True) -> dict:
    job = Path(job).expanduser().resolve()
    _require(job, "world_model")
    model = jload(job / "world" / "world.json")
    pts = np.load(job / "world" / "points.npz", allow_pickle=False)
    occ = np.load(job / "world" / "occupancy.npz", allow_pickle=False)
    cams = jload(job / "calib" / "cameras.json")["cameras"]
    P, C = pts["points"].astype(float), pts["colors"]
    t = Timer()
    _stage(job, "export", {"title": title, "mesh": mesh})

    files = {"ply": str(exp.write_ply(job / "export" / "scene.ply", P, C))}
    files["obj"] = str(exp.write_obj(job / "export" / "scene.obj", P, C))
    files["glb_points"] = str(exp.write_glb_points(job / "export" / "scene_points.glb", P, C))
    if mesh:
        occ_d = {k: occ[k] for k in occ.files}
        v, f, vc = exp.mesh_from_occupancy(occ_d, point_colors=C, point_xyz=P)
        if v is not None:
            files["glb_mesh"] = str(exp.write_glb_mesh(job / "export" / "scene_mesh.glb", v, f, vc))
            files["obj_mesh"] = str(exp.write_obj(job / "export" / "scene_mesh.obj", v, vc, faces=f))
    files["geojson"] = str(exp.write_geojson(job / "world" / "floorplan.geojson",
                                            model["layers"]["floor_plan"]))
    files["csv"] = str(exp.write_objects_csv(job / "world" / "objects.csv",
                                            model["layers"]["objects"]))
    vpath = viewer.write_viewer(job / "view" / "scene_viewer.html", model, P, C, cams,
                                max_points=max_view_points,
                                title=title or f"PointBridge · {job.name}")
    files["viewer"] = str(vpath)

    qa = qa_report(job)
    _finish(job, "export", t, files)
    return {"job": str(job), "files": files, "qa": {"verdict": qa["verdict"],
                                                    "failed_checks": qa["failed_checks"]}}


# ------------------------------------------------------------------ QA
def qa_report(job: str | Path) -> dict:
    job = Path(job).expanduser().resolve()
    sp = np.load(job / "sparse" / "sparse.npz", allow_pickle=False)
    man = _load_manifest(job)
    cal = jload(job / "calib" / "calibration.json")
    wm = jload(job / "world" / "world.json")
    st = man["stages"].get("reconstruct", {}).get("outputs", {})
    errs = sp["errors"]
    track = sp["track_len"]
    frames = jload(job / "stage1_ingest.json")["frames"]
    n_frames = len(frames)
    reg = int(st.get("cameras") or man["stages"].get("reconstruct", {}).get("outputs", {}).get("cameras", 0))
    median_reproj = float(np.median(errs)) if len(errs) else 99.0

    checks = []

    def add(name, value, ok, note):
        checks.append({"check": name, "value": value, "ok": bool(ok), "note": note})

    add("registered_frames", f"{reg}/{n_frames}", reg / max(n_frames, 1) >= 0.6,
        "share of keyframes that produced a pose")
    add("median_reprojection_px", round(median_reproj, 2), median_reproj < 2.0,
        "<=2 px usually means reliable geometry")
    add("points", int(len(errs)), len(errs) >= 500, "sparse + densified point count")
    add("mean_track_length", round(float(track.mean()), 2) if len(track) else 0,
        (float(track.mean()) if len(track) else 0) >= 2.2, "views per 3D point")
    add("scale_anchored", cal["scale"]["source"], cal["scale"]["source"] != "uncalibrated",
        "metric units need --cam-height with a visible floor, or --scale")
    if cal["gravity"].get("verified"):
        g = cal["gravity"].get("ground_rms") or 99.0
        add("ground_rms_m", round(float(g), 4), float(g) < 0.05,
            "residual of ground inliers to z=0")
    else:
        add("ground_plane", "unverified", False,
            "no measurable floor in the sparse cloud; floor placed at trajectory height")
    add("camera_height_spread", cal["scale"]["camera_height_spread"],
        cal["scale"]["camera_height_spread"] < 0.35, "vertical drift along the trajectory")
    add("reconstruction_engine", st.get("engine") or "native", True,
        "colmap = bundle-adjusted trajectories, native = dependency-free fallback")
    n_bad = sum(1 for c in checks if not c["ok"])
    verdict = "pass" if n_bad == 0 else ("warn" if n_bad <= 2 else "fail")
    qa = {"verdict": verdict, "failed_checks": n_bad, "checks": checks,
          "stats": wm["stats"], "created": now_iso(), "job": str(job)}
    jdump(job / "report" / "qa.json", qa)
    (job / "report").mkdir(parents=True, exist_ok=True)
    (job / "report" / "qa.md").write_text(_qa_md(qa), encoding="utf-8")
    return qa


def _qa_md(qa: dict) -> str:
    lines = ["# 重建质量报告", "",
             f"- 结论：**{qa['verdict'].upper()}**（未通过 {qa['failed_checks']} 项）",
             f"- 生成时间：{qa['created']}", "",
             "| 检查项 | 数值 | 结果 | 说明 |", "|---|---|---|---|"]
    for c in qa["checks"]:
        lines.append(f"| {c['check']} | {c['value']} | {'通过' if c['ok'] else '需注意'} | {c['note']} |")
    lines += ["", "## 世界统计", ""]
    for k, v in qa.get("stats", {}).items():
        lines.append(f"- `{k}`: {v}")
    lines += ["", "> 标签来自尺寸启发式，不是训练过的语义分类器。",
              "> 只有提供尺度锚点时输出才是米制。", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ one-shot
def run(video: str | Path, job: str | Path | None = None, *, fps: float = 2.0,
        max_frames: int = 100, proc_max_dim: int = 960, fov_h: float = 65.0,
        cam_height: float | None = None, scale: float | None = None,
        up_axis: str = "auto", voxel: float = 0.06, densify: bool = True,
        nfeatures: int = 4000, window: int = 6, cluster_eps: float = 0.22,
        title: str | None = None, engine: str = "auto") -> dict:
    video = Path(video).expanduser().resolve()
    job = Path(job).expanduser().resolve() if job else default_job_dir(video)
    job.mkdir(parents=True, exist_ok=True)
    t = Timer()
    ingest(video, job, fps=fps, max_frames=max_frames,
           proc_max_dim=proc_max_dim, fov_h=fov_h)
    recon = reconstruct(job, nfeatures=nfeatures, window=window, densify=densify, engine=engine)
    cal = calibrate(job, cam_height=cam_height, scale=scale, up_axis=up_axis)
    wor = world_model(job, voxel=voxel, cluster_eps=cluster_eps)
    ex = export(job, title=title)
    m = _load_manifest(job)
    m["total_ms"] = t.ms
    _save_manifest(job, m)
    summary = {
        "job": str(job),
        "verdict": ex["qa"]["verdict"],
        "frames": m["stages"]["ingest"]["outputs"].get("frames"),
        "points": recon["points"], "cameras": recon["cameras"], "engine": recon.get("engine"),
        "median_reproj_px": recon["median_reproj_px"],
        "scale": cal["scale"]["source"], "units": cal["frame"]["units"],
        "trajectory_m": wor["stats"]["trajectory_length_m"],
        "floor_area_m2": wor["stats"]["floor_area_m2"],
        "objects": wor["stats"]["objects"],
        "total_s": round(t.ms / 1000, 2),
        "files": ex["files"],
    }
    m["summary"] = summary
    _save_manifest(job, m)
    log(f"done in {t.ms / 1000:.1f}s -> {job}")
    return summary


def status(job: str | Path) -> dict:
    job = Path(job).expanduser().resolve()
    p = _manifest_path(job)
    if not p.exists():
        raise FileNotFoundError(f"no job manifest in {job}")
    m = jload(p)
    return {"job": str(job), "version": m.get("version"), "created": m.get("created"),
            "updated": m.get("updated"), "video": m.get("video"),
            "stages": {k: {kk: vv for kk, vv in v.items() if kk != "outputs"}
                       for k, v in m.get("stages", {}).items()},
            "summary": m.get("summary"), "artifacts": m.get("artifacts")}


def load_world(job: str | Path) -> dict:
    job = Path(job).expanduser().resolve()
    pts = np.load(job / "world" / "points.npz", allow_pickle=False)
    occ = np.load(job / "world" / "occupancy.npz", allow_pickle=False)
    return {"dir": job, "model": jload(job / "world" / "world.json"),
            "points": pts["points"], "colors": pts["colors"], "occ": {k: occ[k] for k in occ.files}}
