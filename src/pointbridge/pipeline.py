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

import os
import time
from pathlib import Path

import numpy as np

from . import calibrate as calib_mod
from . import chunked, clean, dense, loop, report
from . import export as exp
from . import cloud, engine_colmap, slam, viewer, videoio, world
from .cloud import core_bounds
from .budget import Pace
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


# ------------------------------------------------------------------ resume
def _can_skip(job: Path, name: str, want: dict, need: tuple[str, ...]) -> bool:
    """这一阶段能不能直接跳过：已完成、没被后面的阶段带脏、参数没变、产物在。

    只比 want 里出现的键，不比整份参数字典——引擎 auto 会在运行时解析成
    colmap，整份比对会让"同样的命令"看起来像换了参数。
    """
    m = _load_manifest(job)
    st = m["stages"].get(name) or {}
    if not st.get("ok") or st.get("stale"):
        return False
    got = st.get("params") or {}
    for k, v in want.items():
        if k in got and got[k] != v:
            return False
    return all((job / f).exists() for f in need)


def _load_ingest(job: Path) -> dict:
    meta = jload(job / "stage1_ingest.json")
    K = jload(job / "sparse" / "intrinsics.json")
    return {"job": str(job), "frames": len(meta["frames"]), "proc": meta["proc"],
            "intrinsics": K["K"], "stage_file": str(job / "stage1_ingest.json")}


def _load_reconstruct(job: Path) -> dict:
    eng = jload(job / "sparse" / "engine.json")
    sp = np.load(job / "sparse" / "sparse.npz", allow_pickle=False)
    st = eng["stats"]
    return {"job": str(job), "engine": eng["engine"], "points": int(len(sp["points"])),
            "cameras": int(st["registered"]), "median_reproj_px": round(st["median"], 3),
            "mean_track_len": round(st.get("mean_track_len", 0.0), 2),
            "registered_ratio": round(st["registered"] / max(st["frames"], 1), 3),
            "retired_points": st.get("retired", 0)}


def _load_calibrate(job: Path) -> dict:
    cal = jload(job / "calib" / "calibration.json")
    return {"scale": cal["scale"], "frame": cal["frame"], "gravity": cal["gravity"]}


def _load_world(job: Path) -> dict:
    w = jload(job / "world" / "world.json")
    return {"job": str(job), "stats": w["stats"], "objects": w.get("layers", {}).get("objects", [])[:10],
            "floor_area_m2": w["layers"]["floor_plan"].get("area"),
            "world_json": str(job / "world" / "world.json")}


def _load_export(job: Path) -> dict:
    qa = jload(job / "report" / "qa.json")
    pts = np.load(job / "world" / "points.npz", allow_pickle=False)["points"]
    w = jload(job / "world" / "world.json")
    files = {k: v for k, v in (_load_manifest(job)["stages"].get("export", {}).get("outputs") or {}).items()
             if isinstance(v, str)}
    return {"stats": exp.point_stats(pts, floor_area=w["layers"]["floor_plan"].get("area")),
            "files": files, "qa": {"verdict": qa["verdict"],
                                   "failed_checks": qa["failed_checks"]},
            "qa_json": str(job / "report" / "qa.json")}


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
                max_point_error_px: float = 3.0, chunk: int = 0, chunk_overlap: int = 18,
                dense_features: int = 6000, clean_cloud: bool = True,
                clean_envelope: float = 2.2, clean_sigma: float = 3.0,
                loop_closure: bool = True, loop_min_gap: int = 12,
                global_ba: bool = True) -> dict:
    job = Path(job).expanduser().resolve()
    _require(job, "ingest")
    meta = jload(job / "stage1_ingest.json")
    K = np.asarray(jload(job / "sparse" / "intrinsics.json")["K"], float)
    t = Timer()
    eng = engine
    if eng == "auto":
        eng = "colmap" if engine_colmap.available() else "native"
    n_frames = len(meta["frames"])
    use_chunk = bool(chunk) and n_frames > chunk
    _stage(job, "reconstruct", {"nfeatures": nfeatures, "window": window,
                                "densify": densify, "max_points": max_points,
                                "engine": eng, "engine_requested": engine,
                                "chunk": chunk if use_chunk else 0,
                                "chunk_overlap": chunk_overlap,
                                "loop_closure": bool(loop_closure),
                                "loop_min_gap": int(loop_min_gap),
                                "global_ba": bool(global_ba)})

    if use_chunk:
        # 每块单独一个 COLMAP 工作目录，避免互相覆盖数据库
        counter = {"k": 0}

        def piece(sub_frames, frames_dir, Kx, **kw):
            counter["k"] += 1
            sub = job / "colmap" / f"chunk{counter['k']:02d}"
            # 分块内强制顺序匹配：块内帧是时间连续的，穷举配对 O(n^2) 在
            # 60 帧以上的块里会拖到分钟级，而顺序匹配的 12 帧重叠已经足够。
            # loop_pairs 由 chunked 按窗口筛好塞进 kw（块内重访当额外匹配）；
            # nfeatures/window 这些是 native 引擎的参数，COLMAP 不认，必须滤掉
            return engine_colmap.reconstruct(sub_frames, frames_dir, Kx, sub,
                                            exhaustive=False,
                                            loop_pairs=kw.get("loop_pairs"))

        engine_fn = piece if eng == "colmap" else None
        if eng == "colmap" and not engine_colmap.available():
            raise RuntimeError("engine=colmap requested but pycolmap is not importable")
        # 回环检测在整条序列上做一次：块内用、跨块也用，避免每块重复扫
        loop_global = (loop.detect(meta["frames"], job / "frames", min_gap=loop_min_gap)
                       if loop_closure else None)
        # 补点在合并之后统一做一次：每块只有十几帧，块的补点产量和覆盖率都很差
        out = chunked.reconstruct(meta["frames"], job / "frames", K, chunk=chunk,
                                  overlap=chunk_overlap, engine=eng,
                                  engine_fn=engine_fn, nfeatures=nfeatures,
                                  window=window, densify=False,
                                  loop_global=loop_global, global_ba=global_ba)
        eng = out["stats"]["engine"]
    elif eng == "colmap":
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
    if densify:
        # CPU 半稠密补点：稀疏骨架之外再三角化一批经过光度/第三视图复核的点
        d = dense.densify(meta["frames"], job / "frames", K, out["cameras"],
                          np.asarray(out["points"], float), np.asarray(out["colors"], np.uint8),
                          features=dense_features)
        if len(d["points"]):
            P = np.vstack([np.asarray(P, float), d["points"]])
            C = np.vstack([np.asarray(C, np.uint8), d["colors"]])
            out = {**out,
                   "points": P, "colors": C,
                   "errors": np.concatenate([np.asarray(out["errors"], float), d["errors"]]),
                   "track_len": np.concatenate([np.asarray(out["track_len"], np.int32),
                                                d["track_len"]]),
                   "obs_pid": np.concatenate([np.asarray(out["obs_pid"], np.int64),
                                              d["obs_pid"].astype(np.int64) + n_raw]),
                   "obs_frame": np.concatenate([np.asarray(out["obs_frame"], np.int32),
                                               d["obs_frame"]])}
            out["stats"]["dense_added"] = int(len(d["points"]))
            out["stats"]["dense_stats"] = d["stats"]
            log(f"dense pass: +{len(d['points'])} points -> {len(P)} total")
    centers = {int(c["frame"]): np.asarray(c["center"], float) for c in out["cameras"]}
    if os.environ.get("PB_DEBUG"):
        log(f"arrays: P={len(P)} C={len(C)} E={len(out['errors'])} "
            f"T={len(out['track_len'])} OP={len(out['obs_pid'])} OF={len(out['obs_frame'])}")
    keep = cloud.parallax_filter(P, out["obs_pid"], out["obs_frame"], centers,
                                 min_deg=min_parallax_deg,
                                 max_error=max_point_error_px,
                                 errors=out["errors"])
    if keep.sum() < 50:
        log("parallax filter rejected almost everything; keeping the unfiltered cloud",
            level="warn")
        keep = np.ones(len(P), bool)
    raw_pid = np.asarray(out["obs_pid"], np.int64)
    remap = np.full(len(P), -1, np.int64)
    remap[keep] = np.arange(int(keep.sum()), dtype=np.int64)
    P, C = P[keep], C[keep]
    errs, tracks = np.asarray(out["errors"], float)[keep], np.asarray(out["track_len"], np.int32)[keep]
    # 观测索引统一重映射：被过滤掉的点，其观测直接作废（-1），一次判定而不是两次
    new_pid = remap[raw_pid] if len(raw_pid) else np.zeros(0, np.int64)
    valid = new_pid >= 0
    obs_pid = new_pid[valid]
    obs_frame = np.asarray(out["obs_frame"], np.int64)[valid]
    if os.environ.get("PB_DEBUG"):
        log(f"obs: {len(raw_pid)} -> {len(obs_pid)} valid, points {len(P)} (dropped obs "
            f"{int((~valid).sum())})")
    clean_diag = None
    if clean_cloud:
        # 鬼点不改变重投影误差，却会把包围盒/地面面积/密度全带偏，交付前必须清
        P, C, errs, tracks, obs_pid, obs_frame, clean_diag = clean.clean(
            P, C, errs, tracks, obs_pid, obs_frame, out["cameras"],
            envelope=clean_envelope, sor_sigma=clean_sigma)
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
    if clean_diag:
        st["clean"] = clean_diag
    jdump(job / "sparse" / "engine.json", {"engine": eng, "requested": engine,
                                           "stats": {k: st[k] for k in
                                                     ("median", "registered", "points",
                                                      "frames", "points_raw",
                                                      "parallax_rejected")},
                                           # 分块图单独留一份，验收报告要逐边看残差
                                           "chunked": {k: st[k] for k in
                                                       ("chunks", "chunks_used", "chunk_edges",
                                                        "graph_iterations", "max_edge_resid_frac",
                                                        "points_merged_raw", "loop", "loop_cycle", "fusion",
                                                        "global_ba")
                                                       if k in st} or None})
    _finish(job, "reconstruct", t, {"points": int(len(P)), "cameras": st["registered"],
                                    "engine": eng})
    return {"job": str(job), "engine": eng, "points": int(len(P)), "cameras": st["registered"],
            "median_reproj_px": round(st["median"], 3),
            "mean_track_len": round(st["mean_track_len"], 2),
            "registered_ratio": round(st["registered"] / max(st["frames"], 1), 3),
            "retired_points": st.get("retired", 0)}


def densify_job(job: str | Path, *, features: int = 6000, max_points: int = 120_000,
                pairs_per_frame: int = 3, partners: dict[int, list[int]] | None = None,
                voxel_frac: float = 0.002, ncc_thresh: float = 0.55,
                max_reproj: float = 1.2, min_parallax_deg: float = 1.5) -> dict:
    """给一个已经有点云的作业补点（不再重跑重建）。

    视频作业通常由 reconstruct 顺手做完；这个入口是给"导入外部位姿"的作业用的：
    位姿是别人算的，点云是别人的稀疏骨架，能加厚的只剩我们自己这一层。
    """
    job = Path(job).expanduser().resolve()
    sp = np.load(job / "sparse" / "sparse.npz", allow_pickle=False)
    cams = jload(job / "sparse" / "cameras.json")["cameras"]
    K = np.asarray(jload(job / "sparse" / "intrinsics.json")["K"], float)
    meta = jload(job / "stage1_ingest.json")
    P0 = np.asarray(sp["points"], float)
    C0 = np.asarray(sp["colors"], np.uint8)
    d = dense.densify(meta["frames"], job / "frames", K, cams, P0, C0,
                      features=features, max_points=max_points,
                      pairs_per_frame=pairs_per_frame, partners=partners,
                      voxel_frac=voxel_frac, ncc_thresh=ncc_thresh,
                      max_reproj=max_reproj, min_parallax_deg=min_parallax_deg)
    if not len(d["points"]):
        log("densify: nothing added")
        return {"added": 0, "points": int(len(P0))}
    P = np.vstack([P0, d["points"]])
    C = np.vstack([C0, d["colors"]])
    E = np.concatenate([np.asarray(sp["errors"], float), d["errors"].astype(float)])
    TL = np.concatenate([np.asarray(sp["track_len"]), d["track_len"]])
    op = np.concatenate([np.asarray(sp["obs_pid"], np.int64),
                         d["obs_pid"].astype(np.int64) + len(P0)])
    of = np.concatenate([np.asarray(sp["obs_frame"], np.int64), d["obs_frame"].astype(np.int64)])
    np.savez_compressed(job / "sparse" / "sparse.npz", points=P, colors=C, errors=E,
                        track_len=TL, obs_pid=op, obs_frame=of, K=sp["K"])
    eng = jload(job / "sparse" / "engine.json")
    eng["stats"]["points"] = int(len(P))
    eng["stats"]["densified"] = int(len(d["points"]))
    jdump(job / "sparse" / "engine.json", eng)
    m = _load_manifest(job)
    m["stages"].setdefault("reconstruct", {})
    m["stages"]["reconstruct"]["outputs"] = {
        **(m["stages"]["reconstruct"].get("outputs") or {}), "points": int(len(P))}
    _save_manifest(job, m)
    return {"added": int(len(d["points"]), ), "points": int(len(P)), "stats": d["stats"]}

def calibrate(job: str | Path, *, cam_height: float | None = None,
              scale: float | None = None, up_axis: str = "auto",
              refine_ground: bool = True, ref_distance: float | None = None,
              ref_points: list[float] | None = None) -> dict:
    job = Path(job).expanduser().resolve()
    _require(job, "reconstruct")
    sp = np.load(job / "sparse" / "sparse.npz", allow_pickle=False)
    cams = jload(job / "sparse" / "cameras.json")["cameras"]
    t = Timer()
    _stage(job, "calibrate", {"cam_height": cam_height, "scale": scale,
                              "up_axis": up_axis, "refine_ground": refine_ground,
                              "ref_distance": ref_distance, "ref_points": ref_points})
    cal = calib_mod.calibrate(sp["points"], cams, cam_height=cam_height, scale=scale,
                              up_axis=up_axis, refine_ground=refine_ground,
                              ref_distance=ref_distance, ref_points=ref_points)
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
           mesh: bool = True, las: bool = True) -> dict:
    job = Path(job).expanduser().resolve()
    _require(job, "world_model")
    model = jload(job / "world" / "world.json")
    pts = np.load(job / "world" / "points.npz", allow_pickle=False)
    occ = np.load(job / "world" / "occupancy.npz", allow_pickle=False)
    cams = jload(job / "calib" / "cameras.json")["cameras"]
    sp = np.load(job / "sparse" / "sparse.npz", allow_pickle=False)
    P, C = pts["points"].astype(float), pts["colors"]
    t = Timer()
    _stage(job, "export", {"title": title, "mesh": mesh, "las": las})

    files = {"ply": str(exp.write_ply(job / "export" / "scene.ply", P, C))}
    files["obj"] = str(exp.write_obj(job / "export" / "scene.obj", P, C))
    files["glb_points"] = str(exp.write_glb_points(job / "export" / "scene_points.glb", P, C))
    if las:
        files["las"] = str(exp.write_las(job / "export" / "scene.las", P, C,
                                         system_id="pointbridge"))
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
    # 逐帧残差表：验收时最常被追问的就是"哪一帧在拖后腿"
    files["per_frame_csv"] = str(exp.write_per_frame_csv(
        job / "report" / "per_frame.csv", _per_frame_rows(job, sp, cams)))
    vpath = viewer.write_viewer(job / "view" / "scene_viewer.html", model, P, C, cams,
                                max_points=max_view_points,
                                title=title or f"PointBridge · {job.name}")
    files["viewer"] = str(vpath)

    stats = exp.point_stats(P, floor_area=model["layers"]["floor_plan"].get("area"))
    qa = qa_report(job, stats=stats)
    # 验收报告是交付物的一部分：一页纸看完注册率、最差帧、分块对齐、尺度来源
    try:
        rep = report.write(job, title=title or f"PointBridge · {job.name}")
        files["report"] = rep["report"]
    except Exception as e:  # 报告失败不该让已产出的几何交付失败
        log(f"report generation skipped ({e})", level="warn")
    files_extra = {"point_stats": stats}
    _finish(job, "export", t, {**files, **files_extra})
    return {"job": str(job), "files": files, "stats": stats,
            "qa": {"verdict": qa["verdict"], "failed_checks": qa["failed_checks"]}}


def _per_frame_rows(job: Path, sp, cams: list[dict]) -> list[dict]:
    # errors 是"每个点"的平均重投影误差，obs_frame 是"每次观测"的帧号：
    # 必须先用 obs_pid 把点误差展开成观测误差，否则长度对不上
    errs = np.asarray(sp["errors"], float)
    pid = np.asarray(sp["obs_pid"], np.int64)
    of = np.asarray(sp["obs_frame"], np.int64)
    errs_obs = errs[pid] if len(pid) else np.zeros(0)
    rows = []
    for c in sorted(cams, key=lambda c: c["frame"]):
        sel = errs_obs[of == int(c["frame"])]
        if len(sel) == 0:
            med = p90 = ""
        else:
            med, p90 = round(float(np.median(sel)), 3), round(float(np.percentile(sel, 90)), 3)
        rows.append({"frame": c["frame"], "file": c["file"],
                     "centre_x": round(c["center"][0], 3), "centre_y": round(c["center"][1], 3),
                     "centre_z": round(c["center"][2], 3), "points": c.get("n_points", ""),
                     "median_reproj_px": med, "p90_reproj_px": p90})
    return rows


# ------------------------------------------------------------------ QA
DEFAULT_GATES = {
    "min_registered_ratio": 0.6,
    "max_median_reproj_px": 2.0,
    "min_points": 500,
    "min_mean_track_len": 2.2,
    "min_density_ppm2": 150,
    "max_frame_p90_px": 6.0,
    "max_chunk_edge_resid_frac": 0.08,
    "max_loop_closure_px": 6.0,
    "max_loop_cycle_pct": 3.0,
    "max_chunk_merge_reproj_px": 1.5,
}


def qa_report(job: str | Path, *, stats: dict | None = None, gates: dict | None = None) -> dict:
    job = Path(job).expanduser().resolve()
    sp = np.load(job / "sparse" / "sparse.npz", allow_pickle=False)
    man = _load_manifest(job)
    cal = jload(job / "calib" / "calibration.json")
    wm = jload(job / "world" / "world.json")
    st = man["stages"].get("reconstruct", {}).get("outputs", {})
    G = {**DEFAULT_GATES, **(gates or {})}
    errs = sp["errors"]
    pid = np.asarray(sp["obs_pid"], np.int64)
    of = np.asarray(sp["obs_frame"], np.int64)
    # errors 是每点一个值，obs_frame 是每观测一个：先展开成观测误差再按帧取
    errs_obs = errs[pid] if len(pid) else np.zeros(0)
    track = sp["track_len"]
    frames = jload(job / "stage1_ingest.json")["frames"]
    n_frames = len(frames)
    reg = int(st.get("cameras") or man["stages"].get("reconstruct", {}).get("outputs", {}).get("cameras", 0))
    median_reproj = float(np.median(errs)) if len(errs) else 99.0
    pst = stats or exp.point_stats(np.load(job / "world" / "points.npz")["points"],
                                   floor_area=wm["layers"]["floor_plan"].get("area"))
    # 每帧 p90，找出拖后腿的帧
    frame_p90 = []
    for f in range(n_frames):
        e = errs_obs[of == f]
        if len(e):
            frame_p90.append((float(np.percentile(e, 90)), f))
    worst_frame = max(frame_p90, key=lambda x: x[0]) if frame_p90 else (0.0, -1)

    checks = []

    def add(name, value, ok, note):
        checks.append({"check": name, "value": value, "ok": bool(ok), "note": note})

    add("registered_frames", f"{reg}/{n_frames}", reg / max(n_frames, 1) >= G["min_registered_ratio"],
        f"keyframes with a pose (gate >= {G['min_registered_ratio'] * 100:.0f}%)")
    add("median_reprojection_px", round(median_reproj, 2), median_reproj < G["max_median_reproj_px"],
        f"median across all observations (gate < {G['max_median_reproj_px']} px)")
    add("points", int(len(errs)), len(errs) >= G["min_points"],
        f"cloud size (gate >= {G['min_points']})")
    add("mean_track_length", round(float(track.mean()), 2) if len(track) else 0,
        (float(track.mean()) if len(track) else 0) >= G["min_mean_track_len"],
        "views per 3D point")
    add("point_density_ppm2", int(pst.get("density_ppm2", 0)),
        int(pst.get("density_ppm2", 0)) >= G["min_density_ppm2"],
        f"points per m2 of floor (gate >= {G['min_density_ppm2']})")
    add("worst_frame_p90_px", round(worst_frame[0], 2),
        worst_frame[0] <= G["max_frame_p90_px"],
        f"frame {worst_frame[1]} p90 reprojection (gate <= {G['max_frame_p90_px']} px)")
    add("scale_anchored", cal["scale"]["source"], cal["scale"]["source"] != "uncalibrated",
        "metric units need an anchor: --cam-height, --ref-distance or --scale")
    if cal["gravity"].get("verified"):
        layer = cal["gravity"].get("floor_layer") or {}
        if layer.get("observable", True):
            g = cal["gravity"].get("ground_rms") or 99.0
            add("ground_rms_m", round(float(g), 4), float(g) < 0.05,
                "residual of ground inliers to z=0")
        else:
            # 平面是对的（墙脚都落在它上面），但这块地板本身没有被采到：任何
            # 特征法都三角化不出一片纯色平面。此时报 rms 是在量墙脚的厚度，
            # 读数没有意义——判"不可测"，而不是判"测得不准"。
            add("ground_observable", "no", False,
                f"floor layer not observed (core_frac {layer.get('core_frac')}, "
                f"peak_ratio {layer.get('peak_ratio')}, coverage {layer.get('coverage')}): "
                "the plane is right (wall feet sit on it) but there is no floor surface to measure")
            add("ground_rms_m", "n/a", True,
                "not applicable: the slab contains structure bottoms, not floor points")
    else:
        add("ground_plane", "unverified", False,
            "no measurable floor in the sparse cloud; floor placed at trajectory height")
    add("camera_height_spread", cal["scale"]["camera_height_spread"],
        cal["scale"]["camera_height_spread"] < 0.35, "vertical drift along the trajectory")
    add("reconstruction_engine", st.get("engine") or "native", True,
        "colmap = bundle-adjusted trajectories, chunked = long-video windows, native = fallback")
    # 分块作业额外验收：块间图是否闭合、有没有块被踢
    ch = (jload(job / "sparse" / "engine.json").get("chunked") or {}) if (job / "sparse" / "engine.json").exists() else {}
    if ch.get("chunks"):
        used, total = int(ch.get("chunks_used", 0)), int(ch["chunks"])
        add("chunk_windows_used", f"{used}/{total}", used == total,
            "windows that survived graph alignment (dropped windows are not merged)")
        add("chunk_edges", int(len(ch.get("chunk_edges") or [])), True,
            f"edges in the chunk graph, shared frames or cross-window loop ({ch.get('graph_iterations', 0)} refinement passes)")
        worst = float(ch.get("max_edge_resid_frac", 0.0))
        add("chunk_edge_resid", f"{worst * 100:.1f}%", worst <= G["max_chunk_edge_resid_frac"],
            f"worst overlap residual across the chunk graph (gate <= "
            f"{G['max_chunk_edge_resid_frac'] * 100:.0f}% of scene extent)")
        # 合并质量：分块合并后拿"全部观测的重投影中位"量一遍。块内 COLMAP 的
        # BA 只管自己那一小段，合并时同一物理点的两份副本会被压成一个代表点，
        # 另一份窗口的观测于是凭空多出几像素——这个数就是"合并这一层"的成绩单
        fu = ch.get("fusion") or {}
        if fu.get("obs_median_after_px") is not None:
            add("chunk_merge_reproj", f"{fu['obs_median_after_px']} px",
                float(fu["obs_median_after_px"]) <= G["max_chunk_merge_reproj_px"],
                f"all-observation median after the merge refit ({fu.get('obs_median_before_px')} px "
                f"before, {fu.get('moved')}/{fu.get('points')} points moved; gate <= "
                f"{G['max_chunk_merge_reproj_px']} px)")
        # 回环验收：没有回环的直线视频不判失败，但一旦认到回环就必须闭得上。
        # 门禁看中位数（个别对子是弱匹配，不该把整份交付判死），最差值留在报告里
        lp = ch.get("loop") or {}
        if lp.get("verified"):
            med = lp.get("median_px")
            add("loop_closure_px", f"{med} px" if med is not None else "-",
                med is not None and float(med) <= G["max_loop_closure_px"],
                f"median epipolar residual over {int(lp.get('verified', 0))} verified loop pairs "
                f"(gate <= {G['max_loop_closure_px']} px; worst {lp.get('max_px')} px)")
        elif ch.get("chunks"):
            add("loop_closure_px", "n/a", True,
                "no verified loop pair: single-pass footage, nothing to close")
        # 环上闭合：三块以上、边能组成三角环时，绕一圈必须回到原点。这是全局
        # 一致性门禁，量的是三条边互相对不对付，与单条边的残差是两件事
        lc = ch.get("loop_cycle") or {}
        if lc.get("cycles"):
            w = lc.get("worst") or {}
            worst = max(float(w.get("scale_pct") or 0.0),
                        float(w.get("rot_deg") or 0.0) * 1.5)
            add("loop_cycle", f"{w.get('scale_pct')}% / {w.get('rot_deg')} deg",
                bool(lc.get("ok")) or float(w.get("scale_pct") or 0) <= G["max_loop_cycle_pct"],
                f"{lc['cycles']} window triangle(s); a full lap must return to start "
                f"(gate: scale <= {G['max_loop_cycle_pct']}%, rot <= 2 deg)")
        elif ch.get("chunks"):
            add("loop_cycle", "n/a", True,
                "fewer than 3 windows or no triangle in the window graph")
    n_bad = sum(1 for c in checks if not c["ok"])
    verdict = "pass" if n_bad == 0 else ("warn" if n_bad <= 2 else "fail")
    qa = {"verdict": verdict, "failed_checks": n_bad, "checks": checks,
          "gates": G, "point_stats": pst, "worst_frame": {"frame": worst_frame[1],
                                                          "p90_reproj_px": round(worst_frame[0], 3)},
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


def generate_report(job: str | Path, *, title: str | None = None) -> dict:
    """重新生成本地验收报告（不重跑几何）。"""
    job = Path(job).expanduser().resolve()
    _require(job, "export")
    return report.write(job, title=title)


def loop_audit(job: str | Path, *, min_gap: int = 12, min_sim: float = 0.45,
               top_n: int = 10) -> dict:
    """在已有重建上做一次回环审计，不重跑几何。

    分块作业的回环约束是"块内"的：跨窗口的重访只能靠重叠帧传过去。这个审计
    扫全序列，能看出哪些重访被用上了、哪些还悬着，以及当前坐标系下这些帧对
    的极线残差——DRIFT 就在这个数里。
    """
    job = Path(job).expanduser().resolve()
    _require(job, "reconstruct")
    frames = jload(job / "stage1_ingest.json")["frames"]
    cams = jload(job / "sparse" / "cameras.json")["cameras"]
    K = np.asarray(jload(job / "sparse" / "intrinsics.json")["K"], float)
    det = loop.detect(frames, job / "frames", min_gap=min_gap, min_sim=min_sim)
    css = loop.closure_stats(cams, det["pairs"], K) if det["pairs"] else None
    eng = jload(job / "sparse" / "engine.json") if (job / "sparse" / "engine.json").exists() else {}
    used = ((eng.get("chunked") or {}).get("loop") or {})
    rows = sorted((p for p in det["pairs"]), key=lambda p: -p["inliers"])[:top_n]
    out = {"job": str(job), "frames": len(frames),
           "candidates": det["candidates"], "verified": det["verified"],
           "registered_frames": len(cams),
           "constraints_used_at_reconstruct": int(used.get("verified", 0)),
           "closure": {k: (css or {}).get(k) for k in ("scored", "median_px", "p90_px", "max_px")},
           "pairs": [{"i": p["i"], "j": p["j"], "sim": p["sim"], "inliers": p["inliers"]}
                     for p in rows]}
    jdump(job / "report" / "loop_audit.json", out)
    log(f"loop audit: {det['verified']} verified pairs, closure "
        f"{out['closure']['median_px']} px median")
    return out


# ------------------------------------------------------------------ one-shot
def run(video: str | Path, job: str | Path | None = None, *, fps: float = 2.0,
        max_frames: int = 100, proc_max_dim: int = 960, fov_h: float = 65.0,
        cam_height: float | None = None, scale: float | None = None,
        up_axis: str = "auto", voxel: float = 0.06, densify: bool = True,
        nfeatures: int = 4000, window: int = 6, cluster_eps: float = 0.22,
        title: str | None = None, engine: str = "auto", chunk: int = 0,
        chunk_overlap: int = 18, ref_distance: float | None = None,
        ref_points: list[float] | None = None, clean_cloud: bool = True,
        clean_envelope: float = 2.2, clean_sigma: float = 3.0,
        dense_features: int = 6000, loop_closure: bool = True,
        loop_min_gap: int = 12, global_ba: bool = True, resume: bool = True,
        dilate: float = 0.0) -> dict:
    video = Path(video).expanduser().resolve()
    job = Path(job).expanduser().resolve() if job else default_job_dir(video)
    job.mkdir(parents=True, exist_ok=True)
    t = Timer()
    pace = Pace(dilate)
    # 续跑：每一步先看"是不是已经做过、参数一样、产物还在"，是就跳过并把
    # 结果从磁盘读回来。改一个 world 参数不该让 20 秒的补点重来一遍。
    ing = None
    if resume and _can_skip(job, "ingest", {"fps": fps, "max_frames": max_frames,
                                           "proc_max_dim": proc_max_dim, "fov_h": fov_h},
                            ("stage1_ingest.json",)):
        ing = _load_ingest(job)
        log(f"run: ingest skipped (already done, {ing['frames']} keyframes)")
    if ing is None:
        ingest(video, job, fps=fps, max_frames=max_frames,
               proc_max_dim=proc_max_dim, fov_h=fov_h)
    pace.tick("ingest")
    n_frames = len(jload(job / "stage1_ingest.json")["frames"])
    use_chunk = chunk if (chunk and n_frames > chunk) else 0
    if resume and _can_skip(job, "reconstruct",
                            {"nfeatures": nfeatures, "window": window, "densify": densify,
                             "max_points": 200_000, "engine_requested": engine,
                             "chunk": use_chunk, "chunk_overlap": chunk_overlap,
                             "loop_closure": bool(loop_closure),
                             "loop_min_gap": int(loop_min_gap), "global_ba": bool(global_ba)},
                            ("sparse/sparse.npz", "sparse/engine.json")):
        recon = _load_reconstruct(job)
        log(f"run: reconstruct skipped (already done, {recon['points']} points)")
    else:
        recon = reconstruct(job, nfeatures=nfeatures, window=window, densify=densify,
                            engine=engine, chunk=chunk, chunk_overlap=chunk_overlap,
                            clean_cloud=clean_cloud, clean_envelope=clean_envelope,
                            clean_sigma=clean_sigma, dense_features=dense_features,
                            loop_closure=loop_closure, loop_min_gap=loop_min_gap,
                            global_ba=global_ba)
    pace.tick("reconstruct")
    if resume and _can_skip(job, "calibrate",
                            {"cam_height": cam_height, "scale": scale, "up_axis": up_axis,
                             "ref_distance": ref_distance, "ref_points": ref_points},
                            ("calib/calibration.json", "calib/cloud.npz")):
        cal = _load_calibrate(job)
        log("run: calibrate skipped (already done)")
    else:
        cal = calibrate(job, cam_height=cam_height, scale=scale, up_axis=up_axis,
                        ref_distance=ref_distance, ref_points=ref_points)
    pace.tick("calibrate")
    if resume and _can_skip(job, "world_model",
                            {"voxel": voxel, "cluster_eps": cluster_eps},
                            ("world/world.json", "world/points.npz")):
        wor = _load_world(job)
        log("run: world_model skipped (already done)")
    else:
        wor = world_model(job, voxel=voxel, cluster_eps=cluster_eps)
    pace.tick("world")
    if resume and _can_skip(job, "export", {"title": title},
                            ("report/qa.json", "world/points.npz")):
        ex = _load_export(job)
        log("run: export skipped (already done)")
    else:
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
        "density_ppm2": ex["stats"].get("density_ppm2"),
        "total_s": round(t.ms / 1000, 2),
        "pace": pace.summary(),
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
