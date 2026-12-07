"""Optional COLMAP engine (pycolmap) for Stage 2.

The native engine has no dependencies and runs anywhere; COLMAP adds proper
bundle adjustment and therefore noticeably better camera trajectories. Select
with `--engine colmap`, or `auto` (COLMAP when importable, native otherwise).

COLMAP writes its log stream straight to file descriptor 1, which would corrupt
the MCP channel on stdout, so every call is wrapped to keep fd 1 pointed at
fd 2 while it runs.
"""
from __future__ import annotations

import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .util import log


def available() -> bool:
    try:
        import pycolmap  # noqa: F401
        return True
    except Exception:
        return False


@contextmanager
def _fd1_to_stderr():
    try:
        saved = os.dup(1)
    except OSError:
        yield
        return
    try:
        os.dup2(2, 1)
        yield
    finally:
        os.dup2(saved, 1)
        os.close(saved)


def reconstruct(frames: list[dict], frames_dir: Path, K: np.ndarray, workdir: Path, *,
                max_features: int = 8000, exhaustive: bool | None = None,
                refine_intrinsics: bool = False, reuse: bool = True,
                loop_pairs: list[tuple[str, str]] | None = None) -> dict:
    import pycolmap

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    db = workdir / "database.db"
    model_dir = workdir / "sparse"
    # 断点续跑：已经建好的模型直接复用。分块作业一次要跑十几分钟，崩一次全丢
    # 太浪费；分块目录按序列顺序编号，复用是安全的
    for sub in sorted(model_dir.glob("*")) if model_dir.exists() else []:
        if reuse and (sub / "cameras.bin").exists():
            import pycolmap as _pc

            rec = _pc.Reconstruction(str(sub))
            if rec.num_reg_images() >= max(2, len(frames) // 3):
                log(f"colmap: reusing model at {sub} ({rec.num_reg_images()} images)")
                return convert(rec, frames)
    for p in (db,):
        if p.exists():
            p.unlink()
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True)

    names = [f["file"] for f in frames]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = f"{fx},{fy},{cx},{cy}"

    fx_opts = pycolmap.FeatureExtractionOptions()
    fx_opts.sift.max_num_features = max_features
    fx_opts.sift.estimate_affine_shape = False
    fx_opts.sift.domain_size_pooling = False

    pair_opts = pycolmap.FeatureMatchingOptions()
    pair_opts.guided_matching = True
    pair_opts.sift.max_ratio = 0.85

    mapper = pycolmap.IncrementalPipelineOptions()
    mapper.ba_refine_focal_length = bool(refine_intrinsics)
    mapper.ba_refine_principal_point = False
    mapper.extract_colors = True
    mapper.multiple_models = False
    mapper.min_num_matches = 15

    with _fd1_to_stderr():
        pycolmap.extract_features(str(db), str(frames_dir), names,
                                  camera_mode=pycolmap.CameraMode.SINGLE,
                                  reader_options=reader, extraction_options=fx_opts)
        use_exhaustive = exhaustive if exhaustive is not None else len(frames) <= 80
        if use_exhaustive:
            pycolmap.match_exhaustive(str(db), matching_options=pair_opts)
        else:
            seq = pycolmap.SequentialPairingOptions()
            seq.overlap = 12
            seq.loop_detection = False
            pycolmap.match_sequential(str(db), pairing_options=seq,
                                      matching_options=pair_opts)
        # 回环对：顺序匹配看不到"绕回来"的帧对，这里补进数据库再做一次验证。
        # 配完之后这些对子会参与三角化和 bundle adjustment，是轨迹能闭上的关键
        if loop_pairs:
            match_list = workdir / "loop_pairs.txt"
            match_list.write_text("\n".join(f"{a} {b}" for a, b in loop_pairs) + "\n",
                                  encoding="utf-8")
            imp = pycolmap.ImportedPairingOptions()
            imp.match_list_path = str(match_list)
            log(f"colmap: matching {len(loop_pairs)} loop pairs from {match_list.name}")
            pycolmap.match_image_pairs(str(db), matching_options=pair_opts,
                                       pairing_options=imp)
        recs = pycolmap.incremental_mapping(str(db), str(frames_dir), str(model_dir), mapper)

    if not recs:
        raise RuntimeError("COLMAP found no reconstruction; try more frames or 'native' engine")
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    return convert(rec, frames)


def convert(rec, frames: list[dict]) -> dict:
    """Map a pycolmap.Reconstruction onto the pipeline's sparse structures."""
    import pycolmap

    # ---- convert to the pipeline's structures
    # 用"位置"而不是 ingest 里的全局 id 做映射：分块重建传进来的是原序列的子集，
    # id 可能是 30..74，直接拿去索引 45 帧的列表会越界
    name_to_frame = {f["file"]: i for i, f in enumerate(frames)}
    images = list(rec.images.values())
    cams = []
    for im in images:
        if not im.has_pose:
            continue
        fid = name_to_frame.get(im.name)
        if fid is None:
            continue
        cw = im.cam_from_world
        if callable(cw):
            cw = cw()
        M = np.asarray(cw.matrix(), float)
        M = M[:3, :4]
        R, t = M[:, :3], M[:, 3]
        cams.append({"frame": fid, "file": im.name, "time": frames[fid]["t"],
                     "kps": int(im.num_points2D() if callable(im.num_points2D) else im.num_points2D),
                     "R": np.round(R, 8).tolist(),
                     "t": np.round(t, 8).tolist(),
                     "center": np.round(-R.T @ t, 8).tolist(),
                     "n_points": int(im.num_points3D)})
    cams.sort(key=lambda c: c["frame"])

    P, C, E, T, OP, OF, OXY = [], [], [], [], [], [], []
    for pid, p in sorted(rec.points3D.items()):
        X = np.asarray(p.xyz, float)
        col = np.asarray(p.color, np.uint8).ravel()
        if col.size < 3:
            col = np.array([200, 200, 200], np.uint8)
        views, xys = [], []
        for el in p.track.elements:
            im = rec.images[el.image_id]
            fid = name_to_frame.get(im.name)
            if fid is None:
                continue
            xy = np.asarray(im.points2D[el.point2D_idx].xy, float)
            views.append(fid)
            xys.append(xy)
        if len(views) < 2:
            continue
        out_id = len(P)
        P.append(X)
        C.append(col[:3])
        has_err = p.has_error() if callable(p.has_error) else p.has_error
        E.append(float(p.error) if has_err else float("nan"))
        T.append(len(views))
        OP.extend([out_id] * len(views))
        OF.extend(views)
        # 观测的像素坐标：跨窗口回环要靠它把 2D-3D 对上，做 PnP 解 Sim3
        OXY.extend(xys)

    if not P:
        raise RuntimeError("COLMAP reconstruction had no multi-view points")

    P = np.asarray(P, float)
    C = np.asarray(C, np.uint8)
    E = np.asarray(E, float)
    if not np.isfinite(E).any():
        E[:] = 0.0
    T = np.asarray(T, np.int32)
    K_out = np.asarray(rec.cameras[list(rec.cameras.keys())[0]].calibration_matrix(), float)
    stats = {
        "median": float(np.nanmedian(E)), "mean": float(np.nanmean(E)),
        "p90": float(np.nanpercentile(E, 90)), "n": int(np.isfinite(E).sum()),
        "registered": len(cams), "frames": len(frames),
        "points": int(len(P)), "mean_track_len": float(T.mean()),
        "fraction_track3plus": float((T >= 3).mean()),
        "retired": int(len(rec.points3D) - len(P)),
        "tracks": int(len(rec.points3D)),
        "engine": f"colmap {pycolmap.__version__}",
    }
    log(f"colmap: {stats['registered']}/{stats['frames']} cameras, {stats['points']} points, "
        f"median reproj {stats['median']:.2f} px")
    return {"points": P, "colors": C, "errors": E, "track_len": T,
            "cameras": cams, "K": K_out, "stats": stats,
            "obs_pid": np.asarray(OP, np.int32), "obs_frame": np.asarray(OF, np.int32),
            "obs_xy": np.asarray(OXY, np.float32).reshape(-1, 2)}
