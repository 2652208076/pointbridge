"""Benchmark helpers: score a reconstruction against known camera poses.

Pairing is done through `source_frame` in stage1_ingest.json, so sampled
keyframes line up with the right ground-truth pose instead of being truncated.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .util import jload, umeyama


def ate(est: np.ndarray, gt: np.ndarray, with_scale: bool = True) -> dict:
    n = min(len(est), len(gt))
    est, gt = np.asarray(est, float)[:n], np.asarray(gt, float)[:n]
    s, R, t, aligned = umeyama(est, gt, with_scale=with_scale)
    err = np.linalg.norm(aligned - gt, axis=1)
    path = float(np.linalg.norm(np.diff(gt, axis=0), axis=1).sum()) if n > 1 else 0.0
    return {
        "n": int(n),
        "ate_rmse_m": round(float(np.sqrt((err ** 2).mean())), 4),
        "ate_median_m": round(float(np.median(err)), 4),
        "ate_max_m": round(float(err.max()), 4),
        "path_length_m": round(path, 3),
        "relative_error_pct": round(float(np.sqrt((err ** 2).mean()) / max(path, 1e-9) * 100), 2),
        "similarity_scale": round(float(s), 4),
        "with_scale": bool(with_scale),
    }


def score_job(job: str | Path, gt_path: str | Path) -> dict:
    job = Path(job)
    gt = jload(gt_path)
    cams = jload(job / "calib" / "cameras.json")["cameras"]
    meta = jload(job / "stage1_ingest.json")
    gt_centers = np.asarray(gt["centers"], float)
    probe_frames = int(meta["probe"]["frame_count"]) or len(gt_centers)

    by_source = {f["id"]: f["source_frame"] for f in meta["frames"]}
    pairs, est = [], []
    for c in cams:
        sf = by_source.get(c["frame"])
        if sf is None:
            continue
        gi = int(round(sf * (len(gt_centers) - 1) / max(probe_frames - 1, 1)))
        pairs.append(min(gi, len(gt_centers) - 1))
        est.append(c["center"])
    gt_paired = gt_centers[pairs] if pairs else gt_centers
    out = {"metric": ate(np.array(est), gt_paired, with_scale=True),
           "rigid": ate(np.array(est), gt_paired, with_scale=False),
           "pairing": "source_frame -> ground-truth index"}
    if (job / "world" / "world.json").exists():
        out["world"] = jload(job / "world" / "world.json")["stats"]
        out["camera_height_est_m"] = round(float(np.median([c["center"][2] for c in cams])), 3)
        out["camera_height_gt_m"] = gt.get("cam_height")
    return out
