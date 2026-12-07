"""Stage 1 - ingest: probe a video, pick sharp/moving keyframes, store metadata."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .util import jdump, log


def probe(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    info = {
        "fps": float(cap.get(cv2.CAP_PROP_FPS)) or 30.0,
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration_s"] = round(info["frame_count"] / info["fps"], 3) if info["fps"] else None
    if info["width"] == 0 or info["height"] == 0:
        ok, frame = cap.read()
        if ok:
            info["height"], info["width"] = frame.shape[:2]
            info["frame_count"] = max(1, info["frame_count"])
    cap.release()
    return info


def sample_frames(
    video: str | Path,
    out_dir: str | Path,
    *,
    fps: float = 2.0,
    max_frames: int = 120,
    proc_max_dim: int = 960,
    blur_ratio: float = 0.45,
    min_motion: float = 1.2,
    jpeg_quality: int = 92,
) -> dict:
    """Decode the video, keep a sparse set of usable keyframes.

    Frames are scored on sharpness (Laplacian variance) and inter-frame motion,
    then the worst ones are dropped. Coordinates and intrinsics downstream are
    always expressed at the *processed* resolution, so `proc_scale` is kept.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("f*.jpg"):
        old.unlink()

    info = probe(video)
    cap = cv2.VideoCapture(str(video))
    step = max(1, int(round(info["fps"] / max(fps, 0.01))))
    scale = min(1.0, proc_max_dim / max(info["width"], info["height"]))

    raw: list[dict] = []
    prev_small = None
    idx = 0
    kept_write = 0
    tmp_paths: list[Path] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            small = cv2.resize(frame, (320, max(1, int(320 * frame.shape[0] / frame.shape[1]))),
                               interpolation=cv2.INTER_AREA)
            gsmall = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            blur = float(cv2.Laplacian(gsmall, cv2.CV_32F).var())
            motion = 0.0 if prev_small is None else float(
                np.mean(np.abs(gsmall.astype(np.float32) - prev_small.astype(np.float32)))
            )
            prev_small = gsmall
            if scale < 1.0:
                frame = cv2.resize(
                    frame,
                    (int(round(frame.shape[1] * scale)), int(round(frame.shape[0] * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            p = out / f"_raw_{kept_write:05d}.jpg"
            cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            tmp_paths.append(p)
            raw.append({"raw": kept_write, "source_frame": idx,
                        "t": round(idx / info["fps"], 4), "blur": round(blur, 2),
                        "motion": round(motion, 2)})
            kept_write += 1
        idx += 1
        if len(raw) >= max_frames:
            break
    cap.release()

    if not raw:
        raise RuntimeError("no frames decoded")

    blurs = np.array([r["blur"] for r in raw])
    motions = np.array([r["motion"] for r in raw])
    thr = max(12.0, float(np.median(blurs)) * blur_ratio)
    keep = []
    for i, r in enumerate(raw):
        usable = r["blur"] >= thr
        moving = r["motion"] >= min_motion or i == 0
        if usable and moving:
            keep.append(r)
    if len(keep) < 3:  # very static / very short clip: fall back to sharpest frames
        order = np.argsort(-blurs)[: max(3, min(12, len(raw)))]
        keep = [raw[i] for i in sorted(order)]
    if len(keep) > max_frames:
        sub = np.linspace(0, len(keep) - 1, max_frames).round().astype(int)
        keep = [keep[i] for i in np.unique(sub)]

    frames = []
    for n, r in enumerate(keep):
        src = tmp_paths[r["raw"]]
        dst = out / f"f{n:04d}.jpg"
        src.replace(dst)
        img = cv2.imread(str(dst))
        frames.append({
            "id": n,
            "file": dst.name,
            "source_frame": r["source_frame"],
            "t": r["t"],
            "blur": r["blur"],
            "motion": r["motion"],
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
        })
    for p in tmp_paths:
        if p.exists():
            p.unlink()

    meta = {
        "video": str(video),
        "probe": info,
        "proc": {
            "width": frames[0]["width"],
            "height": frames[0]["height"],
            "proc_scale": round(scale, 5),
        },
        "sampling": {"target_fps": fps, "decoded_step": step, "max_frames": max_frames,
                     "blur_threshold": round(thr, 2), "min_motion": min_motion},
        "frames": frames,
        "dropped": len(raw) - len(frames),
    }
    jdump(out.parent / "stage1_ingest.json", meta)
    log(f"ingest: {len(frames)} keyframes kept / {len(raw)} decoded "
        f"({meta['proc']['width']}x{meta['proc']['height']})")
    return meta
