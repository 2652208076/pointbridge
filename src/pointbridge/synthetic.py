"""Synthetic benchmark scene: a textured room filmed along a known trajectory.

Produces a video plus ground-truth cameras, so the reconstruction can be
scored (ATE / scale error) without any external dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .slam import estimate_intrinsics
from .util import look_at_R


def make_texture(seed: int = 7, size: int = 1024) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 200, 3).astype(np.uint8)
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = base
    for _ in range(220):
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        r = int(rng.integers(4, 46))
        xy = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        cv2.circle(img, xy, r, c, -1 if rng.random() < 0.6 else int(rng.integers(1, 5)))
    for _ in range(120):
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        p1 = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        p2 = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        cv2.line(img, p1, p2, c, int(rng.integers(1, 6)))
    for _ in range(80):
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        org = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        cv2.putText(img, "".join(rng.choice(list("ABCDEFGHKMNPQRSTUVWXYZ0123456789"), 5)),
                    org, cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.6, 1.8)), c,
                    int(rng.integers(1, 3)), cv2.LINE_AA)
    # speckle noise keeps features alive at many scales
    noise = rng.integers(-18, 19, img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _box_quads(cx, cy, cz, sx, sy, sz):
    """Six faces of an axis-aligned box, each as 4 world corners."""
    x0, x1 = cx - sx / 2, cx + sx / 2
    y0, y1 = cy - sy / 2, cy + sy / 2
    z0, z1 = cz - sz / 2, cz + sz / 2
    return [
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],   # top
        [(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)],   # bottom
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],   # y0 wall
        [(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)],   # y1 wall
        [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)],   # x0 wall
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],   # x1 wall
    ]


def make_scene_video(out: str | Path, *, width: int = 960, height: int = 540,
                     n_frames: int = 60, fps: int = 30, fov_h: float = 65.0,
                     cam_height: float = 1.45, room: float = 9.0, seed: int = 7,
                     ground_truth: str | Path | None = None, progress: bool = True,
                     ang_span_deg: float = 250.0) -> dict:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    quads = [
        [(0, 0, 0), (room, 0, 0), (room, room, 0), (0, room, 0)],        # floor
        [(0, 0, 0), (room, 0, 0), (room, 0, 3), (0, 0, 3)],              # wall y=0
        [(room, 0, 0), (room, room, 0), (room, room, 3), (room, 0, 3)],  # wall x=room
        [(room, room, 0), (0, room, 0), (0, room, 3), (room, room, 3)],  # wall y=room
        [(0, room, 0), (0, 0, 0), (0, 0, 3), (0, room, 3)],              # wall x=0
    ]
    for (cx, cy, cz, sx, sy, sz) in [(2.2, 2.0, 0.35, 1.1, 1.1, 0.7),
                                     (6.6, 3.2, 0.55, 0.9, 0.9, 1.1),
                                     (3.4, 6.8, 0.4, 1.6, 0.7, 0.8)]:
        quads += _box_quads(cx, cy, cz, sx, sy, sz)[:5]                  # no bottom face

    # every surface gets its own texture: identical wallpaper everywhere would
    # make matching ambiguous and the benchmark unrealistically hard
    textures = [make_texture(seed * 97 + k, 768) for k in range(len(quads))]

    K = estimate_intrinsics(width, height, fov_h)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("VideoWriter could not open; try .avi/MJPG")

    centers, Rs, ts_list = [], [], []
    rng = np.random.default_rng(seed + 1)
    center_world = np.array([room / 2, room / 2, 1.0])
    trajectory = []
    for f in range(n_frames):
        ang = np.radians(20 + ang_span_deg * f / max(n_frames - 1, 1))
        r = 3.9 + 0.25 * np.sin(ang * 2)
        C = np.array([center_world[0] + r * np.cos(ang),
                      center_world[1] + r * np.sin(ang),
                      cam_height + 0.05 * np.sin(ang * 3)])
        C[0] = float(np.clip(C[0], 0.6, room - 0.6))
        C[1] = float(np.clip(C[1], 0.6, room - 0.6))
        trajectory.append((C, center_world))

    for C, tgt in trajectory:
        R = look_at_R(C, tgt, up=(0, 0, 1))
        t = -R @ C
        img = np.full((height, width, 3), 18, np.uint8)
        order = sorted(range(len(quads)), key=lambda k: -np.linalg.norm(
            np.mean(quads[k], 0) - C))
        for k in order:
            tex = textures[k]
            ts = tex.shape[0]
            q = np.asarray(quads[k], float)
            P = K @ np.hstack([R, t.reshape(3, 1)])
            proj = P @ np.hstack([q, np.ones((4, 1))]).T
            if np.any(proj[2] <= 1e-6):
                continue
            uv = (proj[:2] / proj[2]).T.astype(np.float32)

            H = cv2.getPerspectiveTransform(
                np.array([[0, 0], [ts, 0], [ts, ts], [0, ts]], np.float32), uv)
            patch = cv2.warpPerspective(tex, H, (width, height), flags=cv2.INTER_LINEAR)
            mask = cv2.warpPerspective(np.full((ts, ts), 255, np.uint8), H, (width, height))
            img[mask > 0] = patch[mask > 0]
        # mild sensor noise + vignette to look like real footage
        img = np.clip(img.astype(np.int16) + rng.integers(-6, 7, img.shape, dtype=np.int16),
                      0, 255).astype(np.uint8)
        writer.write(img)
        centers.append(C.copy())
        Rs.append(R.copy())
        ts_list.append(t.copy())
        if progress and f % 10 == 0:
            print(f"  render {f}/{n_frames}", flush=True)
    writer.release()

    gt = {"video": str(out), "width": width, "height": height, "fps": fps,
          "n_frames": n_frames, "fov_h_deg": fov_h, "cam_height": cam_height,
          "room": room, "K": K.tolist(),
          "centers": [[round(float(v), 5) for v in c] for c in centers],
          "R": [np.round(R, 6).tolist() for R in Rs],
          "t": [np.round(t, 6).tolist() for t in ts_list],
          "objects_gt": [
              {"label": "box", "center": [2.2, 2.0, 0.35], "size": [1.1, 1.1, 0.7]},
              {"label": "box", "center": [6.6, 3.2, 0.55], "size": [0.9, 0.9, 1.1]},
              {"label": "box", "center": [3.4, 6.8, 0.4], "size": [1.6, 0.7, 0.8]}],
          "note": "synthetic renderer, not real footage"}
    if ground_truth:
        Path(ground_truth).write_text(json.dumps(gt, indent=2), encoding="utf-8")
    return gt
