"""Named building faces and generic facade features for multi-face mosaics."""
from __future__ import annotations

import math

import numpy as np

from .fit import facade_features

# width (m), height (m), kind
FACES = {
    "west":  (43.5, 69.0, "west"),
    "north": (35.0, 45.0, "transept"),
    "south": (35.0, 45.0, "transept"),
    "east":  (30.0, 45.0, "apse"),
}

# 立面局部 (u,v,w) -> 建筑坐标 (x=长轴, y=上, z=横向)。西立面 x=-62，后殿 +61.5。
PLACEMENT = {
    "west":  {"origin": (-62.0, 0.0, 0.0), "u": (0, 0, 1), "v": (0, 1, 0), "w": (-1, 0, 0)},
    "east":  {"origin": (61.5, 0.0, 0.0), "u": (0, 0, 1), "v": (0, 1, 0), "w": (1, 0, 0)},
    "north": {"origin": (0.0, 0.0, 20.0), "u": (1, 0, 0), "v": (0, 1, 0), "w": (0, 0, 1)},
    "south": {"origin": (0.0, 0.0, -20.0), "u": (1, 0, 0), "v": (0, 1, 0), "w": (0, 0, -1)},
}


def features(face: str, step: float = 0.5) -> np.ndarray:
    """Feature points for a face, in face-local metres (u right, v up, w out)."""
    if face not in FACES:
        raise ValueError(f"unknown face {face!r}; have {sorted(FACES)}")
    w, h, kind = FACES[face]
    if kind == "west":
        return facade_features(step)[0]

    pts: list[list[float]] = []

    def line(x0, y0, x1, y1):
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / step) + 1)
        for k in np.linspace(0, 1, n):
            pts.append([x0 + (x1 - x0) * k, y0 + (y1 - y0) * k])

    def arc(cx, cy, r, a0, a1):
        n = max(2, int(abs(a1 - a0) * r / step) + 1)
        for k in np.linspace(a0, a1, n):
            pts.append([cx + r * math.cos(k), cy + r * math.sin(k)])

    def rect(x0, x1, y0, y1):
        line(x0, y0, x1, y0); line(x1, y0, x1, y1)
        line(x1, y1, x0, y1); line(x0, y1, x0, y0)

    if kind == "transept":
        body_h = h * 0.62
        rect(-w / 2, w / 2, 0, body_h)
        line(-w / 2, body_h, 0, h); line(w / 2, body_h, 0, h)      # 山墙
        arc(0, body_h + 2.0, w * 0.16, 0, math.pi)                  # 玫瑰窗
        for cx in (-w / 3, w / 3):
            rect(cx - 2.2, cx + 2.2, 0, body_h * 0.55)
            arc(cx, body_h * 0.55, 2.2, 0, math.pi)
        for x in (-w / 2 + 1.2, w / 2 - 1.2):
            line(x, 0, x, body_h)
    else:  # apse：半圆后殿，竖向壁柱 + 放射窗
        r = w / 2
        arc(0, 0, r, 0, math.pi)
        for k in np.linspace(0, math.pi, 9):
            x0, y0 = r * math.cos(k), r * math.sin(k)
            line(x0, y0, x0 * 0.98, h * 0.82)
        line(-r, h * 0.82, r, h * 0.82)
        for k in np.linspace(0.2, math.pi - 0.2, 5):
            cx, cy = 0.55 * r * math.cos(k), h * 0.45
            arc(cx, cy, 1.4, 0, math.pi)

    return np.unique(np.round(np.asarray(pts), 3), axis=0)


def place(face: str, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Map face-local metres (u,v,w) into the building frame."""
    p = PLACEMENT[face]
    o = np.asarray(p["origin"], float)
    u = np.asarray(p["u"], float)
    v = np.asarray(p["v"], float)
    w = np.asarray(p["w"], float)
    return o + uv[:, 0:1] * u + uv[:, 1:2] * v + depth[:, None] * w
