"""Tests for multi-face mosaic and LOD viewer."""
from __future__ import annotations

import base64
import json
import re

import numpy as np

from pointbridge import faces, lod, mosaic


def _make_job(root, face, n_noise=0.02):
    root.mkdir(parents=True, exist_ok=True)
    feats = faces.features(face, step=1.0)
    pl = faces.PLACEMENT[face]
    o = np.array(pl["origin"], float)
    u = np.array(pl["u"], float)
    v = np.array(pl["v"], float)
    w = np.array(pl["w"], float)
    rng = np.random.default_rng(3)
    pts = (o + feats[:, 0:1] * u + feats[:, 1:2] * v
           + rng.normal(0, n_noise, (len(feats), 1)) * w)
    cols = np.full((len(feats), 3), 180, np.uint8)
    (root / "calib").mkdir(exist_ok=True)
    np.savez(root / "calib" / "cloud.npz", points=pts.astype(np.float32), colors=cols)
    R = np.eye(3).tolist()
    cams = {"cameras": [{"frame": 0, "R": R, "t": [0, 0, 0],
                         "center": [0, 0, 5.0], "K": np.eye(3).tolist(),
                         "file": "f0000.jpg", "time": 0.0}]}
    (root / "calib" / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")
    return str(root)


def test_faces_have_features_and_placements():
    for f in faces.FACES:
        pts = faces.features(f, step=1.5)
        assert len(pts) > 80, f
        assert pts[:, 1].min() < 1 and pts[:, 1].max() > 25
    assert set(faces.PLACEMENT) == set(faces.FACES)


def test_mosaic_merges_two_faces(tmp_path):
    wjob = _make_job(tmp_path / "west_job", "west")
    njob = _make_job(tmp_path / "north_job", "north")
    r = mosaic.build([f"west={wjob}", f"north={njob}"], tmp_path / "mosaic")
    assert r["points"] > 100
    assert set(r["covered"]) == {"west", "north"}
    assert (tmp_path / "mosaic" / "mosaic.ply").stat().st_size > 1000
    text = (tmp_path / "mosaic" / "mosaic_report.html").read_text(encoding="utf-8")
    assert "无实测数据" in text and "<svg" in text


def test_lod_levels_monotonic_and_html(tmp_path):
    rng = np.random.default_rng(5)
    pts = rng.normal(0, 10, (6000, 3))
    cols = rng.integers(40, 240, (6000, 3), dtype=np.uint8)
    np.savez(tmp_path / "cloud.npz", points=pts.astype(np.float32), colors=cols)
    r = lod.build(tmp_path / "cloud.npz", tmp_path / "lod.html", title="测试 LOD")
    assert r["levels"] == sorted(r["levels"])
    assert r["levels"][-1] == 6000
    html = (tmp_path / "lod.html").read_text(encoding="utf-8")
    assert "测试 LOD" in html and "webgl" in html
    m = re.search(r"const LEVELS = (\[.*?\]), CENTER", html, re.S)
    levels = json.loads(m.group(1))
    assert len(levels) >= 3
    raw = sum(len(base64.b64decode(lv["pos"])) for lv in levels)
    assert raw == 6000 * 12  # deltas together equal the cloud, no duplication


def test_lod_classic_style_and_crop(tmp_path):
    rng = np.random.default_rng(8)
    pts = np.vstack([rng.normal(0, 8, (500, 3)) + [0, 30, 0],
                     rng.normal(0, 30, (400, 3)) + [0, -0.2, 0]])
    cols = rng.integers(40, 230, (900, 3), dtype=np.uint8)
    np.savez(tmp_path / "cloud.npz", points=pts.astype(np.float32), colors=cols)
    r = lod.build(tmp_path / "cloud.npz", tmp_path / "classic.html",
                  title="经典", style="classic", box=(-40, 0.4, -40, 40, 80, 40))
    assert r["style"] == "classic"
    assert 400 < r["points"] < 900  # ground below y=0.4 and far outskirts dropped
    html = (tmp_path / "classic.html").read_text(encoding="utf-8")
    assert "#05070a" in html and "classic" in html and "正立面" in html
    cc = lod.classic_colors(np.array([[180, 174, 160], [40, 40, 44]], np.uint8))
    assert cc[0].mean() > cc[1].mean()
    assert int(cc[0].mean()) > 150 and int(cc[1].mean()) < 120

    r2 = lod.build(tmp_path / "cloud.npz", tmp_path / "color.html",
                   title="彩色", style="color", box=(-40, 0.4, -40, 40, 80, 40))
    h2 = (tmp_path / "color.html").read_text(encoding="utf-8")
    assert r2["style"] == "color" and "#07090c" in h2 and "vertexColors" in h2
