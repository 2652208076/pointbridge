"""Tests for facade registration + deviation report."""
from __future__ import annotations

import json
import math

import numpy as np

from pointbridge import fit


def test_facade_features_shapes():
    pts, groups = fit.facade_features(step=1.0)
    assert len(pts) > 200
    assert pts.shape[1] == 2
    assert any(name == "rose" for name, _ in groups)
    assert pts[:, 1].min() < 1 and pts[:, 1].max() > 68


def test_recover_similarity_from_synthetic_cloud():
    feats, _ = fit.facade_features(step=1.2)
    s, deg, t = 2.0, 4.0, np.array([3.0, -5.0])
    th = math.radians(deg)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    cloud = ((feats - t) @ R) / s  # inverse of template = s R cloud + t
    rng = np.random.default_rng(1)
    cloud = cloud + rng.normal(0, 0.25, cloud.shape)

    r = fit.fit_facade(cloud, feats, iterations=20)
    assert abs(r["scale"] - 2.0) / 2.0 < 0.15
    angle = math.degrees(math.atan2(r["R"][1, 0], r["R"][0, 0]))
    assert abs(angle - 4.0) < 2.5
    assert r["p50"] < 0.6


def test_build_report(tmp_path):
    job = tmp_path / "job"
    (job / "calib").mkdir(parents=True)
    feats, _ = fit.facade_features(step=1.0)
    rng = np.random.default_rng(2)
    uv = feats + rng.normal(0, 0.2, feats.shape)
    pts3 = np.stack([uv[:, 0], uv[:, 1], rng.normal(0, 0.05, len(uv))], axis=1)
    cols = np.full((len(pts3), 3), 190, np.uint8)
    np.savez(job / "calib" / "cloud.npz", points=pts3.astype(np.float32), colors=cols)
    cams = {"cameras": [{"frame": 0, "R": np.eye(3).tolist(), "t": [0, 0, 0],
                         "center": [0, 0, 5.0], "K": np.eye(3).tolist(),
                         "file": "f0000.jpg", "time": 0.0}]}
    (job / "calib" / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")

    r = fit.build(job, tmp_path / "report.html", title="测试报告")
    assert r["verdict"] in {"pass", "warn", "fail"}
    assert (tmp_path / "report.html").exists()
    text = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "测试报告" in text and "<svg" in text
    assert r["metrics"]["features"] > 200
