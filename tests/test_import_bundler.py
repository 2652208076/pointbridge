"""Bundler 导入：解析、round-trip、缩放假设。"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pointbridge import importers


def _write_bundle(path: Path, cams, pts):
    lines = ["# Bundle file v0.3", f"{len(cams)} {len(pts)}"]
    for f, R, t in cams:
        lines.append(" ".join(f"{v:.8f}" for v in [f, 0.0, 0.0] + np.ravel(R).tolist() + list(t)))
    for xyz, rgb, views in pts:
        lines.append(" ".join(f"{v:.8f}" for v in xyz) + f" {rgb[0]} {rgb[1]} {rgb[2]} {len(views)} "
                     + " ".join(f"{v} 0" for v in views))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_parse_bundle_reads_cameras_and_points(tmp_path):
    R = np.eye(3)
    cams = [(500.0, R, np.array([0.0, 0.0, 0.0])),
            (600.0, R, np.array([1.0, 0.0, 0.0]))]
    pts = [((0.0, 0.0, 3.0), (10, 20, 30), [0, 1]),
           ((0.5, 0.5, 3.0), (40, 50, 60), [0])]
    f = tmp_path / "bundle.out"
    _write_bundle(f, cams, pts)
    got = importers.parse_bundle(f)
    assert len(got["cameras"]) == 2 and got["cameras"][1]["f"] == 600.0
    assert got["xyz"].shape == (2, 3) and got["rgb"][1].tolist() == [40, 50, 60]
    assert got["views"] == [[0, 1], [0]]


def test_import_bundler_builds_a_job_with_per_frame_k(tmp_path):
    tmp = tmp_path
    imgs = tmp / "images"
    imgs.mkdir()
    for i in range(3):
        # 200x150（4:3），黑边/缩放都能算清楚
        cv2.imwrite(str(imgs / f"img{i}.jpg"), np.full((150, 200, 3), 60 + i * 20, np.uint8))
    R = np.eye(3)
    cams = [(400.0, R, np.array([0.0, 0.0, 0.0])),
            (400.0, R, np.array([0.4, 0.0, 0.0])),
            (400.0, R, np.array([0.8, 0.0, 0.0]))]
    pts = [((0.0, 0.0, 3.0), (255, 0, 0), [0, 1, 2]),
           ((0.3, 0.2, 3.2), (0, 255, 0), [0, 1]),
           ((0.6, -0.1, 3.1), (0, 0, 255), [0])]      # 只被 1 台看到 -> 默认被 min_track 过滤
    _write_bundle(tmp / "bundle.out", cams, pts)

    r = importers.import_bundler(tmp / "bundle.out", imgs, tmp / "job", max_dim=400, min_track=2)
    assert r["cameras"] == 3 and r["points"] == 2
    job = tmp / "job"
    cams_json = json.loads((job / "sparse" / "cameras.json").read_text("utf-8"))["cameras"]
    # 200x150 放进 400x300 画布：等比放大，无黑边，f 也乘同一比例
    assert cams_json[0]["K"][0][0] == pytest.approx(800.0, rel=1e-3)
    sp = np.load(job / "sparse" / "sparse.npz", allow_pickle=False)
    assert sp["points"].shape == (2, 3) and len(sp["obs_pid"]) == 5
    assert (job / "stage1_ingest.json").exists()

    # 反向导出再解析：相机数、点、观测条数都要对得上
    dump = importers.bundler_dump(job, tmp / "round.out")
    back = importers.parse_bundle(dump)
    assert len(back["cameras"]) == 3
    assert np.allclose(back["cameras"][1]["t"], [0.4, 0.0, 0.0], atol=1e-6)
    assert len(back["views"]) == 2 and sorted(len(v) for v in back["views"]) == [2, 3]
