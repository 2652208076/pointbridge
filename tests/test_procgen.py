"""Tests for the template explainer page generator."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from pointbridge import procgen


def test_template_exists_and_has_placeholder():
    html = procgen.load_template("notre-dame")
    assert "__DATA__" in html
    assert "const DATA = __DATA__;" in html
    assert len(html) > 20_000


def test_unknown_template():
    with pytest.raises(ValueError):
        procgen.load_template("nope")


def test_align_points_centres_and_grounds():
    pts = np.array([[100.0, 50.0, 7.0], [102.0, 52.0, 8.0], [98.0, 48.0, 6.0]])
    q = procgen.align_points(pts, width_ref=4.0)
    assert abs(float(np.median(q[:, 0]))) < 1e-9
    assert float(np.percentile(q[:, 1], 0.5)) < 1e-6
    assert abs(float(np.median(q[:, 2]))) < 1e-9


def test_build_embeds_points(tmp_path):
    job = tmp_path / "job"
    (job / "sparse").mkdir(parents=True)
    pts = np.array([[0.0, 0.0, 0.0], [43.5, 20.0, -2.0], [1.0, 1.0, 3.0]])
    cols = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], dtype=np.uint8)
    np.savez(job / "sparse" / "sparse.npz", points=pts, colors=cols)

    out = tmp_path / "page.html"
    r = procgen.build(out, job=job, title="测试页")
    assert r["ok"] and r["points"] == 3
    html = out.read_text(encoding="utf-8")
    assert "__DATA__" not in html
    m = re.search(r"const DATA = (\{.*?\});", html, re.S)
    data = json.loads(m.group(1))
    assert len(data["points"]) == 3
    assert data["points"][0][3:] == [10, 20, 30]
    assert "测试页" in html


def test_build_without_job(tmp_path):
    out = tmp_path / "blank.html"
    r = procgen.build(out)
    assert r["points"] == 0
    assert out.stat().st_size > 20_000
