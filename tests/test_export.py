"""Artifact writers: PLY header, OBJ/GLB magic, GeoJSON shape, viewer payload."""
import json

import numpy as np

from pointbridge import export, viewer


def _cloud(n=50, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.uniform(-1, 1, size=(n, 3))
    C = rng.integers(0, 255, size=(n, 3), dtype=np.uint8)
    return P, C


def test_ply_is_binary_little_endian(tmp_path):
    P, C = _cloud()
    out = tmp_path / "p.ply"
    export.write_ply(out, P, C)
    data = out.read_bytes()
    assert data[:3] == b"ply"
    head = data[:400].decode("ascii", "ignore")
    assert "binary_little_endian" in head
    assert "element vertex 50" in head


def test_obj_has_vertices_and_faces(tmp_path):
    P, C = _cloud()
    out = tmp_path / "p.obj"
    faces = np.array([[0, 1, 2], [2, 3, 4]])
    export.write_obj(out, P, C, faces=faces)
    body = out.read_text(encoding="utf-8")
    assert body.count("\nv ") >= 50
    assert "f " in body


def test_glb_points_has_magic(tmp_path):
    P, C = _cloud()
    out = tmp_path / "p.glb"
    export.write_glb_points(out, P, C)
    data = out.read_bytes()
    assert data[:4] == b"glTF"
    assert int.from_bytes(data[4:8], "little") == 2      # glTF version
    assert int.from_bytes(data[8:12], "little") == len(data)


def test_geojson_floor_plan_is_feature(tmp_path):
    plan = {"polygon": [[0, 0], [4, 0], [4, 3], [0, 3]], "area": 12.0}
    out = tmp_path / "floor.geojson"
    export.write_geojson(out, plan)
    gj = json.loads(out.read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection"
    assert gj["features"][0]["geometry"]["type"] == "Polygon"
    assert gj["features"][0]["properties"]["area_m2"] == 12.0
    ring = gj["features"][0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1]


def test_viewer_html_is_self_contained(tmp_path):
    P, C = _cloud(40)
    world = {"stats": {"points": 40}, "calibration": {"frame": {"units": "m", "convention": "Z-up"}},
             "layers": {"objects": [], "floor_plan": {"polygon": [[0, 0], [2, 0], [2, 2]]}}}
    cams = [{"frame": i, "center": [0.0, 0.0, 1.45]} for i in range(3)]
    out = tmp_path / "v.html"
    viewer.write_viewer(out, world, P, C, cams, title="t")
    html = out.read_text(encoding="utf-8")
    assert "gl_POINTS" in html or "gl.POINTS" in html
    assert "<script src=" not in html
    assert json.dumps(40) in html
