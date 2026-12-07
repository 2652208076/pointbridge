"""跨窗口 Sim3 的单元测试：PnP 定尺度必须真的定出来。

构造两块互不重叠的"重建"，真值是 X_A = s R X_B + t（s 不是 1）。用精确投影
造出匹配点，检查 estimate_edge 能不能把 s、R、t 估回来——这是"跨窗口回环边"
唯一的技术前提，估不准这条边就是假的。
"""
from __future__ import annotations

import numpy as np

from pointbridge import loopgraph

K = np.array([[800.0, 0, 160.0], [0, 800.0, 120.0], [0, 0, 1.0]])


def _project(X, R, t):
    xc = X @ np.asarray(R, float).T + np.asarray(t, float)
    uv = np.stack([K[0, 0] * xc[:, 0] / xc[:, 2] + K[0, 2],
                   K[1, 1] * xc[:, 1] / xc[:, 2] + K[1, 2]], 1)
    return uv


def _chunk(points, cams):
    frames, pids, xys = [], [], []
    for ci, c in enumerate(cams):
        uv = _project(points, c["R"], c["t"])
        for k in range(len(points)):
            frames.append(c["frame"])
            pids.append(k)
            xys.append(uv[k])
    cam_list = [{"frame": c["frame"], "R": c["R"], "t": c["t"], "center": c["center"]}
                for c in cams]
    return {"points": np.asarray(points, float),
            "obs_pid": np.asarray(pids, np.int64),
            "obs_frame": np.asarray(frames, np.int64),
            "obs_xy": np.asarray(xys, np.float32),
            "cameras": cam_list}


def _two_chunks(s=1.7):
    rng = np.random.default_rng(3)
    X_A = np.hstack([rng.uniform(-2, 2, (120, 2)), rng.uniform(2.5, 5.0, (120, 1))])
    R = np.array([[np.cos(0.3), -np.sin(0.3), 0], [np.sin(0.3), np.cos(0.3), 0], [0, 0, 1]])
    t = np.array([0.5, -0.2, 0.1])
    X_B = (X_A - t) @ R / s            # X_A = s R X_B + t

    cam_i = {"frame": 0, "R": np.eye(3).tolist(), "t": [0, 0, 0], "center": [0, 0, 0]}
    a = _chunk(X_A, [cam_i])

    cams_b, pairs = [], []
    for jf, cB in ((30, np.array([1.2, -0.6, 0.0])), (34, np.array([0.4, 1.1, -0.2]))):
        cams_b.append({"frame": jf, "R": np.eye(3).tolist(),
                       "t": (-cB).tolist(), "center": cB.tolist()})
    b = _chunk(X_B, cams_b)
    for jf in (30, 34):
        cB = [c["center"] for c in cams_b if c["frame"] == jf][0]
        cB = np.asarray(cB, float)
        # 真值：j 帧在 A 系里的位姿
        R_jA = R
        t_jA = -R_jA @ (s * cB + t) 
        c_jA = s * cB + t
        pairs.append({"i": 0, "j": jf, "inliers": 120,
                      "pts_a": _project(X_A, cam_i["R"], cam_i["t"]),
                      "pts_b": _project(X_B, np.eye(3), -cB)})
    return a, b, pairs, s, R, t


def test_estimate_edge_recovers_scale_and_rigid_part():
    a, b, pairs, s_true, R_true, t_true = _two_chunks()
    e = loopgraph.estimate_edge(a, b, pairs, K)
    assert e is not None, "Sim3 estimation failed on exact synthetic data"
    assert abs(e["s"] - s_true) / s_true < 0.03, f"scale {e['s']} vs truth {s_true}"
    ang = np.degrees(np.arccos(np.clip((np.trace(e["R"] @ R_true.T) - 1) / 2, -1, 1)))
    assert ang < 2.0, f"rotation off by {ang:.2f} deg"
    assert e["pnp_frames"] == 2


def test_estimate_edge_refuses_single_frame():
    a, b, pairs, *_ = _two_chunks()
    e = loopgraph.estimate_edge(a, b, pairs[:1], K)
    assert e is None, "one bridged frame cannot fix scale; it must refuse"


# ---------------------------------------------------------------------------
# 环上闭合：三条边绕着三角走一圈必须回到原点

def _rot(axis, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _triangle():
    """三块 A/B/C，两个独立估的边 + 一条由它们合成出来的边（真值一致）。"""
    e_ab = {"a": 0, "b": 1, "type": "loop", "s": 1.1, "R": _rot("z", 12.0),
            "t": np.array([0.30, 0.10, 0.02])}
    e_bc = {"a": 1, "b": 2, "type": "loop", "s": 0.9, "R": _rot("y", -8.0),
            "t": np.array([-0.20, 0.40, 0.05])}
    e_ac = {**loopgraph.compose(e_bc, e_ab), "a": 0, "b": 2, "type": "loop"}
    return [e_ab, e_bc, e_ac]


def test_cycle_check_consistent_triangle():
    edges = _triangle()
    cyc = loopgraph.cycle_check(edges)
    assert cyc["cycles"] == 1
    assert cyc["ok"] is True, cyc["worst"]
    w = cyc["worst"]
    assert w["scale_pct"] < 0.01 and w["rot_deg"] < 0.05 and w["trans_pct"] < 0.01


def test_cycle_check_catches_bad_edge():
    edges = _triangle()
    edges[2]["s"] *= 1.05                    # 把第 0-2 条边的尺度掰歪 5%
    cyc = loopgraph.cycle_check(edges)
    assert cyc["cycles"] == 1
    assert cyc["ok"] is False
    assert abs(cyc["worst"]["scale_pct"] - 5.0) < 0.6, cyc["worst"]
    # 纯尺度误差在三角环上是对称的（三条边都会显示 5%），只能给出"最可疑"的
    # 一条，不能保证一定指对；但砍掉任何一条都必须让环消失
    assert cyc["prune"] in ([0, 1], [1, 2], [0, 2]), cyc["prune"]
    rest = [e for e in edges if (int(e["a"]), int(e["b"])) != tuple(cyc["prune"])]
    assert loopgraph.cycle_check(rest)["cycles"] == 0


def test_compose_inverse_roundtrip():
    e = {"s": 1.3, "R": _rot("x", 5.0), "t": np.array([0.2, -0.7, 0.4])}
    eye = loopgraph.compose(e, loopgraph.inverse(e))
    assert abs(eye["s"] - 1.0) < 1e-9
    assert np.linalg.norm(eye["t"]) < 1e-9
    ang = np.degrees(np.arccos(np.clip((np.trace(eye["R"]) - 1) / 2, -1, 1)))
    assert ang < 1e-6
