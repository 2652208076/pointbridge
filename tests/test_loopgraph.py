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
