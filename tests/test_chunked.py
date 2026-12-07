"""分块对齐的纯数学验证：给定真值相似变换，合并结果必须还原世界坐标。

不需要跑 SfM，也不依赖 COLMAP —— 直接构造两块的相机/点云，检验
"朝向解旋转 + 基线比解尺度 + 质心解平移"这套解算和索引重映射。
"""
import numpy as np

from pointbridge import chunked


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def _world_scene(n_frames=18, n_points=300, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.stack([np.array([3.9 * np.cos(a), 3.9 * np.sin(a), 1.4])
                        for a in np.linspace(0, 2.2, n_frames)])
    world_to_cam = []
    for C in centers:
        R = _rot("z", 20) @ _rot("x", 90)          # 大致朝向中心
        t = -R @ C
        world_to_cam.append((R, t))
    points = rng.uniform([0, 0, 0], [9, 9, 3], (n_points, 3))
    return centers, world_to_cam, points


def test_two_chunks_recover_world_frame():
    centers, world_to_cam, points = _world_scene()
    n = len(centers)

    # 第 2 块以一个已知相似变换表达：p_world = s * (Rb p_b) + tb
    s_b = 1.73
    Rb = _rot("x", 33) @ _rot("z", -71)
    tb = np.array([1.2, -0.7, 0.4])

    def pack(cam_list, ids, P, name_prefix):
        cams, obs_p, obs_f = [], [], []
        for k, fid in enumerate(ids):
            R, t = world_to_cam[fid]
            cams.append({"frame": k, "file": f"{name_prefix}{fid:04d}.jpg", "t": float(fid),
                         "R": R.tolist(), "t": t.tolist(),
                         "center": (-R.T @ t).tolist(), "n_points": int(len(P))})
        for pid in range(len(P)):
            obs_p.extend([pid, pid])
            obs_f.extend([0, 1])
        return {"points": np.asarray(P, float), "colors": np.zeros((len(P), 3), np.uint8),
                "errors": np.zeros(len(P)), "track_len": np.full(len(P), 2, np.int32),
                "cameras": cams, "K": np.eye(3), "stats": {"median": 0.5, "registered": len(ids),
                                                          "frames": len(ids), "points": len(P)},
                "obs_pid": np.asarray(obs_p, np.int32), "obs_frame": np.asarray(obs_f, np.int32)}

    ids_a = list(range(0, 14))
    ids_b = list(range(6, n))
    # 块 A：世界坐标原样
    out_a = pack(None, ids_a, points[:150], "a")
    # 块 B：转到自己的坐标
    P_b = ((points[150:] - tb) @ Rb) / s_b
    cams_b = []
    for k, fid in enumerate(ids_b):
        R_w, t_w = world_to_cam[fid]
        # 相机朝向：R_b_cam = R_world @ Rb^T；中心：C_b = Rb^T (C_w - tb)/s
        C_b = (Rb.T @ (centers[fid] - tb)) / s_b
        R_b = R_w @ Rb
        t_bvec = -R_b @ C_b
        cams_b.append({"frame": k, "file": f"b{fid:04d}.jpg", "t": float(fid),
                       "R": R_b.tolist(), "t": t_bvec.tolist(),
                       "center": C_b.tolist(), "n_points": int(len(P_b))})
    out_b = {"points": P_b, "colors": np.zeros((len(P_b), 3), np.uint8),
             "errors": np.zeros(len(P_b)), "track_len": np.full(len(P_b), 2, np.int32),
             "cameras": cams_b, "K": np.eye(3),
             "stats": {"median": 0.5, "registered": len(ids_b), "frames": len(ids_b),
                       "points": len(P_b)},
             "obs_pid": np.repeat(np.arange(len(P_b)), 2).astype(np.int32),
             "obs_frame": np.tile(np.array([0, 1], np.int32), len(P_b))}

    outs = {0: out_a, 1: out_b}
    calls = {"k": 0}

    def engine_fn(sub_frames, frames_dir, K, **kw):
        idx = calls["k"]
        calls["k"] += 1
        out = outs[idx]
        return out

    frames = [{"id": i, "file": f"f{i:04d}.jpg", "t": float(i), "width": 960, "height": 540}
              for i in range(n)]
    # 两块的帧窗口：A 覆盖 0..13，B 覆盖 10..n-1，用真实文件名的映射
    merged = chunked.reconstruct(frames, None, np.eye(3), chunk=14, overlap=8,
                                 engine_fn=engine_fn, merge_voxel_frac=0.0)

    cams_by_frame = {c["frame"]: c for c in merged["cameras"]}
    errs = []
    for fid in range(n):
        got = np.asarray(cams_by_frame[fid]["center"], float)
        errs.append(np.linalg.norm(got - centers[fid]))
    max_err = float(np.max(errs))
    # 第 2 块的点也要落到世界坐标上
    assert max_err < 2e-3, f"camera centres drifted by {max_err:.4f}"
    assert merged["stats"]["chunks"] == 2
    assert merged["stats"]["chunks_used"] == 2


def _pack_chunk(ids, points, centers, world_to_cam, sim, prefix):
    """把世界坐标的一个子集塞进某块的局部坐标系：p_world = s * (R p_local) + t。"""
    s, R, t = sim
    P_local = ((np.asarray(points, float) - t) @ R) / s
    cams = []
    for k, fid in enumerate(ids):
        R_w, _ = world_to_cam[fid]
        C_l = ((centers[fid] - t) @ R) / s
        R_l = R_w @ R
        cams.append({"frame": k, "file": f"{prefix}{fid:04d}.jpg", "t": float(fid),
                     "R": R_l.tolist(), "t": (-R_l @ C_l).tolist(),
                     "center": C_l.tolist(), "n_points": int(len(P_local))})
    return {"points": P_local, "colors": np.zeros((len(P_local), 3), np.uint8),
            "errors": np.zeros(len(P_local)), "track_len": np.full(len(P_local), 2, np.int32),
            "cameras": cams, "K": np.eye(3),
            "stats": {"median": 0.5, "registered": len(ids), "frames": len(ids),
                      "points": len(P_local)},
            "obs_pid": np.repeat(np.arange(len(P_local)), 2).astype(np.int32),
            "obs_frame": np.tile(np.array([0, 1], np.int32), len(P_local))}


def test_three_chunks_use_graph_edges():
    """三块、且 0 与 2 不直接相邻但共享 4 帧：必须走图而不是只串链。"""
    centers, world_to_cam, points = _world_scene(n_frames=20, n_points=450, seed=3)
    n = len(centers)
    sims = [
        (1.0, np.eye(3), np.zeros(3)),
        (1.35, _rot("z", 40) @ _rot("x", 12), np.array([0.8, -1.1, 0.3])),
        (0.72, _rot("y", -25) @ _rot("z", 15), np.array([-1.2, 0.6, -0.2])),
    ]
    wins = [[0, 12], [4, 16], [8, 20]]
    outs = []
    for k, (a, b) in enumerate(wins):
        outs.append(_pack_chunk(list(range(a, b)), points[150 * k:150 * (k + 2)],
                                centers, world_to_cam, sims[k], f"c{k}"))
    calls = {"k": 0}

    def engine_fn(sub_frames, frames_dir, K, **kw):
        out = outs[calls["k"]]
        calls["k"] += 1
        return out

    frames = [{"id": i, "file": f"f{i:04d}.jpg", "t": float(i), "width": 960,
               "height": 540} for i in range(n)]
    merged = chunked.reconstruct(frames, None, np.eye(3), chunk=12, overlap=8,
                                 engine_fn=engine_fn, merge_voxel_frac=0.0)

    cams_by_frame = {c["frame"]: c for c in merged["cameras"]}
    max_err = max(np.linalg.norm(np.asarray(cams_by_frame[f]["center"], float) - centers[f])
                  for f in range(n))
    assert max_err < 5e-3, f"graph refinement left {max_err:.4f} of camera drift"
    st = merged["stats"]
    assert st["chunks_used"] == 3
    pairs = {(r["a"], r["b"]) for r in st["chunk_edges"]}
    assert (0, 2) in pairs, "non-adjacent chunks sharing frames must form an edge"
    assert st["max_edge_resid_frac"] < 0.05


def test_chunk_windows_cover_ends():
    for n in (10, 45, 95, 120, 301):
        wins = chunked.chunk_windows(n, 45, 15)
        assert wins[0][0] == 0 and wins[-1][-1] == n - 1
        for a, b in zip(wins, wins[1:]):
            assert set(a) & set(b), "consecutive windows must overlap"

def test_voxel_dedup_keeps_obs_fields_aligned():
    """合并去重时 XY 必须跟 OP/OF 一起过同一组掩码。

    v0.10.0 第一版这里漏了：XY 保持原顺序，而 OP/OF 被剔过两轮，
    全局 BA 于是拿别人的像素坐标做目标函数，报出 276 px 的假误差。
    """
    import numpy as np
    from pointbridge import chunked

    P = np.array([[0.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]], float)
    C = np.zeros((3, 3), np.uint8)
    E = np.array([0.2, 0.5, 0.2])
    T = np.ones(3, np.int32)
    OP = np.array([0, 1, 2, 0, 1], np.int64)
    OF = np.array([0, 0, 0, 1, 1], np.int32)
    XY = np.array([[10, 20], [30, 40], [50, 60], [70, 80], [90, 100]], np.float32)
    expect = {(0, 0): XY[0], (0, 1): XY[3], (1, 0): XY[2]}
    P2, _, _, _, OP2, OF2, XY2 = chunked._voxel_dedup(P, C, E, T, OP, OF, 0.5, XY)
    assert len(OP2) == len(XY2) == len(OF2)
    # 点 0 和点 1 同体素，误差小的点 0 留下来，点 2 独立
    assert P2.shape[0] == 2
    # 留下来的观测只剩点 0 与点 2，像素坐标必须一一对上
    assert set(zip(OP2.tolist(), OF2.tolist())) == set(expect)
    for k in range(len(OP2)):
        assert np.allclose(XY2[k], expect[(int(OP2[k]), int(OF2[k]))])
