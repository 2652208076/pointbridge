"""点融合（重三角化）的单测：把两份"同名不同位置"的副本放回同一句话。"""
import numpy as np

from pointbridge import fusion


def _scene(n_frames=6, n_points=160, seed=11):
    rng = np.random.default_rng(seed)
    K = np.array([[600.0, 0, 320.0], [0.0, 600.0, 240.0], [0, 0, 1]])
    P = np.stack([rng.uniform(-1.2, 1.2, n_points), rng.uniform(-1.0, 1.0, n_points),
                  rng.uniform(2.0, 5.0, n_points)], 1)
    cams, OP, OF, XY = [], [], [], []
    for i in range(n_frames):
        c = np.array([0.35 * np.cos(i / n_frames * 2 * np.pi),
                      0.35 * np.sin(i / n_frames * 2 * np.pi), 0.0])
        z = -c / (np.linalg.norm(c) + 1e-9)
        x = np.cross(np.array([0.0, 0, 1.0]), z)
        x /= np.linalg.norm(x) + 1e-9
        y = np.cross(z, x)
        R = np.stack([x, y, z])
        t = -R @ c
        Xc = P @ R.T + t
        uv = np.stack([K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2],
                       K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]], 1)
        cams.append({"frame": i, "R": R.tolist(), "t": t.tolist(),
                     "center": (-R.T @ t).tolist()})
        OP.append(np.arange(n_points))
        OF.append(np.full(n_points, i))
        XY.append(uv)
    return cams, P, np.concatenate(OP), np.concatenate(OF).astype(np.int64), np.vstack(XY), K


def _obs_median(P, cams, OP, OF, XY, K):
    return fusion._obs_median(P, fusion._projection_matrices(cams, K),
                              np.searchsorted(np.array([c["frame"] for c in cams]), OF),
                              P, OP, XY)[0]


def test_exact_scene_is_unchanged():
    cams, P, OP, OF, XY, K = _scene()
    P2, st = fusion.refit_points(P, OP, OF, XY, cams, K)
    assert st["obs_median_before_px"] < 0.05
    assert np.allclose(P2, P, atol=1e-6)


def test_pulls_split_copies_back_together():
    """模拟合并：点被挪 2 cm，观测仍是原来的像素——重三角化应该把它拉回来。"""
    cams, P, OP, OF, XY, K = _scene()
    shifted = P + np.array([0.02, -0.015, 0.01])
    before = _obs_median(shifted, cams, OP, OF, XY, K)
    assert before > 2.0
    P2, st = fusion.refit_points(shifted, OP, OF, XY, cams, K)
    after = st["obs_median_after_px"]
    assert after < before / 5.0, (before, after)
    # 极少数点（纯平移 + 窄基线）会落在位移上限之外，按设计原样保留
    per_point = np.abs(P2 - P).max(1)
    assert np.mean(per_point < 0.01) >= 0.9, per_point.max()
    assert st["moved"] >= int(0.9 * len(P))
    assert st["rejected_over_move"] <= int(0.1 * len(P))


def test_displacement_is_capped():
    """窄基线会让点沿视线滑出去：超过上限的候选必须原样保留。"""
    cams, P, OP, OF, XY, K = _scene()
    shifted = P + np.array([0.5, 0.0, 0.0])       # 远超上限的错位
    P2, st = fusion.refit_points(shifted, OP, OF, XY, cams, K,
                                 max_move_frac=0.0, max_move_abs=0.02)
    moves = np.linalg.norm(P2 - shifted, axis=1)
    assert moves.max() <= 0.02 + 1e-9, moves.max()
    assert st["rejected_over_move"] > 0, st


def test_single_view_points_are_left_alone():
    cams, P, OP, OF, XY, K = _scene(n_frames=4)
    # 人为把第 0 个点的观测删到只剩一条
    keep = (OP != 0) | (OF == 0)
    keep &= np.arange(len(OP)) != len(OP) - 1              # 再删掉一条 0 号点的观测
    P_shift = P.copy()
    P_shift[0] += np.array([0.05, 0.05, 0.05])
    P2, st = fusion.refit_points(P_shift, OP[keep], OF[keep], XY[keep], cams, K)
    assert np.allclose(P2[0], P_shift[0]), "单视图的点没有约束，必须原样保留"
    for i in range(1, len(P)):
        assert np.allclose(P2[i], P[i], atol=1e-6)
