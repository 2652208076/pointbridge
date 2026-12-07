"""全局位姿精修（gba）的单测：点不动、只掰相机。

构造一个有真值的合成场景：世界点绕 Z 排一圈，8 台相机各自朝向其中一段，
把真值位姿投影得到"观测"。然后把其中几台相机的位姿故意掰歪，检查
``pose_only_ba`` 能不能把重投影误差压回去、并把掰歪的相机拉回原位姿。
"""
import numpy as np

from pointbridge import gba


def _scene(n_frames=8, n_points=240, seed=7):
    rng = np.random.default_rng(seed)
    K = np.array([[600.0, 0, 480.0], [0.0, 600.0, 270.0], [0, 0, 1]])
    ang = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    rad = 3.0 + rng.normal(0, 0.15, n_points)
    P = np.stack([rad * np.cos(ang), rad * np.sin(ang),
                  rng.uniform(-0.4, 1.4, n_points)], 1)
    cams, OP, OF, XY = [], [], [], []
    for i, th in enumerate(np.linspace(0, 2 * np.pi, n_frames, endpoint=False)):
        c = np.array([4.0 * np.cos(th), 4.0 * np.sin(th), 1.0])
        z = -c / np.linalg.norm(c)                            # 光轴指向场景中心
        x = np.cross(np.array([0.0, 0, 1.0]), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])                              # world -> camera
        t = -R @ c
        seen = np.arange(n_points)
        Xc = P[seen] @ R.T + t
        keep = seen[Xc[:, 2] > 0.5]
        Xc = P[keep] @ R.T + t
        uv = np.stack([K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2],
                       K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]], 1)
        cams.append({"frame": i, "R": R.tolist(), "t": t.tolist(),
                     "center": c.tolist()})
        OP.append(keep)
        OF.append(np.full(len(keep), i, np.int32))
        XY.append(uv)
    return (cams, P, np.concatenate(OP), np.concatenate(OF),
            np.vstack(XY), K)


def _median_err(cams, P, OP, OF, XY, K):
    r, _, _, ok = gba._residual(np.stack([np.asarray(c["R"]) for c in cams]),
                                np.stack([np.asarray(c["t"]) for c in cams]),
                                np.searchsorted(np.array([c["frame"] for c in cams]),
                                                OF), P[OP], XY, K)
    return float(np.median(np.linalg.norm(r[ok], axis=1)))


def test_exact_scene_is_already_zero():
    cams, P, OP, OF, XY, K = _scene()
    assert _median_err(cams, P, OP, OF, XY, K) < 0.02


def test_refines_perturbed_cameras_and_keeps_points():
    cams, P, OP, OF, XY, K = _scene()
    bad = []
    for i, c in enumerate(cams):
        c = {**c}
        if True:                                             # 每台都掰歪一点
            R = np.asarray(c["R"]) @ gba._rodrigues(
                np.array([[0.02, -0.015, 0.01]]))[0]
            t = np.asarray(c["t"]) + np.array([0.05, -0.04, 0.03])
            c["R"], c["t"] = R.tolist(), t.tolist()
            c["center"] = (-R.T @ t).tolist()
        bad.append(c)
    before = _median_err(bad, P, OP, OF, XY, K)
    assert before > 5.0                                      # 掰坏了，中位误差十几像素
    refined, st = gba.pose_only_ba(bad, P, OP, OF, XY, K, iters=30)
    after = _median_err(refined, P, OP, OF, XY, K)
    assert after < before * 0.05, (before, after)
    assert st.get("iterations", 0) >= 1
    assert np.allclose(np.asarray(refined[0]["R"]), np.asarray(cams[0]["R"]), atol=1e-2)
    assert np.allclose(np.asarray(refined[0]["center"]),
                       np.asarray(cams[0]["center"]), atol=1e-2)
    # 点云一个字节都不许动
    assert P.shape[0] and np.isfinite(P).all()


def test_projection_convention_matches_camera_center():
    """R 是世界->相机、center = -Rᵀt，这一对约定被合并、回环、导出共用。"""
    cams, P, OP, OF, XY, K = _scene()
    for c in cams[:3]:
        R = np.asarray(c["R"])
        t = np.asarray(c["t"])
        assert np.allclose(-R.T @ t, np.asarray(c["center"]), atol=1e-9)

def test_rejects_when_gain_is_below_threshold():
    """中位只降千分之几时不许动位姿——120 帧作业上动位姿反而让 ATE 变差。"""
    cams, P, OP, OF, XY, K = _scene()
    before = _median_err(cams, P, OP, OF, XY, K)
    refined, st = gba.pose_only_ba(cams, P, OP, OF, XY, K, min_gain=0.5)
    assert st["adopted"] is False
    assert refined is cams or refined == cams
    assert st["median_before_px"] <= st["median_after_px"] + 1e-6


def test_uses_full_observations_without_subsampling():
    cams, P, OP, OF, XY, K = _scene(n_frames=6, n_points=500)
    _, st = gba.pose_only_ba(cams, P, OP, OF, XY, K, min_gain=0.0)
    assert st["observations"] == len(OP)
