"""字段约定最容易出错的地方，用最小合成数据钉住。"""
import numpy as np

from pointbridge import calibrate, clean


def _cams(n=6, r=3.0):
    out = []
    for i in range(n):
        a = 2 * np.pi * i / n
        C = np.array([r * np.cos(a), r * np.sin(a), 1.4])
        R = np.eye(3)
        out.append({"frame": i, "file": f"f{i}.jpg", "R": R.tolist(),
                    "t": (-R @ C).tolist(), "center": C.tolist(), "n_points": 100})
    return out


def test_reference_distance_sets_metric_scale():
    # 场景单位：立方体边长 4 单位；真值 2 米 -> 每单位 0.5 米
    P = np.random.default_rng(1).uniform([-2, -2, 0], [2, 2, 2], (400, 3))
    cams = _cams()
    r = calibrate.calibrate(P, cams, up_axis="z", refine_ground=False,
                            ref_distance=2.0, ref_points=[0, 0, 0, 4, 0, 0])
    sc = r["report"]["scale"]
    assert sc["source"] == "reference-distance"
    assert abs(sc["factor"] - 0.5) < 1e-3


def test_clean_drops_ghosts_and_stray_points():
    rng = np.random.default_rng(2)
    body = rng.uniform([-3, -3, 0], [3, 3, 2.4], (2000, 3))
    ghosts = np.array([[0, 0, 20.0], [0.1, 0.1, 21.0], [-0.2, 0, 19.4]])   # 相机背后很远
    stray = np.array([[30.0, 30.0, 30.0]])                                  # 孤立点
    P = np.vstack([body, ghosts, stray])
    C = np.full((len(P), 3), 128, np.uint8)
    E = np.full(len(P), 0.4)
    T = np.full(len(P), 3, np.int32)
    OP = np.repeat(np.arange(len(P)), 3).astype(np.int32)
    OF = np.tile(np.array([0, 1, 2], np.int32), len(P))
    cams = _cams()

    P2, C2, E2, T2, OP2, OF2, diag = clean.clean(P, C, E, T, OP, OF, cams)
    assert diag["far"] >= 3, "远端的鬼点必须被判掉"
    assert len(P2) < len(P)
    assert OP2.max() < len(P2)
    # 观测重映射后仍然自洽：每个点至少 1 次观测
    assert T2.sum() == len(OP2)
    assert np.all(T2[OP2] > 0)
