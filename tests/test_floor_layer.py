"""地面可观测性：真地板会被判成"可测"，墙脚的底部投影不会被当成地板。"""
import numpy as np

from pointbridge.calibrate import floor_layer

CAM_H = 1.45


def _floor_cloud(noise=0.01, n=40):
    xs = np.linspace(-2.5, 2.5, n)
    X, Y = np.meshgrid(xs, xs)
    z = np.random.default_rng(0).normal(0, noise, X.size)
    P = np.stack([X.ravel(), Y.ravel(), z], 1)
    mask = np.abs(P[:, 2]) < 0.07
    return P, mask


def test_real_floor_is_observable():
    P, mask = _floor_cloud()
    ly = floor_layer(P, mask, CAM_H)
    assert ly["observable"] is True
    assert ly["core_frac"] > 0.9
    assert ly["coverage"] > 0.5


def test_structure_bottom_only_is_not_a_floor():
    """地板一个点都没有：只有墙脚/桌腿底部，高度随密度往上爬。"""
    rng = np.random.default_rng(1)
    n = 4000
    z = 0.06 + 0.55 * rng.random(n) ** 0.5      # 越往上越密
    xy = rng.normal(0, 1.6, (n, 2))
    P = np.stack([xy[:, 0], xy[:, 1], z], 1)
    mask = P[:, 2] < 0.13
    ly = floor_layer(P, mask, CAM_H)
    assert ly["observable"] is False
    assert ly["core_frac"] < 0.40


def test_noisy_floor_still_counts_as_floor():
    """地板点有 4 cm 级别的深度噪声，仍然是"有层的地板"，不能被误判成墙脚。"""
    P, mask = _floor_cloud(noise=0.04)
    ly = floor_layer(P, mask, CAM_H)
    assert ly["observable"] is True
