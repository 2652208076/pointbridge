"""Core geometry: similarity fitting, orientation, filters, calibration honesty."""
import numpy as np

from pointbridge.calibrate import calibrate
from pointbridge.cloud import parallax_filter, ransac_plane
from pointbridge.util import simplify_polygon, umeyama
from pointbridge.world import oriented_extent


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(3)
    src = rng.normal(size=(40, 3))
    R0 = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    if np.linalg.det(R0) < 0:
        R0[:, 0] *= -1
    dst = 0.42 * (R0 @ src.T).T + np.array([2.0, -1.0, 0.5])
    s, R, t, aligned = umeyama(src, dst)
    assert abs(s - 0.42) < 1e-6
    assert np.linalg.norm(aligned - dst) < 1e-6


def test_umeyama_rigid_mode_ignores_scale():
    src = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    dst = 3.0 * src
    s, _, _, aligned = umeyama(src, dst, with_scale=False)
    assert s == 1.0
    assert not np.allclose(aligned, dst)


def test_oriented_extent_undoes_yaw():
    # a 9x9 square rotated by 30 degrees still measures 9x9 in its own frame
    grid = np.array([[x, y, 0.0] for x in np.linspace(0, 9, 30) for y in np.linspace(0, 9, 30)])
    a = np.radians(30.0)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    pts = (R @ grid.T).T
    ext = oriented_extent(pts)
    assert abs(ext[0] - 9.0) < 0.15 and abs(ext[1] - 9.0) < 0.15


def test_parallax_filter_drops_single_ray_points():
    # two cameras 2 m apart, two points: one seen from both with real baseline,
    # one whose second observation is from almost the same spot
    centers = {0: np.array([0.0, 0.0, 0.0]), 1: np.array([2.0, 0.0, 0.0]),
               2: np.array([0.01, 0.0, 0.0])}
    P = np.array([[0.0, 5.0, 0.0], [0.0, 5.0, 0.0]])
    obs_pid = np.array([0, 0, 1, 1])
    obs_frame = np.array([0, 1, 0, 2])
    keep = parallax_filter(P, obs_pid, obs_frame, centers, min_deg=1.0)
    assert keep.tolist() == [True, False]


def test_ransac_plane_finds_floor():
    rng = np.random.default_rng(1)
    xy = rng.uniform(-3, 3, size=(200, 2))
    P = np.c_[xy, np.zeros(200)]
    P[:, 2] += rng.normal(scale=0.005, size=200)
    P = np.vstack([P, rng.uniform(-3, 3, size=(20, 3))])
    n, d, mask = ransac_plane(P, 0.05, iters=200, seed=2)
    assert n is not None
    assert abs(abs(n[2]) - 1.0) < 0.02
    assert int(mask.sum()) >= 190


def test_calibration_refuses_metric_without_floor():
    """A guessed floor must not be turned into a metric scale."""
    rng = np.random.default_rng(5)
    pts = rng.uniform(-2, 2, size=(400, 3))
    cams = []
    for i in range(6):
        c = np.array([i * 0.4 - 1.0, 0.0, 1.45])
        R = np.eye(3)
        cams.append({"frame": i, "R": R.tolist(), "t": (-R @ c).tolist(),
                     "center": c.tolist()})
    out = calibrate(pts, cams, cam_height=1.45)
    assert out["report"]["scale"]["source"] == "uncalibrated"
    assert out["report"]["frame"]["units"] == "scene-unit"


def test_simplify_polygon_keeps_closed_ring():
    square = np.array([[0, 0], [0, 4], [0, 4.001], [4, 4], [4, 0], [0, 0]], float)
    out = simplify_polygon(square, tol=0.01)
    assert len(out) >= 3
    assert np.allclose(out[0], out[-1])
