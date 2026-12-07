"""回环检测的单元测试：候选筛选、几何验证、闭合残差。

三件事分别对应三个环节，任何一环放水都会让"闭得上"变成一句口号：
- 候选：时间邻域要排除，重复出现的视角要认出来，稳定重叠不能冒充回环；
- 验证：真实重叠的图像对要过，无关图像要被拒；
- 残差：位姿自洽时极线距离接近零，位姿歪了必须显著变大。
"""
from __future__ import annotations

import numpy as np
import pytest

from pointbridge import loop, synthetic


def _unit_rows(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(n, loop.THUMB[0] * loop.THUMB[1]))
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    return m


def test_candidates_respect_time_gap_and_find_repeats():
    base = _unit_rows(30, 3)
    sig = np.vstack([base, base[:10]])          # 帧 30..39 与帧 0..9 完全同一视角
    pairs = {(c["i"], c["j"]) for c in loop.find_candidates(sig, min_gap=8, topk=3,
                                                            min_sim=0.45)}
    assert (0, 30) in pairs, "identical revisited view must be a candidate"
    assert all(abs(i - j) >= 8 for i, j in pairs), "temporal neighbours are not loops"


def test_candidates_reject_stable_overlap():
    """连续视角下相隔 8 帧的相似度是自然衰减的，不能被当成回环。

    构造：描述子沿一条平滑流形缓步前进（每帧 0.1 rad），再把流形上的前 10 帧
    「重拍」一次放到 30..39 —— 只有这种真正的重现才该被认出来。
    """
    n = 40
    theta = 0.1 * np.arange(n)
    sig = np.stack([np.cos(theta), np.sin(theta), np.zeros(n)], 1)
    sig[30:40] = sig[0:10]                      # 第 30 帧起与开头完全重合
    pairs = loop.find_candidates(sig, min_gap=8, topk=3, min_sim=0.30, sim_tol=0.05)
    assert (0, 30) in {(p["i"], p["j"]) for p in pairs}, "planted revisit was missed"
    assert not [p for p in pairs if 8 <= p["j"] - p["i"] < 25], \
        f"slow drift misread as revisit: {[(p['i'], p['j'], p['sim']) for p in pairs]}"


def _texture_views(tmp_path, n: int = 6):
    """同一张纹理的不同平移视角：真实重叠，应通过几何验证。"""
    tex = synthetic.make_texture(11, 512)
    import cv2

    path = tmp_path
    path.mkdir(exist_ok=True)
    files = []
    for k in range(n):
        M = np.float32([[1, 0, -18 * k], [0, 1, -12 * k]])
        img = cv2.warpAffine(tex, M, (420, 320), borderMode=cv2.BORDER_WRAP)
        f = path / f"v{k}.png"
        cv2.imwrite(str(f), img)
        files.append(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
    return files


def test_verify_pair_accepts_overlap_rejects_stranger(tmp_path):
    views = _texture_views(tmp_path)
    v = loop.verify_pair(views[0], views[2])
    assert v["ok"] and v["inliers"] >= 18, f"overlapping views rejected: {v}"
    rng = np.random.default_rng(9)
    noise_a = rng.integers(0, 256, (320, 420), dtype=np.uint8)
    noise_b = rng.integers(0, 256, (320, 420), dtype=np.uint8)
    v2 = loop.verify_pair(noise_a, noise_b)
    assert not v2["ok"], f"unrelated images passed verification: {v2}"


def _cam(R, t):
    R = np.asarray(R, float)
    t = np.asarray(t, float)
    return {"frame": 0, "R": R.tolist(), "t": t.tolist(),
            "center": (-R.T @ t).tolist()}


def test_closure_stats_zero_when_poses_agree():
    K = np.array([[800.0, 0, 160], [0, 800.0, 120], [0, 0, 1]])
    rng = np.random.default_rng(4)
    X = np.hstack([rng.uniform(-1, 1, (60, 2)), np.full((60, 1), 4.0)])
    cam_a, cam_b = _cam(np.eye(3), [0, 0, 0]), _cam(np.eye(3), [-0.4, 0.1, 0])
    uv = []
    for c in (cam_a, cam_b):
        R, t = np.asarray(c["R"]), np.asarray(c["t"])
        xc = X @ R.T + t
        uv.append(np.stack([K[0, 0] * xc[:, 0] / xc[:, 2] + K[0, 2],
                            K[1, 1] * xc[:, 1] / xc[:, 2] + K[1, 2]], 1))
    cam_a["frame"], cam_b["frame"] = 0, 1
    pairs = [{"i": 0, "j": 1, "inliers": 60, "pts_a": uv[0], "pts_b": uv[1]}]
    st = loop.closure_stats([cam_a, cam_b], pairs, K)
    assert st["median_px"] is not None and st["median_px"] < 1.0, st


def test_closure_stats_grows_when_pose_drifts():
    K = np.array([[800.0, 0, 160], [0, 800.0, 120], [0, 0, 1]])
    rng = np.random.default_rng(4)
    X = np.hstack([rng.uniform(-1, 1, (60, 2)), np.full((60, 1), 4.0)])
    cam_a, cam_b = _cam(np.eye(3), [0, 0, 0]), _cam(np.eye(3), [-0.4, 0.1, 0])
    cam_a["frame"], cam_b["frame"] = 0, 1
    uv = []
    for c in (cam_a, cam_b):
        R, t = np.asarray(c["R"]), np.asarray(c["t"])
        xc = X @ R.T + t
        uv.append(np.stack([K[0, 0] * xc[:, 0] / xc[:, 2] + K[0, 2],
                            K[1, 1] * xc[:, 1] / xc[:, 2] + K[1, 2]], 1))
    # 图像观测不动，位姿绕 z 轴歪 8 度：极线必须对不上
    ang = np.radians(8.0)
    Rz = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    cam_b["R"] = (np.asarray(cam_b["R"]) @ Rz).tolist()
    pairs = [{"i": 0, "j": 1, "inliers": 60, "pts_a": uv[0], "pts_b": uv[1]}]
    st = loop.closure_stats([cam_a, cam_b], pairs, K)
    assert st["median_px"] is not None and st["median_px"] > 5.0, st
