"""导入外部 SfM 结果（Bundler `.out`）：把别人的相机位姿接进 PointBridge。

PointBridge 原本只吃视频。可"复刻一座建筑"的现实入口不是自己拍，而是公开
照片集 + 已经算好的位姿（例如 Snavely 的 Notre-Dame 715 张，附带 Bundler
bundle.out）。这里把那套 (f, R, t) 读成 PointBridge 的 job：

    frames/              统一画布的图（等比缩放 + 居中黑边，不裁不拉）
    sparse/cameras.json  每帧 R / t / center（world->camera，与 COLMAP 同约定）
    sparse/sparse.npz    点 + 颜色 + 观测 + 每点误差
    stage1_ingest.json   帧表：calibrate 之后所有阶段都靠它

坐标系沿用 Bundler：x_cam = R @ X + t，与 pipeline 的 _project 一致。
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .util import jdump, log


def _is_float(tok: str) -> bool:
    return "." in tok or "e" in tok or "E" in tok


def parse_bundle(path: str | Path) -> dict:
    """读 Bundler bundle.out（v0.3）。

    按 token 流解析，不依赖换行位置。两种观测写法都吃：
      标准 `<cam> <key>`（每观测 2 个数）
      带坐标 `<cam> <key> <x> <y>`（每观测 4 个数，Notre-Dame 数据集就是这种）
    点记录顺序为 `<XYZ> <RGB> <nviews> <obs...>`。
    """
    toks: list[str] = []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        toks.extend(line.split())
    n_cam, n_pt = int(toks[0]), int(toks[1])
    i = 2

    def take(n):
        nonlocal i
        out = toks[i:i + n]
        i += n
        return out

    cams = []
    for _ in range(n_cam):
        f, k1, k2 = (float(v) for v in take(3))
        R = np.array([float(v) for v in take(9)], float).reshape(3, 3)
        t = np.array([float(v) for v in take(3)], float)
        cams.append({"f": f, "k1": k1, "k2": k2, "R": R, "t": t})

    xyz, rgb, views, uvs = [], [], [], []
    with_uv = None
    for _ in range(n_pt):
        xyz.append([float(v) for v in take(3)])
        rgb.append([int(float(v)) for v in take(3)])
        nv = int(float(take(1)[0]))
        if with_uv is None and i + 3 < len(toks):
            with_uv = _is_float(toks[i + 2])           # 第 3 个观测位是 x 坐标？
        if with_uv:
            obs = take(4 * nv)
            views.append([int(float(obs[4 * k])) for k in range(nv)])
            uvs.append([[float(obs[4 * k + 2]), float(obs[4 * k + 3])] for k in range(nv)])
        else:
            obs = take(2 * nv)
            views.append([int(float(obs[2 * k])) for k in range(nv)])
            uvs.append(None)
    return {"cameras": cams,
            "xyz": np.array(xyz, float).reshape(-1, 3),
            "rgb": np.array(rgb, np.uint8).reshape(-1, 3),
            "views": views,
            "uv": uvs if with_uv else None}


def _pick(images: Path, name: str) -> str:
    p = Path(name)
    cand = images / p.with_name(p.stem + ".rd" + p.suffix)
    if cand.exists():
        return str(cand.relative_to(images)).replace("\\", "/")
    return name


def _canvas(ratios: np.ndarray, max_dim: int) -> tuple[int, int]:
    med = float(np.median(ratios))
    w, h = max_dim, max_dim / med
    if h > max_dim:
        h, w = max_dim, max_dim * med
    return int(round(w)), int(round(h))


def _image_names(images_dir: Path, list_file: Path | None, n_cam: int) -> list[str]:
    names: list[str] = []
    if list_file and list_file.exists():
        names = [ln.strip() for ln in list_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(names) < n_cam:
        names = sorted(p.name for p in images_dir.iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    assert len(names) >= n_cam, f"图数 {len(names)} 少于相机数 {n_cam}"
    return names


def import_bundler(bundle: str | Path, images: str | Path, job: str | Path, *,
                   max_dim: int = 900, min_track: int = 3,
                   list_file: str | Path | None = None, jpeg_quality: int = 92) -> dict:
    bundle, images = Path(bundle).expanduser().resolve(), Path(images).expanduser().resolve()
    job = Path(job).expanduser().resolve()
    (job / "frames").mkdir(parents=True, exist_ok=True)
    (job / "sparse").mkdir(parents=True, exist_ok=True)

    pack = parse_bundle(bundle)
    names = _image_names(images, list_file and Path(list_file), len(pack["cameras"]))
    # Flickr 原图带径向畸变，bundle 的 k1/k2 是为畸变校正图估的：
    # 同一目录下的 `.rd.jpg` 优先，否则才退回原图（并在 K 里忽略畸变）
    names = [_pick(images, n) for n in names[:len(pack["cameras"])]]

    sizes, ratios = [], []
    for n in names[:len(pack["cameras"])]:
        im = cv2.imread(str(images / n), cv2.IMREAD_COLOR)
        assert im is not None, f"读不到 {n}"
        sizes.append((im.shape[1], im.shape[0]))
        ratios.append(im.shape[1] / im.shape[0])
    W, H = _canvas(np.array(ratios), max_dim)

    frames, cameras = [], []
    f_px, s_of = [], []
    for k, cam in enumerate(pack["cameras"]):
        im = cv2.imread(str(images / names[k]), cv2.IMREAD_COLOR)
        s = min(W / im.shape[1], H / im.shape[0])          # 等比缩放 + 居中黑边
        nw, nh = int(round(im.shape[1] * s)), int(round(im.shape[0] * s))
        canvas = np.zeros((H, W, 3), np.uint8)
        ox, oy = (W - nw) // 2, (H - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        fname = f"f{k:04d}.jpg"
        cv2.imwrite(str(job / "frames" / fname), canvas, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        # 黑边把主点平移了：每帧的 K 都得单独存，dense 会逐帧用
        fx = cam["f"] * s
        K = np.array([[fx, 0, ox + nw / 2], [0, fx, oy + nh / 2], [0, 0, 1]], float)
        f_px.append(fx)
        s_of.append(s)
        # Bundler 这套数据里相机朝 -z 看（z_cam 全为负）。统一翻 z 轴再交给
        # pinhole：z 变正、像面 x/y 同时反向，正好与文件里的观测坐标同向。
        S = np.diag([1.0, 1.0, -1.0])
        R, t = S @ cam["R"], S @ cam["t"]
        frames.append({"id": k, "file": fname, "source_frame": k, "t": 0.0,
                       "blur": 0.0, "motion": 0.0, "width": W, "height": H})
        cameras.append({"frame": k, "file": fname, "time": 0.0,
                        "R": R.round(8).tolist(), "t": t.round(8).tolist(),
                        "center": (-R.T @ t).round(8).tolist(),
                        "n_points": 0, "K": K.round(3).tolist()})

    K_med = float(np.median(f_px))
    K0 = np.array([[K_med, 0, W / 2], [0, K_med, H / 2], [0, 0, 1]], float)

    views = pack["views"]
    keep = np.array([len(v) >= min_track for v in views], bool)
    P, C = pack["xyz"][keep], pack["rgb"][keep]
    track = np.array([len(v) for v, k in zip(views, keep) if k], np.int32)
    obs_pid, obs_frame = [], []
    pid_new = 0
    for pid, v in enumerate(views):
        if not keep[pid]:
            continue
        for im in v:
            obs_pid.append(pid_new)
            obs_frame.append(int(im))
            cameras[int(im)]["n_points"] += 1
        pid_new += 1
    errors = np.zeros(len(P), np.float32)
    if pack["uv"] is not None:
        # 观测坐标是"原图像素、主点在 (0,0)"：用裸 f 投回去，差值就是真实重投影误差
        new_id = 0
        for pid, v in enumerate(views):
            if not keep[pid]:
                continue
            vals = []
            for cam_id, xy in zip(v, pack["uv"][pid]):
                cc = cameras[int(cam_id)]          # 已翻过 z 轴的那一份
                R2, t2 = np.asarray(cc["R"], float), np.asarray(cc["t"], float)
                Xc = R2 @ P[new_id] + t2
                if Xc[2] <= 1e-9:
                    continue
                f2 = float(np.asarray(cc["K"], float)[0, 0]) / s_of[int(cam_id)]
                u = f2 * Xc[0] / Xc[2]
                vv = f2 * Xc[1] / Xc[2]
                # Bundler 的观测坐标轴向朝相反方向存（x,y 取负），换算回来再比
                vals.append(float(np.hypot(u - xy[0], vv - xy[1])))
            errors[new_id] = float(np.mean(vals)) if vals else 0.0
            new_id += 1
    np.savez_compressed(job / "sparse" / "sparse.npz",
                        points=P, colors=C, errors=errors,
                        track_len=track,
                        obs_pid=np.array(obs_pid, np.int64),
                        obs_frame=np.array(obs_frame, np.int64), K=K0)
    jdump(job / "sparse" / "cameras.json", {"cameras": cameras})
    jdump(job / "sparse" / "intrinsics.json",
          {"K": K0.tolist(), "width": W, "height": H, "source": "bundler-import",
           "note": "per-frame K in sparse/cameras.json; this is the median fallback"})
    jdump(job / "stage1_ingest.json",
          {"video": str(bundle), "probe": {"imported": True},
           "proc": {"width": W, "height": H, "proc_scale": 1.0},
           "sampling": {"imported": True}, "frames": frames,
           "dropped": {"blur": 0, "motion": 0, "duplicate": 0}})
    jdump(job / "sparse" / "engine.json",
          {"engine": "bundler", "requested": "import",
           "stats": {"median": float(np.median(errors)) if len(errors) else 0.0,
                     "registered": len(cameras),
                     "points": int(len(P)), "frames": len(cameras),
                     "points_raw": int(len(pack["xyz"]))}})
    jdump(job / "manifest.json",
          {"job": str(job), "video": str(bundle),
           "params": {"import": "bundler", "max_dim": max_dim, "min_track": min_track},
           "stages": {"ingest": {"ok": True, "outputs": {"frames": len(frames)}},
                      "reconstruct": {"ok": True, "outputs": {"points": int(len(P)),
                                                              "cameras": len(cameras)}}}})
    log(f"import: {len(frames)} cameras, {int(keep.sum())}/{len(pack['xyz'])} points "
        f"(min_track {min_track}), canvas {W}x{H}, f≈{K_med:.0f}px")
    return {"job": str(job), "cameras": len(frames), "points": int(keep.sum()),
            "canvas": [W, H], "f_px": round(K_med, 1)}


def view_partners(cameras: list[dict], *, k: int = 3, max_angle_deg: float = 40.0,
                  min_baseline_frac: float = 0.02) -> dict[int, list[int]]:
    """按"看同一片墙、且基线够长"给每帧挑伙伴。

    照片集没有时间顺序，索引相邻不等于拍到同一处。用相机中心距离取近邻，
    再用视线夹角剔除"站在旁边却拍别处"的组合。
    """
    C = np.array([c["center"] for c in cameras], float)
    dirs = -np.array([np.asarray(c["R"], float).T @ np.array([0, 0, 1.0]) for c in cameras])
    diag = float(np.linalg.norm(np.percentile(C, 98, axis=0) - np.percentile(C, 2, axis=0))) or 1.0
    out = {}
    for i in range(len(cameras)):
        d = np.linalg.norm(C - C[i], axis=1)
        order = np.argsort(d)[1:k * 4 + 1]
        picked = []
        for j in order:
            if d[j] < min_baseline_frac * diag:
                continue
            cosang = float(dirs[i] @ dirs[j] / (np.linalg.norm(dirs[i]) * np.linalg.norm(dirs[j]) + 1e-9))
            if cosang < np.cos(np.radians(max_angle_deg)):
                continue
            picked.append(int(j))
            if len(picked) >= k:
                break
        out[i] = picked
    return out


def bundler_dump(job: str | Path, out: str | Path) -> Path:
    """把 PointBridge 的 job 反写成 bundle.out —— 只为回环测试，不追求逐位一致。"""
    job = Path(job).expanduser().resolve()
    sp = np.load(job / "sparse" / "sparse.npz", allow_pickle=False)
    cams = json.loads((job / "sparse" / "cameras.json").read_text(encoding="utf-8"))["cameras"]
    lines = ["# Bundle file v0.3", f"{len(cams)} {len(sp['points'])}"]
    for c in cams:
        f = float(np.asarray(c.get("K") or sp["K"])[0, 0])
        R = np.asarray(c["R"], float).ravel()
        t = np.asarray(c["t"], float)
        lines.append(" ".join(f"{v:.10f}" for v in [f, 0.0, 0.0] + R.tolist() + t.tolist()))
    pid_of: dict[int, list[int]] = {}
    for pid, fr in zip(sp["obs_pid"], sp["obs_frame"]):
        pid_of.setdefault(int(pid), []).append(int(fr))
    for pid, (P, C) in enumerate(zip(sp["points"], sp["colors"])):
        vs = pid_of.get(pid, [])
        head = (f"{P[0]:.10f} {P[1]:.10f} {P[2]:.10f} "
                f"{int(C[0])} {int(C[1])} {int(C[2])} {len(vs)}")
        body = " ".join(f"{v} 0" for v in vs)
        lines.append(head + (" " + body if body else ""))
    out = Path(out)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
