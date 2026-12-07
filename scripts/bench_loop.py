"""回环闭合 A/B 基准：顺序匹配 vs 顺序匹配 + 回环对。

同一个作业、同一批帧，唯一变量是有没有把检测到的回环对交给 COLMAP。两组
都用顺序匹配（分块内就是这么跑的），所以差异完全来自回环约束。

输出四类数：
- 注册帧数 / 中位重投影（重建质量）
- ATE(sim)：与真值对齐后的轨迹误差（整体精度）
- 闭合误差：真值里"同一位置"的两帧，在估计里差多远（这是回环要修的东西）

    python scripts/bench_loop.py --job <job> --gt <gt.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pointbridge import benchmark, engine_colmap, loop  # noqa: E402
from pointbridge.util import jload, umeyama  # noqa: E402


def _closure_error(cams: list[dict], gt_centers: np.ndarray, frames: list[dict],
                   pairs: list[tuple[int, int]]) -> dict:
    """真值里重合的两帧，在估计里差多远（对齐到真值后按米算）。

    真值的角度是离散采样，所以先扣掉真值自身的位移，只看估计与真值的偏差。
    """
    by_frame = {int(c["frame"]): np.asarray(c["center"], float) for c in cams}
    src = {f["id"]: f["source_frame"] for f in frames}
    idx = [src[c["frame"]] for c in cams if c["frame"] in src]
    est = np.array([by_frame[c["frame"]] for c in cams if c["frame"] in src], float)
    gt = gt_centers[np.array(idx, int)]
    s, R, t, aligned = umeyama(est, gt, with_scale=True)
    by_aligned = {int(c["frame"]): aligned[k] for k, c in enumerate(cams) if c["frame"] in src}
    rows = []
    for i, j in pairs:
        if i in by_aligned and j in by_aligned and i in src and j in src:
            d_est = by_aligned[i] - by_aligned[j]
            d_gt = gt_centers[int(src[i])] - gt_centers[int(src[j])]
            rows.append(round(float(np.linalg.norm(d_est - d_gt)), 3))
    return {"pairs": len(rows),
            "median_m": round(float(np.median(rows)), 3) if rows else None,
            "max_m": round(float(np.max(rows)), 3) if rows else None}


def _score(cams: list[dict], gt: dict, frames: list[dict]) -> dict:
    gt_centers = np.asarray(gt["centers"], float)
    src = {f["id"]: f["source_frame"] for f in frames}
    idx, est = [], []
    for c in cams:
        if c["frame"] in src:
            idx.append(int(src[c["frame"]]))
            est.append(c["center"])
    gt_paired = gt_centers[np.array(idx, int)] if idx else gt_centers
    return benchmark.ate(np.array(est, float), gt_paired, with_scale=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--gap", type=int, default=8, help="minimum index gap for a revisit")
    ap.add_argument("--out", default=None)
    ap.add_argument("--score-only", action="store_true",
                    help="reuse the two COLMAP models on disk instead of rebuilding")
    args = ap.parse_args()

    job = Path(args.job).expanduser().resolve()
    gt = jload(args.gt)
    frames = jload(job / "stage1_ingest.json")["frames"]
    K = np.asarray(jload(job / "sparse" / "intrinsics.json")["K"], float)
    gt_centers = np.asarray(gt["centers"], float)
    # 真值里重合的帧对：位置相同、朝向相差 360 的整数倍
    lap = None
    for k in range(1, len(frames) // 2):
        d = float(np.linalg.norm(gt_centers[0] - gt_centers[k]))
        if d < 0.6:      # 合成轨迹的角度是离散采样，同一位置不会精确重合
            lap = k
            break
    truth_pairs = [(i, i + lap) for i in range(0, len(frames) - lap)] if lap else []
    print(f"job {job.name}: {len(frames)} frames, ground-truth revisit interval {lap}",
          flush=True)

    det = loop.detect(frames, job / "frames", min_gap=args.gap)
    names = [f["file"] for f in frames]
    lp = [(names[p["i"]], names[p["j"]]) for p in det["pairs"]]
    print(f"loop detection: {det['candidates']} candidates -> {det['verified']} verified",
          flush=True)

    arms = {}
    for tag, pairs in (("sequential_only", None), ("sequential_plus_loop", lp)):
        sub = job / "colmap" / f"ab_{tag}"
        model = sub / "sparse" / "0"
        if args.score_only and (model / "cameras.bin").exists():
            import pycolmap

            out = engine_colmap.convert(pycolmap.Reconstruction(str(model)), frames)
            print(f"  {tag}: reusing model at {model}", flush=True)
        else:
            out = engine_colmap.reconstruct(frames, job / "frames", K, sub,
                                            exhaustive=False, loop_pairs=pairs, reuse=False)
        cams = out["cameras"]
        arms[tag] = {
            "registered": len(cams),
            "median_reproj_px": round(float(np.median(out["errors"])), 3),
            "ate": _score(cams, gt, frames),
            "closure_all_pairs": _closure_error(cams, gt_centers, frames,
                                                truth_pairs) if truth_pairs else None,
        }
        print(f"  {tag}: {len(cams)}/{len(frames)} cameras, "
              f"median {arms[tag]['median_reproj_px']} px", flush=True)

    a, b = arms["sequential_only"], arms["sequential_plus_loop"]
    out = {"job": str(job), "frames": len(frames), "revisit_interval": lap,
           "loop_candidates": det["candidates"], "loop_verified": det["verified"],
           "arms": arms,
           "delta": {
               "registered": b["registered"] - a["registered"],
               "ate_rmse_m": round(b["ate"]["ate_rmse_m"] - a["ate"]["ate_rmse_m"], 4)}}
    path = Path(args.out) if args.out else job / "report" / "loop_ab.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["delta"], ensure_ascii=False), flush=True)
    print(f"written {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
