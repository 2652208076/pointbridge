"""Stage 2 - sparse reconstruction.

    ORB features -> ratio-test matching -> fundamental-matrix verification
    -> global track building (union-find over matched keypoints)
    -> two-view initialisation (essential matrix + cheirality)
    -> incremental registration (EPnP + LM pose refinement)
    -> multi-view triangulation of every track, then a BA-lite refine loop.

Tracks are built once from the verified match graph, so one physical feature
is one 3D point observed by every frame that saw it - the condition needed to
reject inconsistent matches and to keep drift low.

Only OpenCV + numpy + scipy are used. `refine` is per-camera LM on reprojection
error plus repeated multi-view triangulation; it is not full bundle adjustment.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .util import log

cv2.setRNGSeed(12345)


# ------------------------------------------------------------------ geometry
def proj_matrix(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return K @ np.hstack([R, np.asarray(t, float).reshape(3, 1)])


def camera_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -R.T @ t


def triangulate_pair(P1: np.ndarray, P2: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    X = cv2.triangulatePoints(P1, P2, np.ascontiguousarray(x1.T, dtype=np.float64),
                              np.ascontiguousarray(x2.T, dtype=np.float64))
    w = np.where(np.abs(X[3]) < 1e-12, 1e-12, X[3])
    return (X[:3] / w).T


def triangulate_n(Ps: list[np.ndarray], xs: list[np.ndarray]) -> np.ndarray:
    A = []
    for P, x in zip(Ps, xs):
        A.append(x[0] * P[2] - P[0])
        A.append(x[1] * P[2] - P[1])
    A = np.asarray(A, float)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    if abs(X[3]) < 1e-12:
        return np.array([np.nan, np.nan, np.nan])
    return X[:3] / X[3]


def reproj_error(P: np.ndarray, X: np.ndarray, x: np.ndarray) -> float:
    xh = P @ np.append(X, 1.0)
    if abs(xh[2]) < 1e-9:
        return 1e6
    return float(np.linalg.norm(xh[:2] / xh[2] - x))


def parallax_deg(C1: np.ndarray, C2: np.ndarray, X: np.ndarray) -> float:
    a, b = X - C1, X - C2
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(float(a @ b) / (na * nb), -1.0, 1.0))))


# ------------------------------------------------------------------ features
class FrameFeatures:
    __slots__ = ("frame_id", "kps", "desc", "gray")

    def __init__(self, frame_id: int, kps: np.ndarray, desc: np.ndarray, gray: np.ndarray):
        self.frame_id = frame_id
        self.kps = kps
        self.desc = desc
        self.gray = gray


def extract_features(gray: np.ndarray, frame_id: int, nfeatures: int = 4000) -> FrameFeatures:
    orb = cv2.ORB_create(nfeatures=nfeatures, scaleFactor=1.2, nlevels=8,
                         edgeThreshold=19, fastThreshold=12, patchSize=31)
    kps, desc = orb.detectAndCompute(gray, None)
    if desc is None or len(kps) < 40:
        kps, desc = cv2.ORB_create(nfeatures=nfeatures, fastThreshold=7).detectAndCompute(gray, None)
    if desc is None:
        return FrameFeatures(frame_id, np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8), gray)
    return FrameFeatures(frame_id, np.array([k.pt for k in kps], np.float32), desc, gray)


_BF = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


def match(fa: FrameFeatures, fb: FrameFeatures, ratio: float = 0.78) -> np.ndarray:
    if len(fa.desc) == 0 or len(fb.desc) == 0:
        return np.zeros((0, 2), np.int32)
    knn = _BF.knnMatch(fa.desc, fb.desc, k=2)
    good = []
    for m in knn:
        if len(m) == 2 and m[0].distance < ratio * m[1].distance and m[0].distance < 64:
            good.append((m[0].queryIdx, m[0].trainIdx, m[0].distance))
    if not good:
        return np.zeros((0, 2), np.int32)
    # one-to-one: several query keypoints can compete for the same train keypoint,
    # which is exactly how duplicate 3D points and ambiguous tracks are born
    good.sort(key=lambda g: g[2])
    used: set[int] = set()
    uniq = []
    for a, b, _d in good:
        if b in used:
            continue
        used.add(b)
        uniq.append((a, b))
    return np.array(uniq, np.int32)


def geometric_mask(p1, p2, thresh: float = 2.5) -> np.ndarray:
    if len(p1) < 8:
        return np.zeros(len(p1), bool)
    F, mask = cv2.findFundamentalMat(p1.astype(np.float64), p2.astype(np.float64),
                                     cv2.FM_RANSAC, thresh, 0.999)
    return np.zeros(len(p1), bool) if mask is None else mask.ravel().astype(bool)


# ------------------------------------------------------------------ SfM
class SfM:
    def __init__(self, frames: list[dict], frames_dir: Path, K: np.ndarray, *,
                 nfeatures: int = 4000, window: int = 6, ratio: float = 0.78,
                 min_inliers: int = 25, densify: bool = True, max_points: int = 200_000):
        self.frames = frames
        self.dir = Path(frames_dir)
        self.K = K
        self.nfeatures = nfeatures
        self.window = window
        self.ratio = ratio
        self.min_inliers = min_inliers
        self.densify = densify
        self.max_points = max_points

        self.feats: dict[int, FrameFeatures] = {}
        self.color: dict[int, np.ndarray] = {}
        self.matches: dict[tuple[int, int], np.ndarray] = {}
        self.R: dict[int, np.ndarray] = {}
        self.t: dict[int, np.ndarray] = {}

        self.track_obs: list[dict[int, int]] = []      # track -> {frame: kp index}
        self.track_pt: list[int | None] = []           # track -> point id
        self.tracks_by_frame: dict[int, list[int]] = defaultdict(list)
        self.pts: list[np.ndarray] = []
        self.alive: list[bool] = []
        self.pt_track: list[int] = []
        self.stats: dict = {}

    # -------- io / helpers
    def _load(self, i: int):
        if i not in self.feats:
            img = cv2.imread(str(self.dir / self.frames[i]["file"]))
            if img is None:
                raise RuntimeError(f"missing frame {self.frames[i]['file']}")
            self.color[i] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.feats[i] = extract_features(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), i, self.nfeatures)
        return self.feats[i]

    def _P(self, i: int) -> np.ndarray:
        return proj_matrix(self.K, self.R[i], self.t[i])

    def _C(self, i: int) -> np.ndarray:
        return camera_center(self.R[i], self.t[i])

    def _kp(self, i: int, k: int) -> np.ndarray:
        return self.feats[i].kps[k]

    # -------- 1. features + match graph + tracks
    def build_graph(self) -> None:
        n = len(self.frames)
        counts = [len(self._load(i).kps) for i in range(n)]
        log(f"features: mean {np.mean(counts):.0f} keypoints/frame "
            f"(min {min(counts)}, max {max(counts)})")

        pairs = set()
        for i in range(n):
            for d in range(1, self.window + 1):
                if i + d < n:
                    pairs.add((i, i + d))
        if n <= 60:
            for i in range(n):
                for j in range(i + self.window, n, max(1, self.window)):
                    pairs.add((i, j))

        kept = 0
        for (i, j) in sorted(pairs):
            m = match(self.feats[i], self.feats[j], self.ratio)
            if len(m) < 12:
                continue
            mask = geometric_mask(self.feats[i].kps[m[:, 0]], self.feats[j].kps[m[:, 1]])
            m = m[mask]
            if len(m) >= 12:
                self.matches[(i, j)] = m
                kept += 1
        log(f"match graph: {kept} verified pairs / {len(pairs)} candidates")
        self.stats["pairs_verified"] = kept
        self.build_tracks()

    def build_tracks(self) -> None:
        parent: dict[tuple[int, int], tuple[int, int]] = {}

        def find(x):
            parent.setdefault(x, x)
            root = x
            while parent[root] != root:
                root = parent[root]
            while parent[x] != root:
                parent[x], x = root, parent[x]
            return root

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for (i, j), m in self.matches.items():
            for a, b in m:
                union((i, int(a)), (j, int(b)))

        groups: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for node in list(parent.keys()):
            groups[find(node)].append(node)

        for nodes in groups.values():
            if len(nodes) < 2:
                continue
            frames = [f for f, _ in nodes]
            # a physical feature cannot be two pixels of the same image: a
            # component that repeats a frame is a chain of ambiguous matches
            if len(set(frames)) != len(frames):
                continue
            obs = dict(nodes)
            if len(obs) < 2:
                continue
            tid = len(self.track_obs)
            self.track_obs.append(obs)
            self.track_pt.append(None)
            for f in obs:
                self.tracks_by_frame[f].append(tid)
        log(f"tracks: {len(self.track_obs)} multi-view tracks from {sum(len(v) for v in groups.values())} nodes")

    # -------- 2. initialisation
    def initialise(self, tries: int = 10, min_seed: int = 15) -> None:
        """试多个候选种子对，取第一个能真正三角化出点的。

        种子对不能只按匹配数挑：相邻两帧匹配最多，但基线最短，三角化出来的
        点全在无穷远，视差过滤一过就归零。所以按 匹配数 * 基线跨度 排序，
        优先选跨了 2 帧以上的对；失败的候选回滚后换下一对。
        """
        cands = [(len(m) * min(3, max(1, abs(j - i))), (i, j), m)
                 for (i, j), m in self.matches.items()]
        cands.sort(key=lambda t: -t[0])
        details = []
        for score, (i, j), m in cands[:tries]:
            p1 = self.feats[i].kps[m[:, 0]]
            p2 = self.feats[j].kps[m[:, 1]]
            E, emask = cv2.findEssentialMat(p1, p2, self.K, method=cv2.RANSAC,
                                            prob=0.999, threshold=1.5)
            if E is None or np.asarray(E).shape != (3, 3):
                details.append(f"{i}-{j}: essential failed")
                continue
            # 不要把 findEssentialMat 的 mask 传给 recoverPose：它要的是内点掩码，
            # 直接透传会把绝大多数内点当外点，位姿退化成纯旋转
            _, R, t, pm = cv2.recoverPose(np.asarray(E).reshape(3, 3), p1, p2, self.K)
            if int(pm.sum()) < 40:
                details.append(f"{i}-{j}: only {int(pm.sum())} pose inliers")
                continue
            self.R[i], self.t[i] = np.eye(3), np.zeros(3)
            self.R[j], self.t[j] = R, t.ravel()
            snap = (len(self.pts), list(self.alive), list(self.pt_track), list(self.track_pt),
                    {k: list(v) for k, v in self.tracks_by_frame.items()})
            created = self.triangulate_for({i, j})
            if created >= min_seed:
                log(f"init on frames {i},{j}: {created} seed points from {len(m)} matches, "
                    f"baseline {np.linalg.norm(self._C(i) - self._C(j)):.4f} su")
                return
            # 回滚：这些点不可用，清掉再试下一对
            n_pts, alive, pt_track, track_pt, tbf = snap
            del self.pts[n_pts:], self.alive[n_pts:], self.pt_track[n_pts:]
            self.track_pt = track_pt
            self.tracks_by_frame = defaultdict(list, tbf)
            del self.R[i], self.t[i], self.R[j], self.t[j]
            details.append(f"{i}-{j}: only {created} points")
        raise RuntimeError("initialisation failed on every candidate pair ("
                           + "; ".join(details[:4]) + ")")

    # -------- 3. triangulation of tracks
    def triangulate_for(self, frames: set[int], only_pair=None, *, max_err: float = 2.0,
                        min_par: float = 1.5) -> int:
        """Triangulate every track seen from >=2 registered frames, in batches."""
        cand = set()
        for f in frames:
            for tid in self.tracks_by_frame.get(f, []):
                cand.add(tid)
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        singles = []
        for tid in sorted(cand):
            if self.track_pt[tid] is not None and self.track_pt[tid] < len(self.alive) \
                    and self.alive[self.track_pt[tid]]:
                continue
            views = [f for f in self.track_obs[tid] if f in self.R]
            if len(views) < 2:
                continue
            if only_pair and len(views) == 2 and tuple(sorted(views)) != only_pair:
                continue
            if len(views) == 2:
                buckets[(views[0], views[1])].append(tid)
            else:
                singles.append(tid)

        created = 0
        for (a, b), tids in buckets.items():
            if len(tids) < 1:
                continue
            xa = np.array([self._kp(a, self.track_obs[t][a]) for t in tids])
            xb = np.array([self._kp(b, self.track_obs[t][b]) for t in tids])
            X = triangulate_pair(self._P(a), self._P(b), xa, xb)
            Pa, Pb = self._P(a), self._P(b)
            Ca, Cb = self._C(a), self._C(b)
            for k, tid in enumerate(tids):
                Xk = X[k]
                if not np.all(np.isfinite(Xk)):
                    continue
                if (Pa @ np.append(Xk, 1))[2] <= 0 or (Pb @ np.append(Xk, 1))[2] <= 0:
                    continue
                if max(reproj_error(Pa, Xk, xa[k]), reproj_error(Pb, Xk, xb[k])) > max_err:
                    continue
                if parallax_deg(Ca, Cb, Xk) < min_par:
                    continue
                self.track_pt[tid] = len(self.pts)
                self.pts.append(Xk)
                self.alive.append(True)
                self.pt_track.append(tid)
                created += 1

        for tid in singles:
            views = [f for f in self.track_obs[tid] if f in self.R]
            xs = [self._kp(f, self.track_obs[tid][f]) for f in views]
            X, inl = self._consensus(views, xs, max_err=max_err, min_inl=2)
            if X is None:
                continue
            if len(inl) < len(views):
                self.track_obs[tid] = {f: self.track_obs[tid][f] for f in inl}
            self.track_pt[tid] = len(self.pts)
            self.pts.append(X)
            self.alive.append(True)
            self.pt_track.append(tid)
            created += 1
        return created

    # -------- 4. incremental registration
    def register(self, i: int) -> bool:
        obj, img = [], []
        for tid in self.tracks_by_frame.get(i, []):
            pid = self.track_pt[tid]
            if pid is None or not self.alive[pid] or i not in self.track_obs[tid]:
                continue
            obj.append(self.pts[pid])
            img.append(self._kp(i, self.track_obs[tid][i]))
        if len(obj) < 8:
            return False
        obj = np.asarray(obj, float)
        img = np.asarray(img, float)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, img, self.K, None, flags=cv2.SOLVEPNP_EPNP,
            reprojectionError=4.0, iterationsCount=3000, confidence=0.999)
        if not ok or inl is None or len(inl) < max(8, min(self.min_inliers, 20)):
            return False
        R = cv2.Rodrigues(rvec)[0]
        t = tvec.ravel()
        P = proj_matrix(self.K, R, t)
        errs = np.array([reproj_error(P, obj[k], img[k]) for k in inl.ravel()])
        if np.median(errs) > 4.0 or np.mean(errs) > 6.0:
            return False
        self.R[i], self.t[i] = R, t
        return True

    def run_incremental(self) -> None:
        remaining = [i for i in range(len(self.frames)) if i not in self.R]
        while remaining:
            scores = []
            for i in remaining:
                sc = sum(len(self.matches.get((min(i, j), max(i, j)), ())) for j in self.R)
                scores.append((sc, i))
            scores.sort(reverse=True)
            adopted = False
            for sc, i in scores[:4]:
                if sc < 12:
                    break
                if self.register(i):
                    created = self.triangulate_for({i})
                    log(f"  frame {i:3d} registered ({sc:5d} matches, +{created} points, "
                        f"total {len(self.pts)})")
                    remaining.remove(i)
                    adopted = True
                    break
            if not adopted:
                log(f"  stop: no frame could be registered (left: {len(remaining)})", level="warn")
                break
        self.triangulate_for(set(self.R.keys()))

    # -------- 5. refinement
    def refine(self, rounds: int = 3) -> None:
        for r in range(rounds):
            before = self.reprojection_stats()["median"]
            for i in list(self.R.keys()):
                obj, img = [], []
                for tid in self.tracks_by_frame.get(i, []):
                    pid = self.track_pt[tid]
                    if pid is None or not self.alive[pid] or i not in self.track_obs[tid]:
                        continue
                    obj.append(self.pts[pid])
                    img.append(self._kp(i, self.track_obs[tid][i]))
                if len(obj) < 8:
                    continue
                rvec = cv2.Rodrigues(self.R[i])[0]
                try:
                    rvec, tvec = cv2.solvePnPRefineLM(np.asarray(obj, float), np.asarray(img, float),
                                                      self.K, None, rvec, self.t[i].reshape(3, 1))
                except cv2.error:
                    continue
                self.R[i] = cv2.Rodrigues(rvec)[0]
                self.t[i] = tvec.ravel()
            self.retriangulate()
            after = self.reprojection_stats()["median"]
            log(f"  refine round {r + 1}: median reproj {before:.2f} -> {after:.2f} px")
            if after <= 0.5:
                break

    def _consensus(self, views: list[int], xs: list[np.ndarray], *, max_err: float = 3.0,
                   min_inl: int = 2):
        """Triangulate from the widest baseline, then keep only agreeing views.

        A single bad observation used to kill a whole track; with consensus we
        just drop it and keep the geometry the majority supports.
        """
        n = len(views)
        if n < 2:
            return None, []
        C = np.array([self._C(v) for v in views])
        P = [self._P(v) for v in views]
        a, b, md = 0, 1, -1.0
        for u in range(n):
            for v in range(u + 1, n):
                d = float(np.linalg.norm(C[u] - C[v]))
                if d > md:
                    md, a, b = d, u, v
        if md < 1e-9:
            return None, []
        X = triangulate_pair(P[a], P[b], xs[a][None], xs[b][None])[0]
        if not np.all(np.isfinite(X)):
            return None, []
        inl: list[int] = []
        for _ in range(2):
            inl = []
            for k in range(n):
                if (P[k] @ np.append(X, 1.0))[2] <= 0:
                    continue
                if reproj_error(P[k], X, xs[k]) <= max_err:
                    inl.append(k)
            if len(inl) < min_inl:
                return None, []
            if len(inl) < 3:
                break
            Xi = triangulate_n([P[k] for k in inl], [xs[k] for k in inl])
            if not np.all(np.isfinite(Xi)):
                break
            X = Xi
        return X, [views[k] for k in inl]

    def retriangulate(self) -> None:
        dead = 0
        pruned = 0
        for tid, obs in enumerate(self.track_obs):
            pid = self.track_pt[tid]
            if pid is None or not self.alive[pid]:
                continue
            views = [f for f in obs if f in self.R]
            if len(views) < 2:
                self.alive[pid] = False
                dead += 1
                continue
            xs = [self._kp(f, obs[f]) for f in views]
            X, inl = self._consensus(views, xs, max_err=3.0)
            if X is None:
                self.alive[pid] = False
                dead += 1
                continue
            if len(inl) < len(views):
                self.track_obs[tid] = {f: obs[f] for f in inl}
                pruned += 1
            self.pts[pid] = X
        if dead or pruned:
            log(f"  consensus: retired {dead}, pruned views on {pruned} tracks")

    def remove_outliers(self) -> None:
        idx = [i for i, a in enumerate(self.alive) if a]
        if not idx:
            return
        P = np.array([self.pts[i] for i in idx])
        tree = cKDTree(P)
        d, _ = tree.query(P, k=min(11, len(P)))
        mean_d = d[:, 1:].mean(1) if d.shape[1] > 1 else np.zeros(len(P))
        keep = mean_d <= mean_d.mean() + 2.0 * mean_d.std() if len(P) > 12 else np.ones(len(P), bool)
        centers = np.array([self._C(i) for i in self.R])
        dc, _ = cKDTree(centers).query(P)
        med = float(np.median(dc)) + 1e-9
        keep &= dc < 2.6 * med
        for k, i in enumerate(idx):
            if not keep[k]:
                self.alive[i] = False
        if int((~keep).sum()):
            log(f"outliers: removed {int((~keep).sum())} stray points (radius gate {2.6 * med:.2f} su)")

    # -------- 6. output
    def reprojection_stats(self) -> dict:
        errs = []
        for tid, obs in enumerate(self.track_obs):
            pid = self.track_pt[tid]
            if pid is None or not self.alive[pid]:
                continue
            views = [f for f in obs if f in self.R]
            if not views:
                continue
            X = self.pts[pid]
            errs.extend(reproj_error(self._P(f), X, self._kp(f, obs[f])) for f in views)
        if not errs:
            return {"median": 99.0, "mean": 99.0, "p90": 99.0, "n": 0}
        e = np.array(errs)
        return {"median": float(np.median(e)), "mean": float(e.mean()),
                "p90": float(np.percentile(e, 90)), "n": int(len(e))}

    def result(self) -> dict:
        valid = np.array(self.alive, bool) if self.alive else np.zeros(0, bool)
        if not valid.any():
            raise RuntimeError("reconstruction produced no 3D points")
        pts_all = np.asarray(self.pts, float)
        P = pts_all[valid]
        cols = np.zeros((len(P), 3), np.uint8)
        errs = np.zeros(len(P))
        trk = np.zeros(len(P), np.int32)
        keep_ids = np.flatnonzero(valid)
        obs_pid, obs_frame = [], []
        for out_id, pid in enumerate(keep_ids):
            tid = self.pt_track[pid]
            obs = self.track_obs[tid]
            views = [f for f in obs if f in self.R]
            trk[out_id] = len(views)
            obs_pid.extend([out_id] * len(views))
            obs_frame.extend(views)
            i0 = views[0]
            if i0 not in self.color:
                self._load(i0)
            img = self.color[i0]
            xy = self._kp(i0, obs[i0])
            u = int(np.clip(round(xy[0]), 0, img.shape[1] - 1))
            v = int(np.clip(round(xy[1]), 0, img.shape[0] - 1))
            cols[out_id] = img[v, u]
            errs[out_id] = float(np.mean([reproj_error(self._P(f), P[out_id], self._kp(f, obs[f]))
                                          for f in views]))
        per_cam: dict[int, int] = defaultdict(int)
        for tid, obs in enumerate(self.track_obs):
            pid = self.track_pt[tid]
            if pid is None or not self.alive[pid]:
                continue
            for f in obs:
                if f in self.R:
                    per_cam[f] += 1
        cams = []
        for i in sorted(self.R.keys()):
            cams.append({"frame": i, "file": self.frames[i]["file"], "time": self.frames[i]["t"],
                         "kps": len(self.feats[i].kps),
                         "R": np.round(self.R[i], 8).tolist(),
                         "t": np.round(self.t[i], 8).tolist(),
                         "center": np.round(self._C(i), 8).tolist(),
                         "n_points": int(per_cam.get(i, 0))})
        stats = self.reprojection_stats()
        stats.update({"registered": len(self.R), "frames": len(self.frames),
                      "points": int(len(P)), "mean_track_len": float(trk.mean()),
                      "fraction_track3plus": float((trk >= 3).mean()),
                      "retired": int((~valid).sum()),
                      "tracks": len(self.track_obs)})
        return {"points": P, "colors": cols, "errors": errs, "track_len": trk,
                "cameras": cams, "K": self.K, "stats": stats,
                "obs_pid": np.asarray(obs_pid, np.int32), "obs_frame": np.asarray(obs_frame, np.int32)}


# ------------------------------------------------------------------ orchestration
def estimate_intrinsics(width: int, height: int, fov_h_deg: float,
                        principal_point: tuple[float, float] | None = None) -> np.ndarray:
    fx = 0.5 * width / np.tan(np.radians(fov_h_deg) / 2.0)
    cx, cy = principal_point or (width / 2.0, height / 2.0)
    return np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]], float)


def reconstruct(frames: list[dict], frames_dir: Path, K: np.ndarray, *,
                nfeatures: int = 4000, window: int = 6, densify: bool = True) -> dict:
    s = SfM(frames, frames_dir, K, nfeatures=nfeatures, window=window, densify=densify)
    s.build_graph()
    s.initialise()
    s.run_incremental()
    if len(s.R) < 2:
        raise RuntimeError("fewer than 2 cameras registered")
    s.refine(rounds=3)
    s.remove_outliers()
    s.refine(rounds=1)
    out = s.result()
    log(f"sparse: {out['stats']['points']} points / {out['stats']['registered']} cameras, "
        f"median reproj {out['stats']['median']:.2f} px, "
        f"mean track {out['stats']['mean_track_len']:.1f}")
    return out
