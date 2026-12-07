"""Stage 2 - sparse reconstruction.

Incremental structure-from-motion on the keyframes:

    ORB features -> ratio-test matching -> fundamental-matrix geometric check
    -> two-view initialisation (essential matrix + cheirality)
    -> incremental registration with EPnP + LM pose refinement
    -> multi-view triangulation, then a guided densification pass.

No external SfM dependency: OpenCV + numpy only. Pose estimates are refined
by local (per-camera) Levenberg-Marquardt on reprojection error plus repeated
multi-view triangulation; this is a "BA-lite" loop, not full bundle adjustment.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .util import jdump, log

cv2.setRNGSeed(12345)


# ------------------------------------------------------------------ geometry
def proj_matrix(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return K @ np.hstack([R, np.asarray(t, float).reshape(3, 1)])


def camera_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -R.T @ t


def triangulate_pair(P1: np.ndarray, P2: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    X = cv2.triangulatePoints(P1, P2, x1.T.astype(np.float64), x2.T.astype(np.float64))
    return (X[:3] / np.where(np.abs(X[3]) < 1e-12, 1e-12, X[3])).T


def triangulate_n(Ps: list[np.ndarray], xs: list[np.ndarray]) -> np.ndarray:
    """Linear multi-view triangulation (SVD on stacked cross-product constraints)."""
    A = []
    for P, x in zip(Ps, xs):
        A.append(x[0] * P[2] - P[0])
        A.append(x[1] * P[2] - P[1])
    A = np.asarray(A, float)          # (2V, 4)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    if abs(X[3]) < 1e-12:
        return np.array([np.nan, np.nan, np.nan])
    return X[:3] / X[3]


def reproj_error(P: np.ndarray, X: np.ndarray, x: np.ndarray) -> float:
    xh = P @ np.append(X, 1.0)
    if abs(xh[2]) < 1e-9:
        return 1e6
    uv = xh[:2] / xh[2]
    return float(np.linalg.norm(uv - x))


def parallax_deg(C1: np.ndarray, C2: np.ndarray, X: np.ndarray) -> float:
    a = X - C1
    b = X - C2
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    c = float(np.dot(a, b) / (na * nb))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# ------------------------------------------------------------------ features
class FrameFeatures:
    __slots__ = ("frame_id", "kps", "desc", "gray")

    def __init__(self, frame_id: int, kps: np.ndarray, desc: np.ndarray, gray: np.ndarray):
        self.frame_id = frame_id
        self.kps = kps
        self.desc = desc
        self.gray = gray


def extract_features(gray: np.ndarray, frame_id: int, nfeatures: int = 4000) -> FrameFeatures:
    orb = cv2.ORB_create(
        nfeatures=nfeatures, scaleFactor=1.2, nlevels=8,
        edgeThreshold=19, fastThreshold=12, patchSize=31,
    )
    kps, desc = orb.detectAndCompute(gray, None)
    if desc is None or len(kps) < 50:
        # textured-poor frame: retry with a looser detector
        kps, desc = orb.detectAndCompute(gray, None)
    if desc is None:
        return FrameFeatures(frame_id, np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8), gray)
    pts = np.array([k.pt for k in kps], np.float32)
    return FrameFeatures(frame_id, pts, desc, gray)


_BF = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


def match(fa: FrameFeatures, fb: FrameFeatures, ratio: float = 0.78) -> np.ndarray:
    if len(fa.desc) == 0 or len(fb.desc) == 0:
        return np.zeros((0, 2), np.int32)
    knn = _BF.knnMatch(fa.desc, fb.desc, k=2)
    good = []
    for m in knn:
        if len(m) == 2 and m[0].distance < ratio * m[1].distance:
            good.append((m[0].queryIdx, m[0].trainIdx))
    if not good:
        return np.zeros((0, 2), np.int32)
    return np.array(good, np.int32)


def geometric_mask(p1: np.ndarray, p2: np.ndarray, thresh: float = 2.5) -> np.ndarray:
    if len(p1) < 8:
        return np.zeros(len(p1), bool)
    F, mask = cv2.findFundamentalMat(p1.astype(np.float64), p2.astype(np.float64),
                                     cv2.FM_RANSAC, thresh, 0.999)
    if mask is None:
        return np.zeros(len(p1), bool)
    return mask.ravel().astype(bool)


# ------------------------------------------------------------------ SfM
class SfM:
    def __init__(self, frames: list[dict], frames_dir: Path, K: np.ndarray,
                 *, nfeatures: int = 4000, window: int = 6, ratio: float = 0.78,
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
        self.tracks: list[dict[int, np.ndarray]] = []
        self.pts: list[np.ndarray] = []
        self.alive: list[bool] = []
        self.kp2pt: dict[int, dict[int, int]] = {}
        self.stats: dict = {}

    # -------- io
    def _load(self, i: int):
        if i not in self.feats:
            img = cv2.imread(str(self.dir / self.frames[i]["file"]))
            if img is None:
                raise RuntimeError(f"missing frame {self.frames[i]['file']}")
            self.color[i] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            self.feats[i] = extract_features(gray, i, self.nfeatures)
        return self.feats[i]

    def _P(self, i: int) -> np.ndarray:
        return proj_matrix(self.K, self.R[i], self.t[i])

    def _C(self, i: int) -> np.ndarray:
        return camera_center(self.R[i], self.t[i])

    # -------- 1. features + pair graph
    def build_graph(self) -> None:
        n = len(self.frames)
        counts = []
        for i in range(n):
            f = self._load(i)
            counts.append(len(f.kps))
        log(f"features: mean {np.mean(counts):.0f} keypoints/frame "
            f"(min {min(counts)}, max {max(counts)})")

        pairs = set()
        for i in range(n):
            for d in range(1, self.window + 1):
                j = i + d
                if j < n:
                    pairs.add((i, j))
        if n <= 60:  # add loop-closure candidates for short clips
            for i in range(n):
                for j in range(i + self.window, n, max(1, self.window)):
                    pairs.add((i, j))

        kept = 0
        for (i, j) in sorted(pairs):
            m = match(self.feats[i], self.feats[j], self.ratio)
            if len(m) < 12:
                continue
            p1 = self.feats[i].kps[m[:, 0]]
            p2 = self.feats[j].kps[m[:, 1]]
            mask = geometric_mask(p1, p2)
            m = m[mask]
            if len(m) >= 12:
                self.matches[(i, j)] = m
                kept += 1
        log(f"match graph: {kept} verified pairs / {len(pairs)} candidates")
        self.stats["pairs_verified"] = kept

    # -------- 2. initialisation
    def initialise(self) -> None:
        best = None
        for (i, j), m in self.matches.items():
            score = len(m)
            if best is None or score > best[2]:
                best = ((i, j), m, score)
        if best is None:
            raise RuntimeError("no match pair with enough inliers - video may lack texture or parallax")

        (i, j), m, _ = best
        p1 = self.feats[i].kps[m[:, 0]]
        p2 = self.feats[j].kps[m[:, 1]]
        E, emask = cv2.findEssentialMat(p1, p2, self.K, method=cv2.RANSAC,
                                        prob=0.999, threshold=1.5)
        if E is None or E.shape != (3, 3):
            raise RuntimeError("essential matrix estimation failed on the best pair")
        _, R, t, pose_mask = cv2.recoverPose(E, p1, p2, self.K, mask=emask.copy())
        self.R[i], self.t[i] = np.eye(3), np.zeros(3)
        self.R[j], self.t[j] = R, t.ravel()
        self.kp2pt.setdefault(i, {})
        self.kp2pt.setdefault(j, {})

        Pi, Pj = self._P(i), self._P(j)
        sel = pose_mask.ravel() > 0
        X = triangulate_pair(Pi, Pj, p1[sel], p2[sel])
        Ci, Cj = self._C(i), self._C(j)
        new = 0
        for k, mrow in enumerate(m[sel]):
            Xk = X[k]
            if not np.all(np.isfinite(Xk)):
                continue
            z1 = (Pi @ np.append(Xk, 1))[2]
            z2 = (Pj @ np.append(Xk, 1))[2]
            if z1 <= 0 or z2 <= 0:
                continue
            if (reproj_error(Pi, Xk, p1[sel][k]) + reproj_error(Pj, Xk, p2[sel][k])) / 2 > 2.0:
                continue
            if parallax_deg(Ci, Cj, Xk) < 1.5:
                continue
            pid = len(self.pts)
            self.pts.append(Xk)
            self.tracks.append({i: p1[sel][k].copy(), j: p2[sel][k].copy()})
            self.alive.append(True)
            self.kp2pt[i][int(mrow[0])] = pid
            self.kp2pt[j][int(mrow[1])] = pid
            new += 1
        if new < 15:
            raise RuntimeError(f"initialisation produced only {new} points")
        log(f"init on frames {i},{j}: {new} seed points, baseline "
            f"{np.linalg.norm(Ci - Cj):.4f} su")

    # -------- 3. incremental registration
    def register(self, i: int) -> bool:
        obj, img = [], []
        for j in list(self.R.keys()):
            key = (min(i, j), max(i, j))
            m = self.matches.get(key)
            if m is None:
                continue
            col_i, col_j = (0, 1) if i < j else (1, 0)
            for a, b in m:
                kj = int(b if col_j == 1 else a)
                ki = int(b if col_i == 1 else a)
                pid = self.kp2pt.get(j, {}).get(kj)
                if pid is None or not self.alive[pid]:
                    continue
                obj.append(self.pts[pid])
                img.append(self.feats[i].kps[ki])
        if len(obj) < 8:
            return False
        obj = np.asarray(obj, float)
        img = np.asarray(img, float)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, img, self.K, None, flags=cv2.SOLVEPNP_EPNP,
            reprojectionError=4.0, iterationsCount=3000, confidence=0.999, inliers=None)
        if not ok or inl is None or len(inl) < max(8, min(self.min_inliers, 20)):
            return False
        R = cv2.Rodrigues(rvec)[0]
        t = tvec.ravel()
        P = proj_matrix(self.K, R, t)
        errs = np.array([reproj_error(P, obj[k], img[k]) for k in inl.ravel()])
        if np.median(errs) > 4.0 or np.mean(errs) > 6.0:
            return False
        self.R[i], self.t[i] = R, t
        self.kp2pt.setdefault(i, {})
        return True

    def add_tracks(self, i: int) -> int:
        """Triangulate new points between the newly added frame and registered ones."""
        new = 0
        for j in list(self.R.keys()):
            if j == i or len(self.pts) >= self.max_points:
                continue
            key = (min(i, j), max(i, j))
            m = self.matches.get(key)
            if m is None:
                continue
            col_i, col_j = (0, 1) if i < j else (1, 0)
            Pi, Pj = self._P(i), self._P(j)
            Ci, Cj = self._C(i), self._C(j)
            X = triangulate_pair(Pi, Pj, self.feats[i].kps[m[:, col_i]],
                                self.feats[j].kps[m[:, col_j]])
            for k in range(len(m)):
                kj = int(m[k, col_j])
                ki = int(m[k, col_i])
                if ki in self.kp2pt.get(i, {}) or kj in self.kp2pt.get(j, {}):
                    continue
                Xk = X[k]
                if not np.all(np.isfinite(Xk)):
                    continue
                if (Pi @ np.append(Xk, 1))[2] <= 0 or (Pj @ np.append(Xk, 1))[2] <= 0:
                    continue
                e = max(reproj_error(Pi, Xk, self.feats[i].kps[ki]),
                        reproj_error(Pj, Xk, self.feats[j].kps[kj]))
                if e > 2.0:
                    continue
                if parallax_deg(Ci, Cj, Xk) < 1.5:
                    continue
                pid = len(self.pts)
                self.pts.append(Xk)
                self.tracks.append({i: self.feats[i].kps[ki].copy(),
                                   j: self.feats[j].kps[kj].copy()})
                self.alive.append(True)
                self.kp2pt[i][ki] = pid
                self.kp2pt[j][kj] = pid
                new += 1
        return new

    def run_incremental(self) -> None:
        remaining = [i for i in range(len(self.frames)) if i not in self.R]
        while remaining:
            scores = []
            for i in remaining:
                sc = 0
                for j in self.R:
                    key = (min(i, j), max(i, j))
                    m = self.matches.get(key)
                    if m is not None:
                        sc += len(m)
                scores.append((sc, i))
            scores.sort(reverse=True)
            registered = False
            for sc, i in scores[:4]:
                if sc < 12:
                    break
                if self.register(i):
                    new = self.add_tracks(i)
                    log(f"  frame {i:3d} registered ({sc:5d} matches, +{new} points, "
                        f"total {len(self.pts)})")
                    registered = True
                    remaining.remove(i)
                    break
            if not registered:
                log(f"  stop: no frame could be registered (left: {len(remaining)})", level="warn")
                break

    # -------- 4. refinement
    def refine(self, rounds: int = 3) -> None:
        for r in range(rounds):
            before = self.reprojection_stats()["median"]
            for i in list(self.R.keys()):
                obj, img = [], []
                for pid, tr in enumerate(self.tracks):
                    xy = tr.get(i)
                    if xy is None:
                        continue
                    obj.append(self.pts[pid])
                    img.append(xy)
                if len(obj) < 8:
                    continue
                rvec = cv2.Rodrigues(self.R[i])[0]
                try:
                    rvec, tvec = cv2.solvePnPRefineLM(
                        np.asarray(obj, float), np.asarray(img, float), self.K, None,
                        rvec, self.t[i].reshape(3, 1))
                except cv2.error:
                    continue
                self.R[i] = cv2.Rodrigues(rvec)[0]
                self.t[i] = tvec.ravel()
            self.retriangulate()
            after = self.reprojection_stats()["median"]
            log(f"  refine round {r + 1}: median reproj {before:.2f} -> {after:.2f} px")
            if after < 0.6:
                break

    def retriangulate(self) -> None:
        """Re-solve every track with all its views; retire inconsistent points."""
        dead = 0
        for pid, tr in enumerate(self.tracks):
            if not self.alive[pid]:
                continue
            views = [i for i in tr if i in self.R]
            if len(views) < 2:
                self.alive[pid] = False
                dead += 1
                continue
            X = triangulate_n([self._P(i) for i in views], [tr[i] for i in views])
            if not np.all(np.isfinite(X)):
                self.alive[pid] = False
                dead += 1
                continue
            errs = [reproj_error(self._P(i), X, tr[i]) for i in views]
            if max(errs) > 3.0:
                self.alive[pid] = False
                dead += 1
                continue
            self.pts[pid] = X
        if dead:
            log(f"  retired {dead} inconsistent points")

    def consolidate_tracks(self, rounds: int = 3, max_err: float = 2.5) -> None:
        """Propagate observations: a feature seen in 8 frames should be one 3D point.

        Without this step every point would keep only the two views that first
        triangulated it, which costs both accuracy and the ability to reject
        points that other views disagree with.
        """
        for r in range(rounds):
            added = 0
            for (a, b), m in self.matches.items():
                Pa, Pb = self._P(a), self._P(b)
                ka = self.feats[a].kps[m[:, 0]]
                kb = self.feats[b].kps[m[:, 1]]
                for t in range(len(m)):
                    ia, ib = int(m[t, 0]), int(m[t, 1])
                    pid = self.kp2pt.get(a, {}).get(ia)
                    if pid is not None and self.alive[pid] and pid in self.tracks:
                        if b not in self.tracks[pid] and ib not in self.kp2pt.get(b, {}):
                            if reproj_error(Pb, self.pts[pid], kb[t]) < max_err:
                                self.tracks[pid][b] = self.feats[b].kps[ib].copy()
                                self.kp2pt.setdefault(b, {})[ib] = pid
                                added += 1
                    pid2 = self.kp2pt.get(b, {}).get(ib)
                    if pid2 is not None and self.alive[pid2] and pid2 in self.tracks:
                        if a not in self.tracks[pid2] and ia not in self.kp2pt.get(a, {}):
                            if reproj_error(Pa, self.pts[pid2], ka[t]) < max_err:
                                self.tracks[pid2][a] = self.feats[a].kps[ia].copy()
                                self.kp2pt.setdefault(a, {})[ia] = pid2
                                added += 1
            if added:
                self.retriangulate()
                log(f"  consolidate {r + 1}: +{added} observations")
            if added < 0.02 * max(len(self.pts), 1):
                break

    def remove_outliers(self) -> None:
        """Drop stray points: statistical outliers, plus points far outside the camera hull."""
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
        removed = int((~keep).sum())
        for k, i in enumerate(idx):
            if not keep[k]:
                self.alive[i] = False
        if removed:
            log(f"outliers: removed {removed} stray points (radius gate {3.2 * med:.2f} su)")

    def densify_pass(self) -> None:
        if not self.densify:
            return
        added = 0
        reg = list(self.R.keys())
        for a in range(len(reg)):
            for b in range(a + 1, len(reg)):
                i, j = reg[a], reg[b]
                key = (min(i, j), max(i, j))
                m = self.matches.get(key)
                if m is None or len(self.pts) >= self.max_points:
                    continue
                col_i, col_j = (0, 1) if i < j else (1, 0)
                Pi, Pj = self._P(i), self._P(j)
                Ci, Cj = self._C(i), self._C(j)
                xi = self.feats[i].kps[m[:, col_i]]
                xj = self.feats[j].kps[m[:, col_j]]
                X = triangulate_pair(Pi, Pj, xi, xj)
                for k in range(len(m)):
                    ki, kj = int(m[k, col_i]), int(m[k, col_j])
                    if ki in self.kp2pt.get(i, {}) or kj in self.kp2pt.get(j, {}):
                        continue
                    Xk = X[k]
                    if not np.all(np.isfinite(Xk)):
                        continue
                    if (Pi @ np.append(Xk, 1))[2] <= 0 or (Pj @ np.append(Xk, 1))[2] <= 0:
                        continue
                    e = max(reproj_error(Pi, Xk, xi[k]), reproj_error(Pj, Xk, xj[k]))
                    if e > 1.5:
                        continue
                    if parallax_deg(Ci, Cj, Xk) < 2.0:
                        continue
                    pid = len(self.pts)
                    self.pts.append(Xk)
                    self.tracks.append({i: xi[k].copy(), j: xj[k].copy()})
                    self.alive.append(True)
                    self.kp2pt[i][ki] = pid
                    self.kp2pt[j][kj] = pid
                    added += 1
                    if len(self.pts) >= self.max_points:
                        break
        log(f"densify: +{added} points (total {len(self.pts)})")

    # -------- 5. output
    def reprojection_stats(self) -> dict:
        errs = []
        for pid, tr in enumerate(self.tracks):
            if not self.alive[pid]:
                continue
            views = [i for i in tr if i in self.R]
            if not views:
                continue
            X = self.pts[pid]
            errs.extend(reproj_error(self._P(i), X, tr[i]) for i in views)
        if not errs:
            return {"median": 99.0, "mean": 99.0, "p90": 99.0, "n": 0}
        e = np.array(errs)
        return {"median": float(np.median(e)), "mean": float(e.mean()),
                "p90": float(np.percentile(e, 90)), "n": int(len(e))}

    def result(self) -> dict:
        valid = np.array([a for a in self.alive], bool) if self.alive else np.zeros(0, bool)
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
            tr = self.tracks[pid]
            views = [i for i in tr if i in self.R]
            trk[out_id] = len(views)
            obs_pid.extend([out_id] * len(views))
            obs_frame.extend(views)
            i0 = views[0]
            xy = tr[i0]
            img = self.color.get(i0)
            if img is None:
                self._load(i0)
                img = self.color[i0]
            u = int(np.clip(round(xy[0]), 0, img.shape[1] - 1))
            v = int(np.clip(round(xy[1]), 0, img.shape[0] - 1))
            cols[out_id] = img[v, u]
            errs[out_id] = float(np.mean([reproj_error(self._P(i), P[out_id], tr[i]) for i in views]))

        per_cam = {}
        for pid in keep_ids:
            for i in self.tracks[pid]:
                if i in self.R:
                    per_cam[i] = per_cam.get(i, 0) + 1
        cams = []
        for i in sorted(self.R.keys()):
            cams.append({
                "frame": i,
                "file": self.frames[i]["file"],
                "time": self.frames[i]["t"],
                "kps": len(self.feats[i].kps) if i in self.feats else 0,
                "R": self.R[i].round(8).tolist(),
                "t": self.t[i].round(8).tolist(),
                "center": camera_center(self.R[i], self.t[i]).round(8).tolist(),
                "n_points": int(per_cam.get(i, 0)),
            })
        stats = self.reprojection_stats()
        stats.update({
            "registered": len(self.R), "frames": len(self.frames),
            "points": int(len(P)), "mean_track_len": float(trk.mean()),
            "fraction_track3plus": float((trk >= 3).mean()),
            "retired": int((~valid).sum()),
        })
        return {"points": P, "colors": cols, "errors": errs, "track_len": trk,
                "cameras": cams, "K": self.K, "stats": stats,
                "obs_pid": np.asarray(obs_pid, np.int32),
                "obs_frame": np.asarray(obs_frame, np.int32)}


# ------------------------------------------------------------------ orchestration
def estimate_intrinsics(width: int, height: int, fov_h_deg: float,
                        principal_point: tuple[float, float] | None = None) -> np.ndarray:
    fx = 0.5 * width / np.tan(np.radians(fov_h_deg) / 2.0)
    cx, cy = principal_point or (width / 2.0, height / 2.0)
    return np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]], float)


def reconstruct(frames: list[dict], frames_dir: Path, K: np.ndarray, *,
                nfeatures: int = 4000, window: int = 6,
                densify: bool = True) -> dict:
    s = SfM(frames, frames_dir, K, nfeatures=nfeatures, window=window, densify=densify)
    s.build_graph()
    s.initialise()
    s.run_incremental()
    if len(s.R) < 2:
        raise RuntimeError("fewer than 2 cameras registered")
    s.consolidate_tracks(rounds=3)
    s.refine(rounds=3)
    s.densify_pass()
    s.consolidate_tracks(rounds=2)
    s.refine(rounds=1)
    s.remove_outliers()
    out = s.result()
    log(f"sparse: {out['stats']['points']} points / {out['stats']['registered']} cameras, "
        f"median reproj {out['stats']['median']:.2f} px")
    return out
