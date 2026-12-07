# PointBridge

[中文](README.md) · English

**Video → point cloud → a world you can actually use.**

PointBridge treats the point cloud as the intermediate representation between the physical world and software. Feed it a hand-held clip; get back a metric-calibrated 3D scene with an occupancy grid, a floor plan and an object inventory — renderable, queryable, and callable by an LLM.

Two front doors, same semantics:

- **CLI** (`pbridge`) — one command for the whole chain, or stage by stage;
- **MCP** (stdio JSON-RPC 2.0) — an agent decides which stage to run, what to change, what to read.

```text
ingest ──▶ reconstruct ──▶ calibrate ──▶ world_model ──▶ export
keyframes     poses + cloud    gravity/floor/scale   occupancy/plan/objects   PLY/OBJ/GLB/GeoJSON/HTML + QA
```

Every stage writes its own JSON/NPZ and records parameters, timing and a `stale` flag in `manifest.json`. Re-running an early stage marks downstream stages stale, so an old world model can never masquerade as a fresh one.

## Install

```bash
pip install -e .                 # numpy / opencv-python-headless / scipy / scikit-image
pip install -e ".[colmap]"       # optional: pycolmap, bundle-adjusted reconstruction
```

Python ≥ 3.10.

## Thirty seconds

```bash
pbridge demo -o ./demo --frames 40                          # synthetic room + ground truth + scoring
pbridge run clip.mp4 ./job --engine colmap --cam-height 1.45 --voxel 0.08
pbridge query ./job --action clearance --a 0 0 0.6 --b 3 3 0.6
```

Output layout:

```
job/
├── stage1_ingest.json      keyframes, intrinsics, reject reasons
├── sparse/                 poses, cloud, engine info
├── calib/                  calibration report + world-frame cloud/cameras
├── world/world.json        occupancy, floor plan, objects, trajectory
├── export/                 scene.ply | scene.obj | scene_mesh.glb | scene_points.glb
├── view/scene_viewer.html  single-file WebGL viewer, zero external deps
└── report/qa.json|qa.md    pass / warn / fail with per-check values
```

## Making it run on a normal laptop: budget, core pinning, time dilation

The old default assumed an idle workstation. On a 15.4 GB / 20-core laptop a single 60-frame job peaked at **7.2 GB and averaged 9.43 cores**, and a three-way batch died after eight minutes. Three profiles make that a parameter:

```bash
pbridge run clip.mp4 ./job --low                # 640 px / densified / pinned to 2 cores / 2 s idle between stages
pbridge run clip.mp4 ./job --low --no-densify   # preview only: 57 pts/m2
pbridge run clip.mp4 ./job --threads 6          # just cap the cores
pbridge batch a.mp4 b.mp4 c.mp4 -o ./jobs --low # serial, failure-isolated, job-level resume
```

| profile | frames | points | density /m2 | wall | avg cores | peak RSS |
|---|---|---|---|---|---|---|
| `--fast` (old behaviour) | 30 | 82,797 | 501 | 79.5 s | 9.43 | 7.2 GB |
| `--profile balanced` (default) | 30 | 83,052 | 513 | 134.3 s | 3.14 | 6.4 GB |
| `--low` (densified by default) | 30 | 50,319 | 309 | 82.2 s | 1.50 | 1.8 GB |
| `--low --no-densify` (preview) | 30 | 9,294 | 57 | 72.3 s | 1.54 | 1.8 GB |
| `--low --proc-max-dim 720` | 30 | 59,879 | 381 | 122.8 s | 1.58 | 2.9 GB |

Two things worth knowing:

- **Setting `OMP_NUM_THREADS` alone does nothing here.** COLMAP builds its own SIFT matcher pool from `hardware_concurrency`; the real lever is process affinity (`--threads N` pins cores *and* caps threads).
- **Time dilation is accounted for**: `summary.pace = {"dilate_s": 2.0, "ticks": 4, "slept_s": 8.0}`. 8 of the 72.3 s in the low profile are deliberate idle, traded for a flat CPU curve.

## Reconstruction engines

| engine | what it is | benchmark (9×9×3 m room, 30 keyframes) |
|---|---|---|
| `colmap` | pycolmap incremental SfM with global bundle adjustment | 30/30 registered, **0.37 px** median reprojection, **5 mm** trajectory ATE |
| `native` | pure-numpy fallback (ratio matching, union-find tracks, incremental PnP, consistent triangulation, iterative trimming) | 0.70 px, 0.8–1.5 m ATE — no BA, so drift stays |
| `auto` (default) | COLMAP when importable, native otherwise, with automatic fallback on failure | |

## Long videos: chunked reconstruction

A single incremental run collapses on hundreds of frames (the 120-frame benchmark died at image 105 in mapping), so long sequences go through overlapping windows:

```bash
pbridge run scan.mp4 job/scan --engine colmap --chunk 45 --chunk-overlap 15
```

Each window is reconstructed on its own, then placed by solving rotation from the camera orientations of the overlap frames, scale from baseline-length ratios, and translation from centroid differences; a window whose overlap residual exceeds 8% of the scene extent is dropped whole. The merge voxel-dedupes points, dedupes cameras by frame, and runs an outlier clean-up. Chunk models are cached and reused, so a crash no longer costs the whole run.

Chunks are not just chained: any two sharing >=4 registered frames form a graph edge, a spanning tree seeds the placements, then every chunk is re-solved against *all* its neighbours (Gauss-Seidel, 8 passes) so error spreads over the graph instead of accumulating layer by layer. Each edge is gated separately; a chunk whose best edge residual exceeds 8% is dropped.

120-frame benchmark: 4/4 windows aligned (edge residuals 0.1% / 0.1% / 0.3% of scene extent), 120/120 cameras, 0.49 px median reprojection, 0.0117 m trajectory ATE.

## Loop closure: coming back has to be provable

Sequential matching only pairs frames adjacent in time. Walking a lap around a table, or turning back at the end of a corridor, produces frame pairs that are far apart in time but nearly identical in view — sequential matching never pairs them, so the strongest closing constraint is missing from the pose graph.

`--loop` (on by default) adds three steps per window:

1. coarse global descriptors (32x24 grayscale thumbnails, mean-subtracted, unit norm) rank far-apart candidates by cosine similarity; anything closer than `--loop-min-gap` (default 12 frames) is excluded;
2. the threshold is not absolute: it is the median similarity to the +/-1/+/-2 temporal neighbours, lowered slightly. Slow walking still overlaps ~70% after 12 frames, and that steady overlap must not masquerade as a revisit;
3. candidates go through ORB + Hamming ratio + fundamental-matrix RANSAC; survivors are written into COLMAP's match list and take part in triangulation and bundle adjustment.

Acceptance is an epipolar residual: rebuild the epipolar geometry these two poses imply and measure how far the matched points sit from it. Self-consistent poses give feature-noise numbers; drift gives tens of pixels. Gate: `loop_closure_px <= 6`; single-pass footage with no revisit reports `n/a` and is not failed for that.

Synthetic closed-loop benchmark (60 frames, two laps of 30 frames, the same spot reappears after 30 frames), A/B with the loop pairs as the only variable:

| metric | sequential only | + loop pairs |
|---|---|---|
| registered frames | 60/60 | 60/60 |
| median reprojection | 0.42 px | 0.48 px |
| triangulated points | 27,539 | 30,181 |
| ATE (RMSE) | 0.0090 m | **0.0043 m** |
| ATE (max) | 0.0473 m | **0.0144 m** |
| worst closure error | 0.049 m | **0.014 m** |

49.1 m of trajectory over two laps: loop closure cuts the worst closure error from 4.9 cm to 1.4 cm and triangulates 2,642 additional points. Reproduce with `python scripts/bench_loop.py --job <job> --gt gt.json`.

The same clip through the chunked pipeline (`--chunk 45 --chunk-overlap 15`): ATE RMSE 0.0109 -> 0.0056 m, worst ATE 0.0337 -> 0.0211 m, chunk edge residual 0.11% -> 0.06%; both arms miss the same two gates (point density, ground rms), so loop closure only moved pose consistency and nothing else.

Audit without rebuilding: `pbridge loop <job>` scans the whole sequence (including revisits across windows) and reports candidates, verified pairs, median/worst epipolar residual, and how many constraints were actually used at reconstruction time. MCP tool: `pb_loop`.

## Loop edges across windows: a graph edge without shared frames

Chunk edges normally come from shared frames. Overlap 15 frames and neighbours connect; set the overlap to 0 (strict slicing, or a few dropped frames in the middle) and the graph falls apart: BFS grows out of window 0 only, and every other window is dropped as "no shared frames" — even when it filmed the same room.

The fix is to make the loop pair itself the edge, and estimate the Sim3 that the missing overlap would have given you:

1. For a cross-window pair (i in A, j in B), take the 3D points that were **already triangulated** at frame i in A and associate them to the observations of frame j in B by pixel proximity (<= 3.5 px).
2. Run `solvePnPRansac` on those 3D-2D pairs to get frame j's pose in A's frame, keeping it only with >= 14 inliers.
3. A single frame gives rotation and direction but **no scale** — at least 2 pinned frames are required, with scale = median baseline ratio. Fewer than that and the estimator returns `None`: better a missing edge than a fabricated one.

In the pose graph the edge enters as a set of pseudo-shared frames: `from_a = s * (R @ c_local) + t` pushes that frame's world position out of the A side, `s_j * (P_j @ from_a) + t_j` pushes it out of the B side, and the difference is the edge residual. Loop and shared-frame edges are therefore measured on the same scale, and an edge over 8% of the scene extent still disqualifies a whole window.

> Rotation sign trap: with `X_a = s R X_b + t` the camera attitudes satisfy `R_jA = R_jB R^T`, hence `R = R_jA^T R_jB`. Writing `R_jA R_jB^T` flips the direction — it shows up as a 34.38 deg error in the unit test (exactly 2 theta), and `tests/test_loopgraph.py` now pins it down.

Measured on a 60-frame, two-lap, 49.1 m loop with `--chunk 30 --chunk-overlap 0`, so the two windows share **no frames at all**:

| metric | loop off | loop on (cross-window edge) |
|---|---|---|
| registered frames | 30/60 | **60/60** |
| trajectory covered | 28.25 m | **57.24 m** |
| ATE (RMSE, sim3) | — (half a loop only) | **0.0112 m** (max 0.0233 m) |
| cross-window edges | 0 | 1, 30 frames pinned by PnP |
| edge scale | — | 0.992 (1.7% spread) |
| edge residual | — | 0.0% after 8 passes |
| loop epipolar residual | n/a | 1.12 px (p90 1.43, worst 1.98) |
| QA verdict | **fail** (50% registered) | warn (only point density 64/m2 and ground rms 0.126 m) |

The two arms differ in exactly one thing — whether the second lap can be pulled back. Without the loop edge the second lap is discarded and QA fails outright; with it the 49.09 m loop is recovered to a 1.12 cm ATE.

```bash
pbridge run loop_scene.mp4 -o job --chunk 30 --chunk-overlap 0 --cam-height 1.45
pbridge run loop_scene.mp4 -o job_ctrl --chunk 30 --chunk-overlap 0 --cam-height 1.45 --no-loop
```

## Multiple windows: every edge may be fine and the loop still not close

With three or more windows the edges form triangles. Each edge is estimated independently — shared frames for overlap edges, PnP for loop edges — and each one can look acceptable on its own while the cycle is what actually breaks: an edge whose scale is off by 5% raises all three residuals and none of them looks like the clear culprit.

So the graph gets one cycle check: walking the triangle should bring you back to where you started — scale at 1, rotation at identity, translation at 0. All three must pass, gate `loop_cycle` (scale <= 3%, rotation <= 2 deg, translation <= 4% normalised). If it fails, the most suspicious edge is dropped and the graph is rebuilt once; the removal is recorded in `chunked.loop_cycle.pruned`.

Cycles are not limited to triangles: `find_cycles` enumerates every simple cycle up to 10 windows, so a five-window ring is checked too.

One limitation has to be stated plainly: **a pure scale error is symmetric on a triangle** — all three edges deviate identically, so geometry alone cannot say which one is wrong. "Most suspicious" ranks geometry, the edge's own self-consistency (PnP scale spread) and a **redundancy penalty**; it is a best guess, not a verdict. The redundancy term exists for a specific trap: an edge pinned by only 2 frames has a single baseline, so its scale "spread" is exactly 0 — it looks perfect and is the least trustworthy edge in the graph.

Five windows (`--chunk 12 --chunk-overlap 0`, 60 frames, no shared frames) hit exactly that trap:

| stage | what happened |
|---|---|
| edges | 6 PnP edges (8/7/2/9/7/8 pinned frames); edge 0<->4 had just 2 frames and a 0.0% spread |
| first verdict | triangle 0-2-4 off by **5.968%** in scale; ranking by spread alone blamed 0<->2 |
| after the penalty | blamed **0<->4** (2 frames, conf = 0) and removed it |
| after pruning | one 5-node ring left, [0,2,4,1,3]: scale **0.208%**, rotation **0.365 deg**, translation 1.504% |

Final five-window result: 60/60 registered, median reprojection 0.21 px, 13,922 points, loop epipolar residual 0.5 px; 15 gates, only point density and ground rms missed.

**But there is a price for slicing this fine**: the shape is right while the *metric scale* drifts. On the same clip the rigid ATE (no scale fit) is **2.15 m** and only drops to **7.3 cm** when scale is fitted; the three-window run's rigid ATE is **0.096 m**. More windows and more pruned edges means more room for global scale to wander. Practically: keep windows at 30-45 frames; use very fine slicing to answer "does it connect", not to quote metric sizes.

(v0.10.0 correction: that 2.15 m was in *scene units*, not metres. What actually happens is that camera-height anchoring inflates the whole map by 17%, while the floor plane itself is only good to about ±14% — see the next section.)

Measured on the same 60-frame two-lap clip sliced into three windows with `--chunk 20 --chunk-overlap 0`, so **no window shares a single frame with another**:

| metric | value |
|---|---|
| graph | 3 windows, 0 shared-frame edges, 3 cross-window loop edges (12/14/12 frames pinned by PnP) |
| edge scales | 0.924 (spread 2.9%) / 0.983 (2.1%) / 1.069 (**13.1%**) |
| cycle closure | scale **0.471%**, rotation **0.912 deg**, translation 1.526% -> consistent, nothing pruned |
| registered frames | **60/60** |
| median reprojection | 0.22 px (worst frame p90 0.82 px) |
| sparse cloud | 11,443 points |
| edge residual | worst 1.5% (that 13.1%-spread weak edge) |
| loop epipolar residual | 2.4 px (p90 4.15, worst 5.4) |
| gates | 15 checks; only point density 75/m2 and ground rms 0.113 m missed (flat synthetic floor, as before) |

Note that 13.1%-spread edge: it looks suspicious on its own, yet the loop closes to 0.471% because the other two hold it in place — exactly the information a per-edge check cannot give you.

```bash
pbridge run loop_scene.mp4 -o job --chunk 20 --chunk-overlap 0 --cam-height 1.45
```

## After the merge: a global pose refinement that must earn its keep

Merged windows agree on where the cameras are, which is not the same as every pixel agreeing with every point. So the merge is followed by a global refinement that **keeps the points and moves only the cameras**: points fixed, 6 dof per frame, minimising reprojection over all observations. Rotation is parameterised as a left increment (`R <- Exp(dw) R`), which makes the Jacobian analytic and the normal equations `6 x frames` — independent of the point count.

The important part is the **adoption threshold**: the pose set is replaced only when the median reprojection drops by at least 1%. That threshold was measured, not guessed:

| job | observations | median before -> after | gain | adopted | ATE (scale fitted) |
|---|---|---|---|---|---|
| five windows of 12 (60 frames, two laps) | 101,261 | 0.892 -> 0.879 px | **1.48%** | yes (510 ms / 2 iters) | **4.20 cm** |
| four windows of 45 (120 frames) | 314,583 | 1.064 -> 1.063 px | 0.02% | **no** | stays 1.17 cm (forcing it gives 1.23 cm) |

The reason is plain: per-observation localisation noise is already around 2.6 px, while the per-frame systematic offset is only 0.1-0.4 px. The poses sit right on that noise floor, so further tweaking trades noise for noise. This release prefers to report "not much left to fix" over turning a fraction of a percent into a headline.

`--no-global-ba` turns it off; the report always states the before/after median, the gain and whether it was adopted.

## Point fusion after the merge: making the two copies agree

There is one step before the pose refinement that is easy to skip. In overlap and revisit regions the same physical point is reconstructed twice, a few centimetres apart. Voxel dedup collapses both copies into one "representative" point, which of course only fits its own observations — so the other window's observations are forced onto a point that is not where they saw it, adding 1-4 px of reprojection out of nowhere. That is a *point* error, not a pose error, so moving the cameras can only split the difference.

So the merge is followed by a **re-solve**: using the merged poses, every point is re-solved from all of its observations at once. No points are added or removed, and a point is only replaced when its median improves by at least 10%.

| job | merge median (before -> after) | gain | points moved | time |
|---|---|---|---|---|
| five windows of 12 (60 frames, two laps) | **1.614 -> 0.892 px** | -44.7% | 5,555 / 14,127 | 7.4 s |
| four windows of 45 (120 frames) | **2.603 -> 1.064 px** | -59.1% | 8,431 / 20,979 | 11.9 s |

**Why not DLT.** The first version used weighted DLT and took the five-window job from 1.9 px to 0.9 px, which looked perfect; the 120-frame job exposed it. Neighbouring windows have almost no baseline, so DLT has almost no constraint along the viewing ray and points slide away — 5.3 scene units in the worst case. Those slid points went with the thin floor slab into the neighbour filter, the floor failed its 5% inlier gate and metric calibration silently degraded to "uncalibrated". In other words: **the fusion itself broke the calibration.**

It is now a 3-variable Gauss-Newton started from the old position, with a backtracking line search (a step must actually reduce the cost), weak damping (the degenerate direction stays put), and a displacement cap (0.4% of the cloud diagonal, at least 0.05 su). Anything beyond the cap is left exactly where it was: under a narrow baseline such a jump is almost certainly a slide along the ray. The "kept in place" counts above are what that cap stopped (2,954 points and 6,063 points respectively).

That is why the ATE moved too: five windows went **7.18 -> 4.20 cm** (v0.10.0 was 7.18 cm; the DLT version of v0.11.0 regressed to 7.32 cm). With the points aligned there is room for the poses, and the 1.48% gain finally cleared the threshold.

The floor gate also changed from "5% inliers" to "2% and at least 200 points": in a single-pass sparse cloud the floor is only 2-3% of the points, and the 5% line had been tuned on revisit-heavy footage. With that, the 120-frame job anchors again (2,538.6 su of camera height = 1.45 m, scale 0.5712) and moves from FAIL back to WARN.

QA gate 16, `chunk_merge_reproj` (<= 1.5 px), measures exactly this layer. None of the previous 15 gates could see "the merge bent the points" — the per-chunk COLMAP figure of 0.23 px made everything look fine.

## Making the cloud thicker: why densification has to happen after the merge

Sparse SfM keeps only features that track across many frames, so low-texture walls and floors barely get any points and the model comes out as a wireframe. `dense.py` fills that in with geometrically constrained two-view triangulation from known poses: corner detection, ORB matching (ratio test plus one-to-one), triangulation, chi-square / parallax / positive-depth filtering, two-view NCC plus a third-view check, then voxel dedup.

Where it runs matters. **Do not densify per chunk**: a chunk is 12 frames with no shared frames, which yields 58 pairs and 1,752 points — 12% of the global cloud. The same material densified once against the merged poses gives twice the pairs and 88,674 points. So `chunked` no longer densifies; it happens once, after the merge.

Three details decide whether that yield is actually realised:

- **Do not use `max-min` for the scene scale**: one or two ghost points triple the bounding box, which breaks both the baseline gate and the voxel size, and costs an order of magnitude in yield (1,752 vs 88,674). Use the 2-98 percentile span.
- **Pick partners by baseline, not by "next two frames"**: slow single-pass footage moves 0.3 su per frame, so a fixed next-two-frames rule is wiped out by the `0.02·diag` gate and the 120-frame job produced exactly zero points. Scan up to 8 frames ahead and take the first three with enough baseline.
- **Corners must be refined to subpixel** (`cornerSubPix`): an integer-pixel error turns straight into a depth error.

| job | points added | cloud after clean | density |
|---|---|---|---|
| `job_f_ring`, five windows of 12 | +95,857 | 101,403 (was 14,075) | 89 -> **616 /m2** |
| `job_cc4`, four windows of 45 | +120,276 (hit the 120k cap) | 121,912 (was 17,856) | 106 -> **1550 /m2** |

Densification does not touch poses, so the ATE is unchanged (4.20 cm / 1.17 cm); it only makes the cloud thick enough for the world model to measure floors and outlines.

## The floor: locating the plane is not the same as measuring its flatness

`ground_rms` was the one red light (0.12 m against a 0.05 m gate). The previous release blamed it on depth noise at range; this release measured it and found something simpler: **the floor has no points at all.**

In the test scene the floor is a pure black, untextured plane. Feature-based methods cannot triangulate it, dense matching cannot fill it in, so the "ground inliers" are really the bottoms of wall feet and table legs - their thickness is triangulation noise, not floor relief. Mixing the two into one rms invites the reader to think the floor was measured badly.

`calibrate` now decides this explicitly, with three criteria normalised by camera height:

| criterion | meaning | five windows | 120 frames | a real floor |
|---|---|---|---|---|
| `core_frac` | points within +-0.035h over points within +-0.21h | 0.157 | 0.185 | > 0.4 |
| `peak_ratio` | areal density in the band over the two-band width above it | 1.79 | 2.07 | > 3 |
| `coverage` | share of XY cells the band actually hits | 0.152 | 0.160 | > 0.3 |

All three miss, so `floor_layer.observable = false` and QA stops printing a fake rms:

- `ground_observable` = `no` (this is the check that needs attention - the scene does not support the measurement);
- `ground_rms_m` = `n/a`, annotated "this slab holds structure bottoms, not floor points";
- the plane itself stays `ransac-plane`: **the plane is right** (every wall foot sits on it, 8,249 points, 0.25 deg tilt). What is wrong is the step from "plane located" to "floor flatness measured".

To actually measure floor flatness, either give the floor texture or change method (MVS, or a plane prior with multi-view consistency). Neither is inside what feature-based densification can do, so the honest answer is "not measurable here", not "0.12 m, failing".

## Calibration: only claims what it measures

- **Gravity** — average of all camera up vectors.
- **Floor** — seeded from the low end of the height distribution, refined by SVD and by its own inliers, then the *lowest* sufficiently large candidate wins (a desk is horizontal too, but it is not the floor).
- **Scale** — `--cam-height` only counts when the floor was *verified*. Otherwise the height is measured against a guessed floor, which is circular; units stay `scene-unit`, QA says so, and you pin the scale with `--scale <metres per unit>`.

World frame: X right, Y forward, Z up, origin on the ground under the trajectory centroid.

## What the world model contains

- **Occupancy** — point voting plus free-space carving along every camera ray.
- **Floor plan** — convex hull of vertical structure points, Douglas-Peucker simplified, area + polygon.
- **Objects** — KD-tree radius clusters with size heuristics (`wall-or-panel`, `table-or-desk`, `chair-or-stool`, `ground-patch`, `unknown-cluster`), each carrying `label_confidence` and an explicit note that this is geometry, not a learned classifier.

## MCP

```json
{"mcpServers": {"pointbridge": {"command": "pbridge", "args": ["mcp"]}}}
```

14 tools: `pb_run`, `pb_ingest`, `pb_reconstruct`, `pb_calibrate`, `pb_world_model`, `pb_export`, `pb_qa`, `pb_report`, `pb_loop`, `pb_status`, `pb_query`, `pb_list_jobs`, `pb_demo`, `pb_bench`. `initialize` returns the workflow instructions; `tools/call` errors come back as `isError` text; all logging goes to stderr so stdout stays a clean JSON-RPC channel.

## Known limits

1. Sparse cloud, not dense MVS — low-texture floors often produce no points, hence `ground: unverified` is a normal outcome.
2. Object labels are size heuristics; adjacent boxes may merge into one cluster.
3. Monocular absolute scale has to come from outside (camera height, known dimension, explicit `--scale`). PointBridge will not pretend otherwise.
4. >100 keyframes: `--engine colmap --chunk`; single-pass mapping and the native engine both fall over at that size.
5. The 150 pts/m² density gate is unstable in sparse mode (216 at true scale but 107 at the camera-height scale, 120 frames). Enable `--dense-features` for the CPU semi-dense pass to pass reliably.
6. Deriving metric scale from camera height carries ~17% error (0.570 vs the true 0.489 m/unit at 120 frames; `bench` reconstructs a similarity scale of 0.858, consistent with exactly that). Use `--ref-distance --ref-points` when it matters.

MIT © 张亮
