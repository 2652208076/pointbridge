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

## Reconstruction engines

| engine | what it is | benchmark (9×9×3 m room, 30 keyframes) |
|---|---|---|
| `colmap` | pycolmap incremental SfM with global bundle adjustment | 30/30 registered, **0.37 px** median reprojection, **5 mm** trajectory ATE |
| `native` | pure-numpy fallback (ratio matching, union-find tracks, incremental PnP, consistent triangulation, iterative trimming) | 0.70 px, 0.8–1.5 m ATE — no BA, so drift stays |
| `auto` (default) | COLMAP when importable, native otherwise, with automatic fallback on failure | |

## Calibration: only claims what it measures

- **Gravity** — average of all camera up vectors.
- **Floor** — repeated RANSAC, normal near gravity, cameras above it.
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

11 tools: `pb_run`, `pb_ingest`, `pb_reconstruct`, `pb_calibrate`, `pb_world_model`, `pb_export`, `pb_status`, `pb_query`, `pb_list_jobs`, `pb_demo`, `pb_bench`. `initialize` returns the workflow instructions; `tools/call` errors come back as `isError` text; all logging goes to stderr so stdout stays a clean JSON-RPC channel.

## Known limits

1. Sparse cloud, not dense MVS — low-texture floors often produce no points, hence `ground: unverified` is a normal outcome.
2. Object labels are size heuristics; adjacent boxes may merge into one cluster.
3. Monocular absolute scale has to come from outside (camera height, known dimension, explicit `--scale`). PointBridge will not pretend otherwise.
4. >100 keyframes: use `--engine colmap` with sequential matching.

MIT © 张亮
