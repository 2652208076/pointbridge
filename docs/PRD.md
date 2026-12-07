# PointBridge 产品说明（PRD）

版本 0.3.0 · 作者 张亮 · 2026-12-07

## 1. 一句话定义

把一段真实世界的视频，变成软件世界可以直接使用的三维场景：**点云是中间表示，标定是世界坐标系，世界模型是交付物，MCP 是让大模型自己开车的那把方向盘。**

## 2. 问题

真实世界到软件世界之间缺的不是"识别"，是"坐标"：

- 视频理解模型给标签，不给可测量的几何；
- 三维重建工具给点云，但不给"哪边是地、多大是 1 米、哪里能走"；
- 游戏/仿真/机器人工具要的是**栅格、轮廓、对象、可用空间**，不是一堆散点。

所以中间必须有一层：几何可信（重投影误差可查）、语义可用（有地、有墙、有物）、尺度可追溯（每个数字都能回答"你凭什么说是米"）。

## 3. 用户与场景

| 用户 | 要什么 | PointBridge 给什么 |
|---|---|---|
| 机器人/AGV 工程师 | 可通行区域、障碍物位置 | 占据栅格 + 净空查询 `q_clearance` |
| 数字孪生 / 施工核对 | 房间尺寸、地面轮廓、偏差 | 米制包围盒、地面多边形 GeoJSON、QA 报告 |
| 游戏 / 仿真场景搭建 | 直接能用的网格与点云 | PLY / OBJ / GLB + 单文件查看器 |
| AI Agent 开发者 | 能被模型逐步调用的原子能力 | 14 个 MCP 工具 + 等价 CLI |

## 4. 五阶段设计

| 阶段 | 模块 | 输出 | 失败时怎么办 |
|---|---|---|---|
| ingest | `videoio.py` | 关键帧、清晰度/位移打分、内参、丢弃原因 | 帧太少→降低 fps 或放宽运动阈值 |
| reconstruct | `slam.py` / `engine_colmap.py` / `chunked.py` / `loop.py` / `loopgraph.py` / `fusion.py` / `gba.py` / `dense.py`（合并后全局补点，亚像素角点，基线自适应配对，12 万点上限） / `clean.py` | 相机位姿、稀疏点云、重投影误差、轨迹、回环约束与闭合残差、跨窗口 Sim3 边、合并后点融合（有界高斯-牛顿重解 + 位移上限）+ 全局位姿精修（点不动、只动相机，1% 增益门槛） | COLMAP 失败自动降级到 native；无回环时门禁记 n/a；单帧 PnP 拒绝成边 |
| calibrate | `calibrate.py` | 重力、地面、原点、尺度、世界变换 | 地面不可验证→单位退回 scene-unit 并告警；地面层可观测性（core_frac / peak_ratio / coverage），不可测时 ground_rms 判 n/a |
| world_model | `world.py` | 占据栅格、地面轮廓、对象簇、轨迹 | 对象过碎→调 `--cluster-eps` |
| export | `export.py` / `viewer.py` | PLY/OBJ/GLB/GeoJSON/CSV、HTML、QA | 网格失败→仍保留点云交付 |

关键约定：

- **阶段可独立重跑**。manifest 记录 `params / at / ms / outputs / stale`，重跑上游把下游标 stale。
- **每个阶段都能单独暴露成 MCP 工具**，模型可以只重跑 `world_model` 而不重跑 COLMAP。
- **所有中间结果落盘**（JSON + NPZ），没有任何"只在内存里"的状态。

## 5. 数据模型

世界坐标系：X 右、Y 前、Z 上，右手系；原点在轨迹质心正下方地面；Y 朝向保留重建的任意 heading（不做强制对齐，但 `extent_oriented_m` 用最小面积矩形给出与户型图可比的数字）。

`world/world.json` 顶层结构：

```json
{
  "schema": "pointbridge.world/1",
  "frame": {"convention": "...", "origin": "...", "units": "m"},
  "calibration": {"gravity": {...}, "scale": {...}, "transform": {...}},
  "intrinsics": {"width": 960, "height": 540, "K": [[...]]},
  "layers": {
    "points": {"file": "world/points.npz", "count": 14308},
    "occupancy": {"voxel_m": 0.1, "shape": [114,102,33], "origin": [...]},
    "floor_plan": {"area": 84.31, "polygon": [[x,y],...]},
    "objects": [{"id": 3, "label": "table-or-desk", "label_confidence": 0.6, "centroid": [...], "bbox": {...}}],
    "trajectory": [{"frame": 0, "time": 0.0, "center": [...], "yaw_deg": 12.3}]
  },
  "stats": {"extent_m": [...], "extent_oriented_m": [...], "floor_area_m2": 84.31, ...}
}
```

## 6. 验收标准（可量化）

合成基准（9×9×3 m 房间、3 个箱子、250° 弧线、30 关键帧）：

| 指标 | native | COLMAP |
|---|---|---|
| 注册帧 | 30/30 | 30/30 |
| 中位重投影 | 0.70 px | 0.37 px |
| 平均轨迹长度 | 2.5 | 6.2 |
| 轨迹 ATE | 0.8–1.5 m | **0.005 m** |
| 地面面积（真值 ≈ 85 m²） | 视点云而定 | 84.3 m² |
| 定向包围盒（真值 9×9×3） | 偏大 | 9.35 × 9.30 × 2.55 |

其他验收：

- `pbridge info` / `status` / `query` 在任意阶段中断后仍能给出可解释的状态；
- QA 报告对"未验证地面""未锚定尺度"必须显式降级，不允许用 0 冒充测量值；
- MCP `initialize → tools/list → tools/call` 全链路可跑通，stdout 不被日志污染。

- **资源预算（v0.14.0 起）**：低配档（`--low`）单作业平均占用 ≤ 2 个逻辑核、峰值 RSS ≤ 2.5 GB，墙钟不超过 `--fast` 的 1.2×；交付档（`--low --densify`）点密度 ≥ 300 /m² 且仍满足上述占用上限。资源读不到（无权限钉核）时必须在日志里显式降级，不得静默假装成功。

## 7. 不做的事

- 不做稠密 MVS（点云密度由稀疏点 + 可选网格化承担）；
- 不做语义分割/目标检测（标签只是尺寸启发式，接口留给外部模型）；
- 不做多段视频拼接（单序列输入，多序列需上层合并）；
- 不做实时 SLAM（面向离线、可复现的作业流程）。

## 8. 演进路线

1. **多序列合并**：按共视相机位姿把多段视频对齐到同一世界（`pbridge merge`）；
2. **外部语义注入**：允许模型回写 `objects[].label`（带 provenance），保留几何与语义两条独立审计线；
3. **稠密化**：接入 MVS 或单目深度先验，专门为"点云采不到地板"这个问题补洞；
4. **航线规划**：在占据栅格上直接出可通行路径（`pb_query action=path` 已是雏形）。
