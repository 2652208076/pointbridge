# PointBridge

中文 · [English](README.en.md)

**视频 → 点云 → 可用的世界模型。** PointBridge 用点云作为"真实世界"与"软件世界"之间的中间表示：一段手持视频进去，出来的是带米制标定、占据栅格、地面轮廓和对象清单的三维场景，可以直接被渲染、被查询、被大模型调用。

它有两个入口，语义完全一致：

- **CLI**（`pbridge`）：一条命令跑完整链路，或按阶段单独调试；
- **MCP**（stdio JSON-RPC 2.0）：AI 大模型可以自己决定跑哪一步、改什么参数、拿什么结果。

---

## 为什么需要它

普通视频理解模型给你的是"标签 + 描述"，不是几何。真正要落到机器人导航、施工核对、游戏场景搭建、数字孪生这类任务上，需要的是**可度量、可查询、可复现**的世界表示。PointBridge 把这条链路拆成五个可独立验证的阶段，每一阶段都落盘、都有 manifest、都能被打分：

```
ingest ──▶ reconstruct ──▶ calibrate ──▶ world_model ──▶ export
视频解码      稀疏重建        重力/地面/尺度     占据+轮廓+对象      PLY/OBJ/GLB/GeoJSON/HTML
关键帧筛选    相机位姿+点云    米制标定          世界模型           QA 报告
```

每个阶段的输入输出都是磁盘上的 JSON/NPZ，所以可以只重跑坏掉的那一段；重跑早期阶段会把后面的阶段自动标记 `stale`，避免拿着旧世界模型当新结果。

## 安装

```bash
pip install -e .                 # 核心依赖：numpy / opencv-python-headless / scipy / scikit-image
pip install -e ".[colmap]"       # 可选：pycolmap，用 COLMAP 做带光束法平差的重建
```

需要 Python ≥ 3.10。`ffmpeg` 不是必需的（OpenCV 自带解码），但如果视频编码 OpenCV 解不开，走系统 ffmpeg。

## 30 秒上手

```bash
pbridge demo -o ./demo --frames 40         # 生成合成房间视频 + 真值，并跑完整链路
pbridge run my_clip.mp4 ./job --engine colmap --cam-height 1.45 --voxel 0.08
```

第二条命令会产出：

```
job/
├── stage1_ingest.json          # 关键帧、内参、丢弃原因
├── sparse/                     # 位姿 + 点云 + 内参 + 引擎信息
├── calib/                      # 标定报告 + 世界坐标系下的点云/相机
├── world/world.json            # 世界模型：占据栅格、地面轮廓、对象、轨迹
├── export/scene.ply|obj|glb    # 点云与网格
├── view/scene_viewer.html      # 单文件 WebGL 查看器（离线可开）
└── report/qa.json|qa.md        # 质量报告，pass/warn/fail
```

## 命令一览

| 命令 | 作用 |
|---|---|
| `pbridge info` | 版本、能力、可用引擎 |
| `pbridge run <video> <job>` | 五阶段一条龙 |
| `pbridge ingest <video> -o <job>` | 只做关键帧与内参 |
| `pbridge reconstruct <job> --engine colmap` | 只做重建 |
| `pbridge calibrate <job> --cam-height 1.45` | 只做标定 |
| `pbridge world <job> --voxel 0.08` | 只做世界模型 |
| `pbridge export <job>` | 只做导出（PLY/OBJ/GLB/LAS/GeoJSON）+ 查看器 + QA |
| `pbridge qa <job> --strict` | 只跑质量门禁，不合规退出码 2 |
| `pbridge report <job>` | 生成单页验收报告 `report/report.html` |
| `pbridge loop <job>` | 回环审计：扫全序列找重访帧对，量极线残差（不重跑几何） |
| `pbridge status <job>` | 阶段状态、耗时、是否 stale |
| `pbridge query <job> --action summary\|objects\|height\|clearance\|path` | 查询世界模型 |
| `pbridge bench <job> --gt gt.json` | 与真值比 ATE |
| `pbridge mcp` | 启动 MCP 服务（stdio） |

所有命令都支持 `--json`，输出稳定结构，方便脚本或模型解析。

## 两个重建引擎

- `--engine colmap`：pycolmap 的增量式 SfM，带全局光束法平差。合成基准上 30 关键帧、平均重投影 0.37 px、轨迹 ATE 约 **5 mm**（0.03% 轨迹长度）。
- `--engine native`：纯 numpy 实现（成对匹配 + union-find 轨迹 + 增量 PnP + 一致性三角化 + 迭代裁剪），无任何原生依赖，没有 BA，同一基准上 ATE 约 0.8–1.5 m。
- `--engine auto`（默认）：装了 pycolmap 就用 COLMAP，否则退回 native。COLMAP 失败会记日志并自动降级，不会让整条链路断掉。

## 长视频：分块重建

单趟增量重建在数百帧上会失控（实测 120 帧单趟跑到第 105 帧进程直接退出），所以长视频走重叠分块：

```bash
pbridge run scan.mp4 job/scan --engine colmap --chunk 45 --chunk-overlap 15
```

每一块独立重建，再按重叠帧的相机朝向解相对旋转、基线长度比解尺度、质心差解平移，块间残差超过 8% 就整块丢弃；合并后体素去重、按帧去重相机、再做一遍离群清理。块模型落盘后会复用，崩了重跑不用重新等。

块不是简单串链：任意两块只要共享 ≥4 个注册帧就形成一条边，生成树给初值后每块对着**所有**邻居重解相似位姿（Gauss-Seidel，8 轮），误差摊到整张图上而不是逐层累加；每条边单独验收残差，超 8% 的块整块剔除。

120 帧合成基准实测：4 窗全部对齐（边残差 0.1%/0.1%/0.3% 占场景跨度）、120/120 相机、中位重投影 0.49 px、轨迹 ATE 0.0117 m。

## 回环闭合：绕回来这件事要能验证

顺序匹配只看时间相邻的帧。绕桌一圈回到起点、走廊尽头掉头回看，这类帧对在时间上隔得远、几何上几乎重合，顺序匹配永远配不上——位姿图里少掉的正是最强的那条闭合约束。

`--loop`（默认开）在每个块里补三步：

1. 缩略灰度描述子（32×24，去均值单位化）按余弦相似度找远邻候选，时间间隔小于 `--loop-min-gap`（默认 12 帧）的直接排除；
2. 阈值不是绝对值，而是"该帧与 ±1/±2 邻帧相似度的中位数"再压低一点——慢速行走时隔 12 帧仍然重叠七成，这类"稳定重叠"不能被冒充成"回到原地"；
3. 候选过一遍 ORB + 汉明比率 + 基础矩阵 RANSAC，只有内点够多的才算回环；验过的对子写进 COLMAP 的 match_list，参与三角化和 bundle adjustment。

验收用极线残差：用重建出的位姿反推这对帧应有的极线几何，量匹配点偏离极线多远。位姿自洽时是特征噪声量级，漂了就是几十像素。门禁 `loop_closure_px ≤ 6`；单向拍摄没有回环时记为 `n/a`，不因为"没回环"判失败。

合成闭环基准（60 帧、两圈、每圈 30 帧，同一点在 30 帧后重现）A/B 实测，唯一变量是有没有回环对：

| 指标 | 仅顺序匹配 | + 回环对 |
|---|---|---|
| 注册帧 | 60/60 | 60/60 |
| 中位重投影 | 0.42 px | 0.48 px |
| 三角化点数 | 27,539 | 30,181 |
| ATE(RMSE) | 0.0090 m | **0.0043 m** |
| ATE(最大) | 0.0473 m | **0.0144 m** |
| 闭合误差(最差) | 0.049 m | **0.014 m** |

轨迹 49.1 m 跑两圈，回环把最难看的闭合误差从 4.9 cm 压到 1.4 cm，同时多三角化 2,642 个点。复现：`python scripts/bench_loop.py --job <job> --gt gt.json`。

同一段视频走分块全链路（`--chunk 45 --chunk-overlap 15`）时，开/关回环的差别是：ATE RMSE 0.0109 → 0.0056 m、最大误差 0.0337 → 0.0211 m、块间边残差 0.11% → 0.06%，两路门禁都只卡同样的两项（点密度、地面 rms），说明回环只动位姿一致性、没有动别的。

审计命令：`pbridge loop <job>` 扫全序列（包括跨窗口的重访）给出候选数、验过数、中位/最差极线残差，并区分"重建时真正用上了几条约束"。MCP 里对应 `pb_loop`。

## 跨窗口回环：没有共享帧也能成边

分块之间的边靠重叠帧建立。重叠 15 帧能把相邻块接起来，但只要重叠为 0（严格等分切片、或中间丢了几帧），图就断了：BFS 只能从窗口 0 往外长，其余窗口因为"没有共享帧"被整块丢弃——哪怕它们拍的和窗口 0 是同一间屋子。

补齐的办法是把回环对当成边来做，只是它没有共享帧，得自己估出一条 Sim3：

1. 对跨窗口回环对 (i 属于 A，j 属于 B)，取 A 里 i 帧**已经三角化**的 3D 点，按像素就近（≤3.5 px）关联到 B 里 j 帧的观测；
2. 用这批 3D–2D 对应跑 `solvePnPRansac`，解出 j 帧在 A 坐标系里的位姿，内点够 14 个才留下；
3. 单帧只能给旋转和方向，**给不出尺度**——至少要有 2 帧被钉住，尺度取这些帧的基线比中位数；不够就直接返回 `None`，宁可少一条边也不塞假边。

拼到图里时，这条边被当作一组"伪共享帧"参与高斯-赛德尔：`from_a = s * (R @ c_local) + t` 推出该帧在 A 侧的世界位置，`s_j * (P_j @ from_a) + t_j` 推出它在 B 侧的位置，两者之差就是这条边的残差。所以回环边和共享帧边在同一套残差口径下比较，超 8% 的边一样会让整块被剔除。

> 旋转公式的坑：`X_a = s R X_b + t` 时相机姿态满足 `R_jA = R_jB Rᵀ`，因此 `R = R_jAᵀ R_jB`。写成 `R_jA R_jBᵀ` 时方向正好反 180°——在单测里表现为 34.38° 的旋转误差（正好是 2θ），已经在 `tests/test_loopgraph.py` 用真值钉死。

实测：60 帧、两圈、轨迹 49.1 m 的闭环视频，`--chunk 30 --chunk-overlap 0` 让两个窗口**完全不重叠**。

| 指标 | 关闭回环 | 开启回环（跨窗口边） |
|---|---|---|
| 注册帧 | 30/60 | **60/60** |
| 轨迹覆盖 | 28.25 m | **57.24 m** |
| ATE(RMSE，sim3) | —（只剩半圈） | **0.0112 m**（最大 0.0233 m） |
| 跨窗口边 | 0 | 1 条，30 帧被 PnP 钉住 |
| 边的尺度 | — | 0.992（跨帧 spread 1.7%） |
| 边残差 | — | 0.0%（8 轮迭代后） |
| 回环极线残差 | n/a | 1.12 px（p90 1.43，最差 1.98） |
| 门禁判定 | **fail**（注册率 50%） | warn（只卡点密度 64/m²、地面 rms 0.126 m） |

两路都只差在"能不能把第二圈接回来"这一件事上：无回环那一路的第二圈整块被丢掉，判定直接 fail；有跨窗口边的那一路把 49.09 m 的闭环复原到 1.12 cm 的 ATE。

复现：

```bash
pbridge run loop_scene.mp4 -o job --chunk 30 --chunk-overlap 0 --cam-height 1.45
pbridge run loop_scene.mp4 -o job_ctrl --chunk 30 --chunk-overlap 0 --cam-height 1.45 --no-loop
```

## 标定的诚实性

PointBridge 只报告它真的测到的东西：

- **重力**：所有相机 up 向量求平均，比单点估计稳；
- **地面**：从高度分布低端取种子平面、SVD 拟合、用平面内点再拟合一次，要求法向近重力且绝大多数相机在其上方；在足够大的候选里取**最低**的那个（桌面也水平，但不是地板）；
- **尺度**：只有"地面被验证"时，才用 `--cam-height` 反推米制——否则相机高度是相对一个猜测的地板量的，比出来的是循环定义，此时单位保持 `scene-unit` 并在 QA 里标 `需注意`，让你用 `--scale <米/单位>` 自己钉。

世界坐标系：X 右、Y 前、Z 上（右手系），原点在轨迹质心正下方的地面。

## 世界模型里有什么

- **占据栅格**：点云投票 + 自由空间雕刻（每条相机射线走过的体素扣自由票），输出 `world/occupancy.npz`；
- **地面轮廓**：垂直结构点（z 在 `(FLOOR_BAND, 98 分位)` 之间）的凸包 + Douglas-Peucker 简化，给出面积与多边形；
- **对象簇**：KD-tree 半径连通分量，按尺寸启发式贴标签（`wall-or-panel` / `table-or-desk` / `chair-or-stool` / `ground-patch` / `unknown-cluster`），每个对象带 `label_confidence`，并明确注明"几何启发式，不是训练过的语义分类器"；
- **统计**：轨迹长度、包围盒（含最小面积矩形意义下的 `extent_oriented_m`）、地面面积、体素数。

## 给大模型用的 MCP

```json
{
  "mcpServers": {
    "pointbridge": {
      "command": "pbridge",
      "args": ["mcp"],
      "env": {"PB_DEFAULT_JOB": "./jobs/latest"}
    }
  }
}
```

14 个工具：`pb_run`、`pb_ingest`、`pb_reconstruct`、`pb_calibrate`、`pb_world_model`、`pb_export`、`pb_qa`、`pb_report`、`pb_loop`、`pb_status`、`pb_query`、`pb_list_jobs`、`pb_demo`、`pb_bench`。`initialize` 会返回一段工作流说明，模型按"先 run 或分阶段 → 用 status 看 stale → 用 query 取数"的顺序自己走。

设计上刻意让 MCP 与 CLI 共用同一套 `pipeline` 函数：**模型能做的和你能做的完全一样**，不存在"MCP 隐藏了某些能力"。

## 当前局限（请当成一等公民阅读）

1. 稀疏点云不是稠密重建。地板、纯色墙面这类低纹理面往往采不到点，因此地面平面常常"不可验证"，尺度需要人来钉。
2. 对象标签是尺寸启发式，不认物体类别，两个相邻箱子可能被合成一簇。
3. 单目视频的绝对尺度本质上来自外部信息（相机高度 / 已知尺寸 / 显式 scale），PointBridge 不假装能从画面里凭空得到米。
4. 长视频（>100 帧）必须 `--engine colmap --chunk`；单趟重建与纯 native 引擎在这个量级都不稳。
5. 点密度门禁（150 点/m²）在稀疏模式下不稳（120 帧按真值尺度 216 点/m² 过线，但按相机高度尺度只有 107），要稳定过门禁得开 `--dense-features` 做 CPU 半稠密补点。
6. 用相机高度反推米制尺度有约 17% 误差（120 帧实测 0.570 vs 真值 0.489 m/单位；`bench` 反算相似尺度 0.858 与之一致）。要精确就用 `--ref-distance --ref-points` 给一段已知长度。

## 目录

```
src/pointbridge/   核心包（13 个模块，见 docs/PRD.md 的模块表）
docs/              PRD、AI 使用手册
examples/          MCP 配置样例
tests/             pytest
```

MIT © 张亮
