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

13 个工具：`pb_run`、`pb_ingest`、`pb_reconstruct`、`pb_calibrate`、`pb_world_model`、`pb_export`、`pb_qa`、`pb_report`、`pb_status`、`pb_query`、`pb_list_jobs`、`pb_demo`、`pb_bench`。`initialize` 会返回一段工作流说明，模型按"先 run 或分阶段 → 用 status 看 stale → 用 query 取数"的顺序自己走。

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
