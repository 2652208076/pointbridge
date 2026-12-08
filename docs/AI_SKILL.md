# PointBridge · 给大模型的使用手册

这份文档是写给**要通过 MCP 或 CLI 操作 PointBridge 的模型**的：什么时候跑哪一步、参数怎么选、看到什么结果该退回去改什么、什么时候必须停下来问人。

## 0. 先确认三件事

1. `pb_status` 或 `pbridge status <job>`：这个作业跑到哪一步、后续是否 `stale`。
2. 单位：`world.json` 的 `frame.units` 是 `m` 还是 `scene-unit`。**不是 `m` 就不要把数字说成米。**
3. 结论：`report/qa.json` 的 `verdict` 是 pass / warn / fail，以及哪几项没通过。

## 1. 三条主线

### A. 从零开始（手里只有视频）

```
pb_run(video="./clip.mp4", out="./job", cam_height=1.45, voxel=0.08)
```
- `cam_height`：拍摄者眼睛到地面的高度（米）。这是最常用的尺度锚点；不知道就别传，工具会保持 scene-unit。
- `fov_h`：镜头水平视场角，默认 65°。手机主摄约 65–70°，广角约 75–90°，运动相机可到 120°。**这个值错了，重建会在同一个尺度上整体偏大或偏小。**
- `voxel`：占据栅格边长（米）。室内 0.06–0.10 合适；想跑导航用 0.05。
- 需要更准的位姿时加 `engine="colmap"`（要求环境里装了 pycolmap）。

### B. 分阶段调参（一步不满意就只重跑那一步）

```
pb_ingest(video, job, fps=2, max_frames=60)        # 帧太少/太糊 → 提高 fps、放宽 max_frames
pb_reconstruct(job, engine="colmap")               # 位姿漂 → 换 COLMAP；点太少 → densify=true
pb_calibrate(job, cam_height=1.45)                 # 尺度/地面不对 → 调 cam_height，或直接给 scale
pb_world_model(job, voxel=0.08, cluster_eps=0.22)  # 对象碎成一片 → 调大 cluster_eps
pb_export(job, mesh=true)                          # 只想要点云 → mesh=false
```

重跑 `pb_ingest` 之后，`reconstruct/calibrate/world/export` 全部变 `stale`；必须按顺序重跑，别拿旧文件交差。

### C. 只查询（世界模型已经好了）

```
pb_query(job, action="summary")
pb_query(job, action="objects", near=[0,0], radius=3, label="table-or-desk")
pb_query(job, action="height", x=1.2, y=0.4)
pb_query(job, action="clearance", a=[0,0,0.5], b=[3,2,0.5])
pb_query(job, action="path")
```

`clearance` 返回两点间直线上的最小净空，用来判断"这条缝能不能过"。

### D. 检查"这段视频有没有绕回来"

```
pb_loop(job, min_gap=12)      # 不重跑几何，只做回环审计
```

返回 `verified`（验过的重访帧对）、`closure.median_px`（极线残差中位数）、`constraints_used_at_reconstruct`（重建时真正用上的条数）。残差小说明两次访问在同一坐标系里说得通；残差大说明有漂移，重跑 `pb_reconstruct(loop=True)` 会把验过的对子送进 COLMAP 一起优化。

`engine.json.chunked.loop` 里另有 `cross_edges`（跨窗口回环边条数）与 `bridged_frames`（被 PnP 钉住的帧数）。这两项非零，说明有窗口是靠"没有共享帧的回环边"接进图里的——此时 `chunk_edges[].type` 为 `loop`，残差与共享帧边同口径，不用另算。

### E. 分块窗口完全重叠不上（要跨窗口接）

```
pb_reconstruct(job, chunk=30, chunk_overlap=0, loop=True)
```

两个窗口拍到同一间屋子、却没有一帧共享时，只有跨窗口回环边能把它们连起来：至少 2 帧被 PnP 钉住才有尺度，单帧会被拒绝（`loopgraph.estimate_edge` 返回 `None`，不产生假边）。预期结果：`cross_edges ≥ 1`、`bridged_frames` 接近一个窗口的帧数、`registered` 从 30/60 变成 60/60。如果 `cross_edges` 还是 0，多半是回环候选没配对——降 `--loop-min-gap` 或补拍。

### F. 三块以上：环上闭合有没有过

```
pb_qa(job)     # 看 loop_cycle 这一项
```

`engine.json` 的 `chunked.loop_cycle` 给出 `cycles`（三角环个数）、`worst`（最差一圈的 scale_pct / rot_deg / trans_pct）、`pruned`（是否剪过边）。门禁口径：尺度 ≤ 3%、旋转 ≤ 2°、平移 ≤ 4%；窗口少于 3 个或图上没有三角环时记 `n/a`。

回答用户时注意两点：环过不代表每条边都好（弱边可能被另外两条拉正）；环不过时"剪掉的那条边"是排序得到的**最佳猜测**，不是判决——纯尺度偏差在三角环上对称，几何无法唯一指认。

### G. 合并后要不要信"全局位姿精修"

```
pb_reconstruct(job, chunk=30, global_ba=True)     # 默认就开
```

合并完成后会固定三维点、只优化相机位姿（6 自由度/帧），然后用 `engine.json` 的 `chunked.global_ba` 判断这次精修到底干了什么：

| 字段 | 含义 |
|---|---|
| `adopted` | 是否采纳。`false` 表示合并结果被保留 |
| `median_before_px` → `median_after_px` | 精修前后的中位重投影 |
| `gain_pct` | 相对降幅。**低于 1% 一律不采纳** |
| `ms` / `iterations` | 开销（60 帧约 0.5 s，120 帧约 1.1 s） |

精修之前还有一步 `fusion`（`engine.json.chunked.fusion`）：合并去重把同一物理点的两份副本压成一个代表点，另一份窗口的观测于是多出 1~4 px 误差——从原位置出发的高斯-牛顿（带回溯线搜索）把点拉回去，实测中位 1.614 → 0.892 px（五窗口）、2.603 → 1.064 px（120 帧）。**它只改点，不改相机与尺度**；另有位移上限（0.4% 包围盒对角线，下限 0.05 su）——窄基线下超上限的移动几乎一定是沿视线滑动，会被原样保留并在 `rejected_over_move` 里计数。

怎么跟用户说："这一轮精修把中位从 1.899 降到 1.879 px（降 1.05%），采纳后 ATE 从 7.32 cm 到 7.18 cm"；如果 `adopted: false`，就说"门禁判定没有实质改善，保留了合并结果"——**不要**把 0.2% 说成优化成功。逐观测的定位噪声本身就在 2~3 px，这一层是这条流水线的天花板。

另有一条容易误报的事：位姿好不等于米制尺寸对。相机高度锚定依赖地面平面，稀疏点云在地面附近没有主平面时，平面位置有 ±0.2 m 的不确定度，尺度相应有 ±14% 的误差（60 帧两圈实测：锚定后轨迹比真值长 17%）。要报米制尺寸，先看 `calibration.json.scale.anchored`、`camera_height_spread`，并优先用已知长度（`--ref-distance`）锚定。

## 2. 参数决策表

| 现象 | 先看什么 | 怎么改 |
|---|---|---|
| 机器卡 / 内存不足 / 风扇狂转 | `pb_budget()` 的 `in_force` | 先 `pb_budget(profile="low")` 再跑（默认已补点，309 /m²）；批量留在 `workers=1` |
| 作业跑到一半中断 | `manifest.json` 各 stage 的 `ok` | 原命令重跑即可续跑（已完成阶段秒级跳过）；批量用 `pbridge batch` 才带作业级隔离 |
| 帧数 < 15 | `stage1_ingest.json` 的 `frames` 与 `rejected` | 提高 `fps`，提高 `max_frames`，或重拍（走慢点、别转身太快） |
| 注册率 < 60% | `median_reprojection_px`、`registered_ratio` | 换 `engine="colmap"`；纹理太少就补拍 |
| 注册率卡在"一个窗口的比例"（如 30/60） | `engine.json.chunked.chunk_edges` 是否为空、`loop.cross_edges` | 窗口间没有共享帧：把 `loop=True` 打开让跨窗口回环边成边；仍为 0 就增大重叠帧或降低 `loop_min_gap` |
| `point_density_ppm2` 不达标 | `engine.json.stats.points` / `world.json.stats.points` 与 `report/qa.json` 的密度值 | 补点没产出：先看日志里 `dense pass: +N points`。为 0 通常是块内补点（已被禁止）或基线门槛把慢速素材整片挡掉；分块作业补点必须在合并后做一次 |
| `chunk_merge_reproj` 超 1.5 px | `engine.json.chunked.fusion` 的 `obs_median_after_px`、`moved` | 合并这一层没修好：看 `moved` 是否接近 0（说明点早就对齐）还是明显偏高且没降下来（说明块间对齐有问题，回去查 `chunk_edge_resid`） |
| 中位重投影 > 2 px | 同上 | 换 COLMAP；native 引擎没有 BA，别指望压到 1 px 以下 |
| ATE > 5% 轨迹长度 | `pbridge bench` | COLMAP + 更多帧；native 的极限就在这里 |
| `ground_observable: no` | `calibration.json.gravity.floor_layer` 的 `core_frac` / `peak_ratio` / `coverage` | 平面定得住、地板本身没被采到（纯色无纹理的常见结果）。此项不是缺陷惩罚，是场景不满足测量条件：别去放松门槛，改补拍带纹理的地板、或换 MVS / 平面先验 |
| `ground_plane: unverified` | `calibration.json.gravity` | 低纹理地板采不到点是常态：改 `--scale` 直接钉尺度，或补拍地板（俯角 30–45°、慢移） |
| `floor_area` 明显大于户型 | `world.json.stats.extent_oriented_m` | 提高 `core_trim`；检查点云是否有穿墙点 |
| 对象数量暴涨 | `objects.json` | 调大 `cluster_eps`（0.22 → 0.35），或调高 `min_object_points` |
| 网格是空的 | `export` 的 `mesh` 统计 | 占据栅格太稀：减小 `voxel`，或先补点 |
| `loop_closure_px` 超 6 px | `pbridge loop <job>` 的 `pairs` 与 `closure` | 说明两次访问同一地点时位姿对不上：降低 `--loop-min-gap` 让更多重访进约束，或加 `--loop` 重跑重建 |
| `loop_closure_px` 是 `n/a` | `engine.json.chunked.loop.candidates` | 真没回环（单向拍摄）属正常，不要当成缺陷报给用户 |
| `global_ba.adopted` 为 `false` | `engine.json.chunked.global_ba.gain_pct` | 增益低于 1% 门槛，属正常（合并结果已到观测噪声层），不要当成失败 |
| 锚定后米制尺寸偏大一成以上 | `calibration.json.scale.camera_height_units`、地面点高度直方图 | 地面平面不确定导致的锚定偏差：改用 `--ref-distance` 已知长度锚定，或补拍俯角下的地板 |

## 3. 说话方式（避免误导用户）

- 点云是**稀疏重建**：不要说"扫描得到毫米级模型"。
- 对象标签来自尺寸启发式：不要说"识别出了桌子"，要说"有一个约 1.1×1.1×0.7 m 的簇，按尺寸判为桌类候选"。
- 单位不是 `m` 时，所有尺寸都要带单位后缀 `su`，并主动说明"缺少尺度锚点"。
- QA 是 `warn` 时，把没过的检查项**原样告诉用户**，不要自己下"没问题"的结论。

### I. 只有照片和现成位姿（Bundler）

没有视频、只有 `bundle.out` + 图片目录时：

```bash
pbridge import-bundler bundle.out ./images job/ --max-dim 900 --min-track 3
pbridge densify job/ --spatial --features 4000
```

导入后 `sparse/cameras.json` 每帧自带 `K`；`calibrate --cam-height` 不适用（没有
相机高度），尺度要么 `--scale` 显式给，要么按已知建筑尺寸反推并在报告里标"估算"。
照片集的补点产量远低于视频（尺度差导致 NCC 失效），别把导入的 127k 当成补出来的。

### I-2. 用户要"整栋 / 全部点云"的讲解页

真实照片集只覆盖一个立面，SfM 不会凭空长出没拍的塔楼。不要用料块或网格冒充
点云，也不要把一面墙硬说成整栋。正确做法是 `fullpage`：模板几何打底，实测层
叠在立面上，页面上分开标注。

```bash
pbridge fullpage --job job/ --out page.html --title "我的场景"
pbridge fullpage --out page.html          # 纯模板
```

- 实测层读 `calib/cloud.npz`；job 只到 `import-bundler` 时先 `pbridge calibrate`。
- 页面会写明"模板是按公开尺寸做的程序化近似，不是实测扫描"，这句话不能删。
- 用户要"更密"时用 `--max-points` 上调或 `--scale` 校正，不要把稀疏点云描述成扫描精度。

### I-3. 要"工程量级 / 精度"时先跑 fit

`fullpage` 只能看，`fit` 才能报数。任何时候用户问"准不准 / 误差多少 / 能不能用来测量"，
先跑：

```bash
pbridge fit job/ --out report.html --title "立面配准与偏差报告"
```

- 只对照片覆盖到的**单一立面**成立：点云在深度方向是浮雕，报告里的覆盖率、p50/p95
  都只描述这一面。
- 报 verdict 时要连门槛一起说：PASS = p50 ≤12 cm 且 p95 ≤60 cm 且 0.5 m 覆盖率 ≥70%。
- WARN 不要说成"合格"：把没覆盖的塔顶、门拱原样指出。
- FAIL 时不要拿模板几何补数，直接说明这组照片不够做测量。

### I-4. 要"整栋工程化"：先 mosaic，再 lod

```bash
pbridge mosaic --face west=job_w --face north=job_n --out mosaic/
pbridge lod mosaic/mosaic.npz --out lod.html
```

- `mosaic` 只拼真正拍到的面；没拍的面在报告里是"无实测数据"，不要用 fullpage 的模板补。
- 报告网格颜色 = 实测密度，不是误差；误差看表格的 p50 和边缘小点颜色。
- `lod` 是渐进页：L0 2% 先出，后面追加增量；HUD 的"已载入"是累计值。
- 给用户报覆盖率时必须带分母：`covered 1/4`，不要说"整栋已重建"。

### I-5. 要首版那种黑底银点

```bash
pbridge lod cloud.npz --out page.html --style classic --box -40 0.4 -128 40 108 8 \
  --note "参数化整栋 · 未对齐实测层已剔除"
```

- `classic` 把材质色压成冷钢蓝→暖白的亮度阶，背景近黑，点径 2 px；要保留石材、
  铅屋面、玫瑰窗原色就用 `--style color`（同样是黑底）；
- `--box` 先裁掉地面/街区，否则整栋会浮在一层灰色噪点上；
- 如果原始云里有两套没对齐的层（例如实测重影），**先分离再渲染**，不要叠在一页里；
- `--note` 写明哪层是参数化、哪层被剔除，不要让"没有"看起来像"有"；
- 机位：`?view=front` 正立面、`?view=persp` 透视、`?view=aerial` 鸟瞰。

### H. 机器不够：先降档，再谈精度

用户说"电脑卡 / 风扇狂转 / 内存不够 / 别占满"时，不要只会建议换机器——先调资源预算，再决定要不要补点：

```
pb_budget(profile="low")                 # 只读时返回三档参数 + 当前生效值；带参数就真的钉核、限线程、设空转
pb_run(video, out, profile="low", cam_height=1.45)          # 640 px / 补点 / 钉 2 核 / 阶段间喘 2 s -> 密度约 309 /m²
pb_run(video, out, profile="low", densify=false)            # 只要预览：密度约 57 /m²
```

三档的实测差异（同一条 60 帧视频）：`fast` 平均 9.43 核 / 7.2 GB；`balanced` 3.14 核 / 6.4 GB；`low` 1.54 核 / 1.8 GB。**降档牺牲的是点密度，不是几何正确性**。低配档默认就补点（309 /m²，高于 150 门槛）；只有显式 `densify=false` 才降到 57 /m² 的预览级。

两条必须说清楚的：

- 只设环境变量没用——COLMAP 自建线程池。真要收住是**亲和性**（`--threads N` 同时钉核与限线程）。
- 批量并发是内存换的：每个作业峰值约 6.4 GB，内存余量 < 8 GB 就留在 `workers=1`（低配档默认就是 1）。

## 4. 什么时候必须停下来问人

1. 需要真实的米制结果，但地面不可验证、用户也没给 `cam_height` / `scale`；
2. 视频里明显有多个不连通的场景（走过了两个房间），而工具只支持单序列；
3. 用户要求"识别物体类别"——超出本工具的语义能力，需要外部检测模型；
4. 需要在同一坐标系里合并多段视频——当前不支持，别硬拼。

## 5. 一次典型的完整对话

> 用户：这段手机拍的房间视频，帮我建个能进 Unity 的模型，房间大概 3 米高。

```
pb_run(video="/abs/room.mp4", out="/abs/job_room", cam_height=1.45, voxel=0.08)
pb_status(job="/abs/job_room")                       # 确认 export ok、无 stale
pb_query(job="/abs/job_room", action="summary")      # 拿到 9.3 × 9.3 × 2.6（若单位为 m）
pb_export(job="/abs/job_room", mesh=true)            # 需要三角面时
```

回报用户时给三样东西：`export/scene_mesh.glb`（引擎可直接读）、`view/scene_viewer.html`（人眼先看一遍）、`report/qa.md`（哪些没达标）。
