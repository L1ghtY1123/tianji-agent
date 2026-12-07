# 天机双臂机器人的 Agent 架构与技能手册

2026-12-07 · 依据 guangyu 的 Ubuntu 工作区、当前工作台配置和已注册的 23 个技能整理。本文中的“技能”指机器人任务图能调用的操作。角度示例使用度，代码字段名带 `_rad` 时使用弧度。

[系统分工](#architecture) · [自然语言与记忆](#memory) · [抓姿与规划](#planning) · [碰撞建图](#mapping) · [回位与到位容差](#arrival) · [全部技能](#skills) · [仿真实例与排查](#replay) · [真机轨迹故障](#traj-recovery)

<a id="architecture"></a>

## 系统分工与一次搬运的调用链

以“把桌面上的两个黑色 CAD 物体逐一放进右侧蓝盒”为例。Agent 要确定是哪两件物体、哪个目的盒、哪条臂能完成搬运，以及用什么证据确认交付。Base 负责实际设备会话和动作回执。真机及 Simulation 提供关节、夹爪和相机的测量值。每次抓取和交付都绑定永久物体 ID，最终按不同 ID 核销件数。

```mermaid
flowchart LR
    U["操作员与工作台"] --> A["Agent · 编译任务图、执行技能、保存记忆"]
    A <-->|"任务和图像、结构化结果"| M["Responses / Decisions"]
    A <-->|"RGBD、候选、场景、轨迹"| G["SAM3 / FoundationPose / GraspGen / cuRoboV2-Fast"]
    A <-->|"WebSocket · 观测、运动、实测回执"| B["Base · Robot Bridge"]
    B <-->|"控制器、夹爪和相机接口"| R["真实工作站"]
    B <-->|"控制器协议、RGBD 和场景接口"| S["Simulation · MuJoCo"]
```

| 部件 | 负责什么 | 交给下一层的东西 |
|---|---|---|
| Agent 工作台和 `PolicyController` | 接收指令，冻结参数，获取初帧，编译和校验图，按契约运行节点，维护任务单和记忆 | 有类型的技能参数、绑定的观测和场景、经检查的控制器点列 |
| 模型与感知服务 | Responses 编排、定位并关联实例和角色，也负责指定的视觉条件。Decisions 处理如低开度验握的有限选择。SAM3 分割给定框，FoundationPose 处理相应的 CAD 位姿，GraspGen 对未知物体采样 | 带观测来源的框、掩码、身份提议、位姿或抓取候选 |
| cuRoboV2-Fast 机器人服务 | 持有双臂模型、当前碰撞世界和 GPU 求解器，执行 FK、IK、抓放及回位规划、碰撞与路径核验 | 轨迹、数值检查、拒绝原因、场景标识 |
| Base / Robot Bridge | 接受带会话身份的请求，管理控制权、使能、下发和停止，检查控制器反馈和采集同步 | 执行 ID、是否接受、实际完成状态、关节与夹爪反馈、带标定的 RGBD |
| 真机 / Simulation | 真机由设备驱动读写机械臂、夹爪和相机。Simulation 持有物理场景、模拟控制器、夹爪接触与相机渲染 | 两种模式都经 Base 向任务提供传感器结果 |

普通搬运模板的执行顺序为观测 → 绑定目标和目的地 → 发布目标碰撞场景 → 确定放置区域和执行臂 → 生成并过滤抓姿 → 规划、抓取、验握 → 规划放置、开爪、撤退 → 核验释放。桌面空间关系再由落点技能核验。批量任务的回位、余件检查和整项验收属于外层图。模板在编译时展开，每个实际节点和分支都能在回放中查看。[应用组合入口](../src/luna_mujoco/app.py) · [控制器](../src/luna_mujoco/runtime/controller.py) · [子图模板](../resources/policy/subgraphs.json) · [搬运根图](../resources/policy/transfer_roots.json)

### 真机与 Simulation 怎样接入

| 环节 | 真机 | Simulation |
|---|---|---|
| Base 下游 | Marvin 控制器接口、实际夹爪反馈与已绑定序列号的相机标定 | 模拟控制器提供兼容的控制与反馈接口，RGBD 对应仿真物理状态，物理积分在 Simulation |
| 三路任务图像 | 相机 1 是 B 臂右腕，2 是 A 臂左腕，3 是固定头部。按真实曝光时刻匹配各自的关节反馈、外参和深度 | 相同相机角色，从同一冻结物理帧取三路图像和关节，核对相机与控制器的关节读数 |
| 稳定观测 | 共享采集时钟下，三组 RGB/深度共六个时间戳跨度最多 20 ms。双臂无活动轨迹、无故障，关节速度至多 0.2°/s，图像稳定窗口 0.75 s，至少 5 个不同帧 | 以共同的冻结帧标识、物理状态和标定进行核验。仿真走同一个 Base 任务接口 |
| 场景和物体 | 从当前 RGBD 和已注册物体模型取得世界几何 | 操作员可在工作台编辑物理场景，经 Base 转交 Simulation。任务感知和规划使用当次 RGBD，场景编辑器的物体真值只用于仿真侧 |
| 启动与身份 | Agent 用 `bash start.sh real` 选择对应 Base 地址 | Agent 用 `bash start.sh simulation` 选择仿真 Base。工作台的 `runtime_mode` 来自 Base 回复 |

三个项目分别管理各自服务。Agent 通过 `/api/core/v1/ws` 与 Base 交换 MessagePack 请求，运行时以 `session_id`、`bridge_instance_id`、`generation` 和几何版本检查测量和命令的归属。算法服务单独运行。设备准备会建立连接、启动相机深度和夹爪反馈、取得完整观测。轨迹运动另行取得控制权。双臂位置轨迹采用 `position_dispatch=sequential`，Base 先下发 A 再下发 B，因此碰撞核验覆盖两臂进度不同的组合。[Base 接入与启动细节](base-integration.md) · [WebSocket 传输](../src/luna_mujoco/base_transport.py) · [Robot Bridge 接口](../../tianji_base/extensions/operations/robot-bridge/API.md) · [Simulation 控制器](../../tianji-simulation/marvin/twin/controller.py) · [仿真相机](../../tianji-simulation/marvin/twin/mujoco_cameras.py)

<a id="memory"></a>

## 自然语言、任务图与记忆

1. **编译。** 任务启动时核对双臂关节反馈、冻结规划设置并获取同步三图。Responses 结合用户原句、技能契约、配置区域、可用模板和初帧，生成 `TaskSpec`、任务图、目标声明、视觉框和角色顺序。`scope` 取 `ids`、`count` 或 `all`，同时声明来源、目的地、允许的中间位置、加工步骤、顺序、放置条件和最终姿态。
2. **把语言绑定到实体。** 同一物体在可见视角中的框可组成一组，每组每相机至多一个框。普通首帧复用编译结果。已有活动历史 ID 或需要独立核验“初始计数后留在原位”的条件时，会追加相应比对。后续新帧需要定位时，一次 Responses 调用可同时给出逐相机框、历史归属、角色和来源覆盖。程序再用 SAM3 与深度取得可测几何，事务提交后才产生永久 ID。
3. **执行。** 注册表把技能名关联到 Pydantic 参数模型和 handler。每次调用先检查布尔前提、参数和条件契约，再执行。运行图按结果选已声明的边，边有最大遍历次数。`empty` 是选择或余件查询的业务结果。节点首次返回 `failure` 或 `unknown` 时，运行器保留诊断与已派发动作的回执，并结束本次运行。
4. **验收。** 单件需要原件、来源、同一次搬运的执行臂以及目的地证据。指定 ID、指定数量与清空来源采用不同核对方法。当图要求最终回到观测位时，核对配置的观测关节和双臂到位证据。若指令明确要求双臂回到任务开始时的关节位置，编译规则将整项任务标为不支持。[任务规格](../src/luna_mujoco/core/graph.py) · [Responses 编译](../src/luna_mujoco/agent/responses.py) · [技能注册与契约](../src/luna_mujoco/skills.py) · [图执行器](../src/luna_mujoco/runtime/native_graph.py)

| 需要回答的问题 | 记录在哪里 | 使用规则 |
|---|---|---|
| “这还是刚才那件吗，最后一次在哪里看到？” | 每个实验的 `data/runs/instances/<run_id>/object-memory.sqlite3`。对象、观测、掩码、操作历史与变化记录写入 SQLite，`ObjectMemory` 提供运行时对象视图 | 临时图像分组由登记器分配或匹配永久 ID，同帧一对一。一件暂时看不见时保留最后测量及时间。新实验有独立实例库 |
| “哪件已领取、哪件交付、加工产物来自谁？” | 任务进度账本、实体操作和交付回执 | `all` 可以在后续帧加入新物体。入盒核销后该件退出活动身份匹配并保留交付记录。加工输入与经视觉确认的产物使用不同 ID，按动作关联谱系 |
| “这张图和这条路径还能用吗？” | `SpatialMemory` 记录已发布场景、`scene_token`、父图、来源帧和失效层。`MotionPlanBinding` 绑定目标、目的地、执行臂、代次、观测 ID、场景及设置哈希 | 动作或数据库变更可能使观测、某个物体层或计划过期。执行节点重新核对绑定与实测起点。重新看到目标和重新发布可用于规划的图，是两个步骤 |
| “以前哪类编排失败过，怎样复盘？” | `data/runs/compilation-memory.sqlite3` 按技能契约和配置指纹保存编译与执行失败证据。每次实验另在 `data/experiments/<run_id>/` 保存事件、模型输入输出、观测、碰撞快照及可用的视频 | 编排记忆给下一次编译提供失败上下文。物体当前是否存在、是否持有或已交付，仍由本次实验的证据确定 |

[实例登记与事务](../src/luna_mujoco/agent/registration.py) · [对象数据库](../src/luna_mujoco/object_database.py) · [空间记忆](../src/luna_mujoco/spatial_memory.py) · [任务账本](../src/luna_mujoco/runtime/task_ledger.py) · [计划绑定](../src/luna_mujoco/core/manipulation.py) · [编排记忆](../src/luna_mujoco/compilation_memory.py)

<a id="planning"></a>

## 从 GraspGen 位姿到可执行的抓放轨迹

### 候选从哪里来，坐标怎样换算

**未知物体。** 每个 RGB 掩码独立核对深度。至少有 30 个有效深度点且深度覆盖率至少 50% 的视角可以贡献几何。物体 OBB 可融合多个合格视角。送入 GraspGen 的是有效深度像素最多的**单路**目标掩码点云。并列时依次优先头部、左腕、右腕。Agent 将基座系点云减去均值，作为平移后的局部点云，场景点数组为空。模型配置为 `robotiq_2f_140`。同一输入调用四批 top-100，预算 400，按分数降序、批号和批内索引稳定排序。一次抓取规划消费这一轮固定候选池。[深度准入](../src/luna_mujoco/association_depth.py) · [选取测量视角](../src/luna_mujoco/object_surface.py) · [GraspGen 调用与排序](../src/luna_mujoco/algorithms.py) · [候选池轮次](../src/luna_mujoco/demo_sampling.py)

GraspGen 返回 Robotiq 接触 TCP。Agent 还原点云原点后，把接触位姿沿局部 Z 退回 195 mm 到模型安装端，再沿同一方向前进 185 mm 到天机指端。随后仅在预处理阶段应用 `rag_mount_advance_m`，当前为 20 mm。因此默认最终指端比原模型接触点沿局部 +Z 多 10 mm。旋转沿用候选的旋转，后续筛选和 IK 使用换算后的指端位姿。[TCP 标定与变换](../src/luna_mujoco/geometry.py) · [伸入与指垫检查](../src/luna_mujoco/demo_grasp.py)

**张爪能否容纳物体。** 把本次测得的目标表面转入候选指端坐标系。在实体指垫覆盖的 Y、Z 带内取点，检查其 X 向两端是否落在两片张开指垫内沿之间。内沿约在 −50.105 mm 和 +49.481 mm，名义开口约 99.586 mm。带内没有实测点与跨度超出开口会记录不同的拒绝原因。**有已注册 CAD 的物体**走离线库路径，用实测 `T_world_source` 放置已标定的指端抓姿。CAD v2 按库序展开基本姿态及绕自身 Z 轴 180° 的变体，抓取深度取库内标定值。已知 CAD 的库或来源不匹配会报告诊断。[指垫带定义](../src/luna_mujoco/demo_grasp.py) · [CAD 抓姿库](../src/luna_mujoco/cad_grasps.py)

### 哪些位姿可以交给规划器

以 `Link_Base` 为准，+X 向前、+Y 向左、+Z 向上。指端 TCP 的 +X 是闭合轴，+Z 是接近方向。两类候选通过同一个姿态筛选器。

| 当前姿态限制 | A 臂（左） | B 臂（右） |
|---|---|---|
| 闭合轴朝内 | TCP +X 与基座 −Y 夹角 ≤ 30° | TCP +X 与基座 +Y 夹角 ≤ 30° |
| 接近方向 | TCP +Z 与“正前至正下”扇区中最近方向的夹角 ≤ 30° | 同 A 臂 |
| 向本臂外侧的偏角 | TCP +Z 向基座 +Y 一侧偏出前后竖直平面 ≤ 20° | 向基座 −Y 一侧偏出 ≤ 20° |

`filter_grasp_poses` 还会检查闭爪时指尖开合全过程与支撑面的净距。已认证的 CAD 抓姿可用离线包络加本次实测承托几何，其余按当前支撑测量检查。通过的候选保留原矩阵、索引、分数与顺序。选臂先要求源点和固定释放点都在同一臂的工作空间内。两边都覆盖时，源点和释放点的中点在基座 +Y 侧或中线上选 A，在 −Y 侧选 B。选臂结果随后还要通过完整姿态 IK 和碰撞规划。[姿态计算](../src/luna_mujoco/demo_grasp.py) · [实际过滤流程](../src/luna_mujoco/demo_algorithms.py) · [同臂工作空间核对](../src/luna_mujoco/transfer_reachability.py)

### cuRoboV2-Fast 怎样判定能抓、能放

- **求解。** 机器人服务使用 cuRoboV2-Fast v0.9.0 的公开 IK、运动规划、FK 和碰撞查询接口。当前构造器沿用 SDK 默认图规划器 PRM 和启用的轨迹时间优化。抓取调用先按选定臂获得数值可行候选，再按顺序送 `plan_grasp`，当前每次 goalset 至多 32 个。工作台记录 IK 位置门槛 5 mm、旋转门槛 0.05 rad、TrajOpt 种子数 4。这些参数用于数值求解。命中候选后仍要通过终点、整条轨迹和控制器点列的检查。已证实无效的候选可从这批移除，再检验余下候选。[机器人规划器构造](../../tianji-algorithms/algorithms/curobov2fast/robot_service/src/curobov2fast_robot_service/backend_builder.py) · [SDK 默认配置](../../tianji-algorithms/algorithms/curobov2fast/upstream/curobo/_src/motion/motion_planner_cfg.py) · [Agent 规划入口](../src/luna_mujoco/algorithms.py)
- **抓取。** 预抓点位于抓姿局部 −Z 方向 150 mm，沿工具 +Z 接近并闭爪，随后沿基座 +Z 抬升 150 mm。抓取规划三段采用张开夹爪、尚未挂载物体的几何。实际闭爪后，程序从当时的关节反馈复核抬升起点和可执行路径。选中目标在发布场景中保留。目标接触豁免限于两手的 Link3/Link4 手指连杆。其他连杆对目标、手指对其他环境、自碰撞及双臂间距仍分别检查。[接触连杆规则](../src/luna_mujoco/grasp_contact.py) · [抓取执行与起点复核](../src/luna_mujoco/runner.py)
- **持物。** 抬升完成并确认持物后，按闭爪时实测 TCP 把目标几何变换到夹爪系。当前已知 CAD 使用配准模型，未知物体主路径使用当帧实测 OBB 的八个角点分块生成覆盖球，挂载还绑定目标 ID、场景和实测夹爪关节。当前工作台挂载球预算为 24。[持物参考生成](../src/luna_mujoco/placement.py) · [挂载球构造](../src/luna_mujoco/carrying.py)
- **放置。** 桌面 A 的 XY 来自操作员配置，释放姿态保持闭爪时的实测朝向。入盒 XY 来自当前 CAD 内底面中心，TCP +Z 从基座 +X 向下俯倾，当前 45°。两者的指端释放 Z 都等于当前桌面在目标 XY 的高度或盒口最高点，加抓取前的物体基座 Z 向高度，再加各模式的余量，当前均为 20 mm。持物接近，沿世界 −Z 下降，实测指端距绑定 XYZ 在 5 mm 内才开爪。随后按张开、卸载几何沿世界 +Z 撤退。放置上下段偏移均为 150 mm。[释放目标](../src/luna_mujoco/demo_placement.py) · [目标盒几何](../src/luna_mujoco/container_release.py) · [开爪净距](../src/luna_mujoco/release_clearance.py)
- **派发。** 抓放阶段按工作台时间倍率（当前 3 倍）做五次 Hermite 插值，随后检验实际交给 Base 的 20 ms 点列。单臂运动以实测对臂姿态做碰撞检查，双臂位置下发还要验证独立进度下的间距。控制器接受命令、到位、开闭爪完成和最终交付各有独立证据。[轨迹后处理](../src/luna_mujoco/trajectory_postprocessing.py) · [控制器采样](../src/luna_mujoco/motion_sequence.py) · [双臂净距](../../tianji-algorithms/algorithms/curobov2fast/robot_service/src/curobov2fast_robot_service/interarm_clearance.py)

<a id="mapping"></a>

## 碰撞场景怎样建立与更新

| 时机或层 | 使用的证据 | 发布规则 |
|---|---|---|
| 首次建图 | 同步三图和该帧两臂的实测七关节 | 建立全局底图。各相机曝光及发布前的反馈与采集参考逐关节核对，容差 1°。任务可从实测起始姿态开始 |
| 显式物体和桌面 | 已登记 CAD 用当前配准姿态，一般未知件用有效掩码深度拟合重力对齐 OBB。桌面用头部深度拟合实测平面，敞口盒用实测姿态的盒壁与盒底 | 以永久 ID 发布具名层。未领取的同批物体在搬运当前件时仍是障碍，帧级临时障碍随下一版地图替换。容器保留中空结构，桌面支撑高度在目标 XY 上求值 |
| 匿名环境 | 固定头部相机 3 的深度，结合实测机器人状态、显式模型及父图 | 合并当前及保留的 TSDF（截断有符号距离场），剔除归属机器人或显式模型的体素，再重算 ESDF（欧氏有符号距离场）。实心 OBB/cuboid 每面外扩 20 mm，实心 CAD 用实体和距离真实表面 20 mm 的带，敞口盒只沿壁底处理。离开壁底的独立实测障碍仍可保留 |
| 放后局部更新 | 当次释放帧、前一全局父图、永久 ID 与操作历史 | 回观测位前补当前可见障碍，重测新出现、已移动或已失效层。静止层保留原观测来源。已失效又不可见的物体保留旧障碍并标记待重测。已核销投盒件退出具名层，盒内当前可见表面通过头部深度进入匿名层 |
| 回位后看下一件 | 确认回观测位后的新三图、来源覆盖和领取顺序 | 需要继续取件时，这个新视角可建立下一张全局图。已确认清空时，可直接做整项验收。同一轮观测、同一数据库版本、排除状态及目标均匹配时可复用已发布场景 |

敞口 CAD 盒通过 FoundationPose 取得初值，再用当前可见视角的盒底、盒沿深度和目录内高估计倾斜及高度，以可见轮廓校正平面内位置。盒底与盒沿缺少可用几何时，程序会报告无法定位盒姿态。抓取来源和投盒目的地使用同一份校正结果。[CAD 配准](../src/luna_mujoco/cad_perception.py) · [盒底与盒沿拟合](../src/luna_mujoco/bin_pose.py)

`build_scene(exclusion_state="observation")` 产出的地图可为回位验障。`selected` 要求已绑定目标，建立抓放所需视角和目标场景事实。新 RGBD、数据库新记录、已发布碰撞图分别有自己的版本，计划使用其中已核对的组合。[建图技能约定](../skill_catalog/build_scene/SKILL.md) · [地图与来源绑定](../src/luna_mujoco/collision_objects.py) · [地图失效与发布](../src/luna_mujoco/spatial_memory.py) · [匿名层融合](../../tianji-algorithms/algorithms/curobov2fast/robot_service/src/curobov2fast_robot_service/workspace_mapping.py)

<a id="arrival"></a>

## 1° 与 3° 分别在哪一步生效

对每条臂，取七个关节中最大的绝对位置偏差 `max_i |q实测[i] − q参考[i]|`。这两档都包含边界。夹爪轴向限制、末端 XYZ 精度和静止采样有各自的单位与参考量。

| 判定 | 参考位置 | 阈值及动作 |
|---|---|---|
| 普通轨迹到位 | 本次轨迹终点 | 逐关节 ≤ 1°。工作台以 `0.017453292519943295 rad` 保存。Base 还核对空闲和连续三次稳定反馈 |
| 复用静止观测、建图及派发前复核 | 所比较的采集关节或已做碰撞检查的轨迹起点 | ≤ 1°。超出时旧观测需要更新，旧轨迹起点或本次全局建图证据失效 |
| 返回配置观测位 | 工作台配置的 A、B 观测关节 | 每臂独立判断 ≤ 3°，该回位给 Base 的到位容差也是 3°。双臂均在范围内且空闲时跳过运动。只一臂超出时只规划、下发该臂。两臂都超出时才做双臂规划 |

例如 A 臂最大偏差 2°、B 臂 4° 时，接口名仍为 `plan_dual_observation`，请求中会有 `moving_arm="B"`。服务转入单臂关节规划，把 A 固定在当下实测关节，检查两臂碰撞，最终 Base 的运动回执只列 B。Agent 的 1° 起点复核与 Base 原生轨迹的 3° 起点预检是两次检查，发生在不同层。[观测位判断](../src/luna_mujoco/observation_motion.py) · [按臂派发](../src/luna_mujoco/runner.py) · [回观测位的地图前提](../src/luna_mujoco/robot_skills/return_pose.py) · [Base 起点预检](../../tianji_base/extensions/operations/robot-bridge/finite.py) · [Base 到位回执](../../tianji_base/extensions/operations/robot-bridge/execution.py)

<a id="skills"></a>

## 23 个已注册技能

下列名称逐项对照 `PolicyController` 实际注册的 handler、参数模型与同名 `contract.json`。**图参数**是编排器直接填写的字段。`{}` 表示它从运行上下文取得目标、测量、场景或计划。**契约前提**列出调用前检查的布尔事实。每条末尾链接到机器可读契约和执行路径，契约中还有条件效果和完整错误码。

2026-12-07 核对了 `data/experiments` 中 126 份实验的任务图和调用记录。下列 23 项中，20 项在这批实验里执行过。其余三项是拆包准备、执行和核验（`prepare_unpack`、`vla_unpack`、`verify_unpack`），在较早的 `data/runs` 日志里都有成功回执。

原来的 `capture_scene` 为首次定位失败后补拍再试服务，这个分支已经移除。任务启动时统一采集并冻结首帧，`ground_task` 在这组图上绑定身份，证据不足时结束任务。后续场景调查由 `observe_scene` 控制采集与复用。[启动与采集](../src/luna_mujoco/runtime/controller.py) · [任务图模板](../resources/policy/subgraphs.json)

| 查阅主题 | 直接跳转 |
|---|---|
| [采集、身份与任务对象](#acquisition) | [`ground_task`](#skill-ground_task) · [`observe_scene`](#skill-observe_scene) · [`select_target`](#skill-select_target) · [`identify_target`](#skill-identify_target) · [`identify_destination`](#skill-identify_destination) |
| [场景、选臂与抓取](#scene-and-grasp) | [`build_scene`](#skill-build_scene) · [`perceive_placement_zone`](#skill-perceive_placement_zone) · [`choose_arm`](#skill-choose_arm) · [`generate_grasps`](#skill-generate_grasps) · [`filter_grasp_poses`](#skill-filter_grasp_poses) · [`plan_grasp`](#skill-plan_grasp) · [`execute_grasp`](#skill-execute_grasp) · [`verify_grasp`](#skill-verify_grasp) |
| [放置与交付](#delivery) | [`plan_place`](#skill-plan_place) · [`execute_place`](#skill-execute_place) · [`verify_release`](#skill-verify_release) · [`verify_placement`](#skill-verify_placement) |
| [回位、余件与任务验收](#return-and-finish) | [`move_to_observe`](#skill-move_to_observe) · [`check_remaining_inputs`](#skill-check_remaining_inputs) · [`verify_task_completion`](#skill-verify_task_completion) |
| [加工与产物](#processing) | [`prepare_unpack`](#skill-prepare_unpack) · [`vla_unpack`](#skill-vla_unpack) · [`verify_unpack`](#skill-verify_unpack) |

<a id="acquisition"></a>

### 采集、身份与任务对象

<a id="skill-ground_task"></a>

#### `ground_task`　把语言角色绑定到永久物体 ID

**图参数**　`{}`

**契约前提**　`capture_ready=true`、`grasp_held=false`

读取已冻结的 RGBD、任务选择条件、初帧框和带时间的身份参考，组织跨相机分组，再由登记器核对几何和数据库版本。普通初帧复用编译阶段已有的身份角色结果。

产出 `entity_ref_bindings` 与 `task_grounded`，供图中的来源、目标、目的地符号解析。同帧重复认领同一 ID、采集代次改变或分组不足都会阻止提交。 [契约](../skill_catalog/ground_task/contract.json) · [技能说明](../skill_catalog/ground_task/SKILL.md) · [grounding](../src/luna_mujoco/runtime/grounding.py) · [registration](../src/luna_mujoco/agent/registration.py)

<a id="skill-observe_scene"></a>

#### `observe_scene`　生成可供任务使用的当前观测

**图参数**　`capture_mode` `reuse_current` / `fresh`（默认 `reuse_current`），`analysis_scope` `scene` / `return_motion` / `next_input`（默认 `scene`）

**契约前提**　`grasp_held=false`、`task_grounded=true`

空手并已完成任务绑定后，按节点的 `capture_mode` 取得或复用一帧。`analysis_scope=scene` 处理普通场景，`return_motion` 为回位准备相关几何，`next_input` 调查来源与下一件。按需请求框和归属，再运行 SAM3、深度测量和所需 CAD 配准。

更新当前物体、视角和观测证据，可置 `objects_ready`、`grasp_view_ready`。遮挡保留历史时间。相同失败分析、身份未确认或必需 CAD 配准失败会在本节点留下诊断。碰撞图由 `build_scene` 发布。 [契约](../skill_catalog/observe_scene/contract.json) · [技能说明](../skill_catalog/observe_scene/SKILL.md) · [controller](../src/luna_mujoco/runtime/controller.py) · [grounding](../src/luna_mujoco/runtime/grounding.py)

<a id="skill-select_target"></a>

#### `select_target`　领取批次中的下一件

**图参数**　`{}`

**契约前提**　`observed=true`、`grasp_held=false`、`task_grounded=true`

读取当前观测中的角色排序、TaskSpec 的 ID/数量/顺序和任务账本，从可领取且可测量的候选中选择一件。已领取但尚未交付的物体会阻止继续领取。

成功输出 `selected_id` 和 `observation_id`，绑定 `$selected`。`empty` 走声明的空分支。来源覆盖不足、余件看得到却不能定位，或原件身份未决，都不能据此结算清台。 [契约](../skill_catalog/select_target/contract.json) · [技能说明](../skill_catalog/select_target/SKILL.md) · [controller](../src/luna_mujoco/runtime/controller.py) · [task_ledger](../src/luna_mujoco/runtime/task_ledger.py)

<a id="skill-identify_target"></a>

#### `identify_target`　绑定本次取件及其实际来源

**图参数**　`target_id` 字符串（必填）

**契约前提**　`observed=true`、`grasp_held=false`、`task_grounded=true`

按 `target_id` 在当前观测中找回永久实例，核对活动任务作用域和用户指定来源。桌面或物体上使用实测承托，盒内使用已配准盒子的局部内底范围、盒口与目标几何。倾斜盒中的支撑高度在目标下方求值。

输出 `target_selected`、`source_support_current` 与 `$current`。有来源约束时保存该次取件的来源证据。找不到原件、支撑几何过期或实测来源冲突时停止。 [契约](../skill_catalog/identify_target/contract.json) · [技能说明](../skill_catalog/identify_target/SKILL.md) · [controller](../src/luna_mujoco/runtime/controller.py) · [support](../src/luna_mujoco/runtime/support.py)

<a id="skill-identify_destination"></a>

#### `identify_destination`　选择获准的目的地和释放方式

**图参数**　`destination_id` 字符串（必填），`destination_kind` `support_region` / `container`（必填），`release_mode` `surface_setdown` / `container_release`（必填），`placement_mode` `configured_xy`，`placement_preference` `clearance` / `reach`（默认 `clearance`），`orientation_mode` `preserve`

**契约前提**　`target_selected=true`、`observed=true`、`task_grounded=true`

读取目标、当前观测和编译时授权的最终位置、工作区或中间位置。绑定实际目的盒 ID 或支撑区域，以及释放模式。`support_region` 搭配 `surface_setdown`，`container` 搭配 `container_release`。

输出 `destination_id`、`destination_ready` 和本次释放方式。重绑会使相关落点和运动计划失效。未获准的中转位置、矛盾的类型组合、缺少当前目的地证据都会被拒绝。 [契约](../skill_catalog/identify_destination/contract.json) · [技能说明](../skill_catalog/identify_destination/SKILL.md) · [controller](../src/luna_mujoco/runtime/controller.py) · [placement](../src/luna_mujoco/runtime/placement.py)

<a id="scene-and-grasp"></a>

### 场景、选臂与抓取

<a id="skill-build_scene"></a>

#### `build_scene`　发布可用于规划的碰撞世界

**图参数**　`reason` 字符串（默认 空字符串），`exclusion_state` `selected` / `observation`（默认 `selected`）

**契约前提**　`observed=true`、`grasp_held=false`

消费当前语义观测、空间记忆、建图参数和 Base 反馈，按帧来源选择首次全局、回位后全局、局部更新或复用。`selected` 还要求 `target_selected=true`。`reason` 可记录这次请求的原因。

产出 `scene_token` 和 `scene_available`。`selected` 建立抓放的 `scene_ready`、`views_ready`。`observation` 建立回位用的 `observation_motion_scene_ready`。曝光或发布反馈超差、局部图缺有效父图、必要障碍几何不全都会阻止使用。 [契约](../skill_catalog/build_scene/contract.json) · [技能说明](../skill_catalog/build_scene/SKILL.md) · [runner](../src/luna_mujoco/runner.py) · [spatial_memory](../src/luna_mujoco/spatial_memory.py)

<a id="skill-perceive_placement_zone"></a>

#### `perceive_placement_zone`　把已选目的地落实到数值落点区域

**图参数**　`{}`

**契约前提**　`target_selected=true`、`destination_selected=true`、`observed=true`

消费已选目标、目的地、任务允许的意图及本帧支撑/盒体测量。将配置 XY、区域边界、释放模式、观测版本和动作绑定在一起。这个节点使用既有编译许可和数值几何。

产出 `placement_zone_ready`、区域、意图和证据。桌面尚未测到、盒口方向不合要求或目的地绑定改变时，输出对应诊断。选臂和放置规划随后使用同一固定释放点。 [契约](../skill_catalog/perceive_placement_zone/contract.json) · [技能说明](../skill_catalog/perceive_placement_zone/SKILL.md) · [placement](../src/luna_mujoco/runtime/placement.py) · [placement_zone](../src/luna_mujoco/robot_skills/placement_zone.py)

<a id="skill-choose_arm"></a>

#### `choose_arm`　确定能从来源到目的地完成搬运的同一条臂

**图参数**　`arm` `auto` / `A` / `B`（默认 `auto`）

**契约前提**　`target_selected=true`、`destination_selected=true`、`grasp_completed=false`、`scene_available=true`

对 A、B 查询离线位置工作空间，输入为当前来源点和同一个前指端释放点。明确指定臂时仅在该臂的可行集合内选。两臂均合格时用源点与释放点中点的基座 Y 决定侧别，Y=0 归 A。

成功建立 `arm_selected`、`arms_evaluated`、`same_arm_transfer_ready` 并把臂锁定到本次搬运。源点只有 A 可达、释放点只有 B 可达时返回无共同执行臂。实际抓姿与带载路径仍由后续数值规划验证。 [契约](../skill_catalog/choose_arm/contract.json) · [技能说明](../skill_catalog/choose_arm/SKILL.md) · [controller](../src/luna_mujoco/runtime/controller.py) · [transfer_reachability](../src/luna_mujoco/transfer_reachability.py)

<a id="skill-generate_grasps"></a>

#### `generate_grasps`　建立有来源记录的指端候选池

**图参数**　`{}`

**契约前提**　`target_selected=true`、`grasp_completed=false`、`views_ready=true`、`scene_ready=true`、`grasp_view_ready=true`

从当前目标、抓取视角、已发布的目标图和冻结设置生成共同指端候选。CAD 路径读取对应库和登记姿态。未知物体路径进行 GraspGen 采样、TCP 换算、沿局部 +Z 伸入和指垫带开口检查。

产出 `grasp_candidates_generated`、候选索引/分数、来源和重放数据。缺少合格深度、模型帧不匹配、CAD 库契约错误或候选均不能容纳实测目标时失败。图节点不接受采样数、朝向或伸入量作为参数。 [契约](../skill_catalog/generate_grasps/contract.json) · [技能说明](../skill_catalog/generate_grasps/SKILL.md) · [algorithms](../src/luna_mujoco/algorithms.py) · [demo_grasp](../src/luna_mujoco/demo_grasp.py)

<a id="skill-filter_grasp_poses"></a>

#### `filter_grasp_poses`　按所选臂筛姿态和指尖净距

**图参数**　`{}`

**契约前提**　`grasp_candidates_generated=true`、`target_selected=true`、`arm_selected=true`、`grasp_completed=false`、`views_ready=true`、`grasp_view_ready=true`、`scene_ready=true`、`destination_ready=true`

输入为生成池、已锁定执行臂、场景和落点绑定。按该臂检查指端 +X 朝内、+Z 所在前下扇区及向外偏角，再核对已认证 CAD 包络或实测支撑面上的整段开合净距。

输出 `grasps_ready` 和 `pose_filter`，逐候选保留索引、原矩阵及拒绝原因。全部姿态超限、触碰支撑或支撑覆盖不足会在 IK 之前给出不同的结果。 [契约](../skill_catalog/filter_grasp_poses/contract.json) · [技能说明](../skill_catalog/filter_grasp_poses/SKILL.md) · [demo_grasp](../src/luna_mujoco/demo_grasp.py) · [demo_algorithms](../src/luna_mujoco/demo_algorithms.py)

<a id="skill-plan_grasp"></a>

#### `plan_grasp`　验证 IK 并生成三段抓取计划

**图参数**　`{}`

**契约前提**　`source_support_current=true`、`arm_selected=true`、`scene_ready=true`、`plan_ready=false`、`grasp_completed=false`、`destination_ready=true`、`grasps_ready=true`、`grasp_view_ready=true`、`same_arm_transfer_ready=true`

要求当前来源、抓取视角、场景、同一执行臂和已经过滤的候选仍匹配。给所选臂做 IK，再按冻结池和 goalset 批大小调用 cuRobo，验证预抓、进给和抬升的 FK、碰撞、起点与实际控制点列。

首个通过完整检查的候选产生 `plan_ready` 和计划绑定。求解器返回成功与控制器点列通过检查分别记录。候选耗尽、抬升高度或横向偏移不合要求、场景过期等会留下可定位的阶段。 [契约](../skill_catalog/plan_grasp/contract.json) · [技能说明](../skill_catalog/plan_grasp/SKILL.md) · [operations](../src/luna_mujoco/robot_skills/operations.py) · [algorithms](../src/luna_mujoco/algorithms.py)

<a id="skill-execute_grasp"></a>

#### `execute_grasp`　执行抓取、闭爪和抬升

**图参数**　`{}`

**契约前提**　`plan_ready=true`、`arm_selected=true`、`lifted=false`、`grasp_completed=false`、`task_grounded=true`

执行前复核计划、当前场景和 Base 反馈。取得所选臂的位置模式控制权，预开爪，执行预抓和进给，在抓点下达全闭指令。使用闭爪实测起点确认已检查的抬升路径，再提交抬升。

输出 `lifted`、各段回执、闭爪事件和待验的持物参考。抬升到位后由 `verify_grasp` 判断是否持有。若某段已派发而后续反馈中断，已完成前缀和控制权状态会被保留。 [契约](../skill_catalog/execute_grasp/contract.json) · [技能说明](../skill_catalog/execute_grasp/SKILL.md) · [runner](../src/luna_mujoco/runner.py) · [robot_runtime](../src/luna_mujoco/robot_runtime.py)

<a id="skill-verify_grasp"></a>

#### `verify_grasp`　区分抓空和持物，建立挂载

**图参数**　`{}`

**契约前提**　`lifted=true`、`verified=false`

抬升后读取执行臂 Base 开度计数。大于 10000 表示全开并判抓空。300 到 10000（含两端）按持物判据处理。小于 300 时，向 Decisions 提交一次执行臂腕图全景及同帧指尖裁剪，选择 `held` 或 `not_confirmed`。

持物证据通过且抓取动作链完整时，沿用本次绑定的目标 ID，准备挂载，供带载放置规划使用。腕图回答是否持物，身份来自本次绑定的动作链。开度无效、必需腕图缺失或持物未确认时停止。 [契约](../skill_catalog/verify_grasp/contract.json) · [技能说明](../skill_catalog/verify_grasp/SKILL.md) · [grasp_verification](../src/luna_mujoco/robot_skills/grasp_verification.py) · [decisions](../src/luna_mujoco/agent/decisions.py)

<a id="delivery"></a>

### 放置与交付

<a id="skill-plan_place"></a>

#### `plan_place`　生成带载放置及卸载撤退计划

**图参数**　`{}`

**契约前提**　`needs_place=true`、`grasp_held=true`、`target_selected=true`、`destination_selected=true`、`scene_ready=true`、`place_plan_ready=false`、`released=false`、`placement_zone_ready=true`

使用已核验的持物几何、同一执行臂、释放区域、场景和当前夹爪关节。按释放模式固定目标位姿，用带挂载模型规划预放与下降，再用张开、卸载模型规划撤退。核对释放位置、开爪行程及邻近桌面或盒沿的净距。

输出 `place_plan_ready`、释放目标、工作空间证据和三段带绑定计划。目标越界、持物与环境碰撞、撤退不可行或开爪余量不可验证，都会阻止进入执行。 [契约](../skill_catalog/plan_place/contract.json) · [技能说明](../skill_catalog/plan_place/SKILL.md) · [demo_algorithms](../src/luna_mujoco/demo_algorithms.py) · [release_clearance](../src/luna_mujoco/release_clearance.py)

<a id="skill-execute_place"></a>

#### `execute_place`　搬运至绑定释放点、开爪并撤退

**图参数**　`{}`

**契约前提**　`needs_place=true`、`grasp_held=true`、`place_plan_ready=true`、`released=false`、`task_grounded=true`

沿用本次抓取的 Base 控制权，以闭爪状态执行带载路径。实测释放 TCP 和开爪净距核对通过后发开爪命令，从动作后的实测关节再校验并执行撤退，最后结束这次搬运的控制权。

保存 `place_execution_completed`、实际释放位姿、开爪及撤退回执，更新持物/地图状态。若开爪已发生而撤退失败，保留开爪事实，整段运行仍可失败。后续技能按各自证据确认释放与落点。 [契约](../skill_catalog/execute_place/contract.json) · [技能说明](../skill_catalog/execute_place/SKILL.md) · [runner](../src/luna_mujoco/runner.py) · [operations](../src/luna_mujoco/robot_skills/operations.py)

<a id="skill-verify_release"></a>

#### `verify_release`　确认已松爪，并在普通投盒时登记交付

**图参数**　`release_mode` `bound` / `surface_setdown` / `container_release`（默认 `bound`）

**契约前提**　`needs_place=true`、`released=true`、`place_execution_completed=true`、`release_verified=false`

校验动作、目标、目的地和执行臂属于同一次释放。开爪目标为 10050，动作后的实测计数须大于 10000。`bound` 从现有执行证据解析模式，显式模式必须与绑定一致。

正常输出 `release_verified` 和 `release_feedback_id`。普通投盒还需同一开爪事件的盒 ID、绑定释放点和实测到位证明，随后核销该件。物体落进盒后被遮挡时，交付回执仍在，实际最终落点可标为未测。桌面任务继续做落点验收。 [契约](../skill_catalog/verify_release/contract.json) · [技能说明](../skill_catalog/verify_release/SKILL.md) · [operations](../src/luna_mujoco/robot_skills/operations.py) · [demo_transfer_verification](../src/luna_mujoco/demo_transfer_verification.py)

<a id="skill-verify_placement"></a>

#### `verify_placement`　核验桌面落点或指定空间关系

**图参数**　`{}`

**契约前提**　`release_verified=true`、`container_release_mode=false`、`place_verification_completed=false`

消费已核验的释放回执及动作后的同步 RGBD，在当前帧重新关联原件与所需参照。桌面 A 要有实测承托，并由同帧带区域投影的身份关联判断原物体占到 A 区，压线可计入。其他关系按任务声明和测量逐条核对。

证据与同一次释放、永久 ID 和区域版本匹配才给出 `observed_landing` 与 `place_verification_completed`。已开爪但物体未定位、落在区外或承托未证实，会有独立诊断。普通投盒在模板展开时跳过本节点。 [契约](../skill_catalog/verify_placement/contract.json) · [技能说明](../skill_catalog/verify_placement/SKILL.md) · [placement_verification](../src/luna_mujoco/agent/placement_verification.py) · [controller](../src/luna_mujoco/runtime/controller.py)

<a id="return-and-finish"></a>

### 回位、余件与任务验收

<a id="skill-move_to_observe"></a>

#### `move_to_observe`　逐臂决定是否返回配置观测位

**图参数**　`viewpoint` `configured`

**契约前提**　`scene_available=true`、`observation_motion_scene_ready=true`、`grasp_held=false`

要求空手且有可用于回位的碰撞图。读取双臂关节，按 3° 分别判定。需要运动的只有一条臂时，把另一臂固定在实测姿态做规划和碰撞核验，仅向活动臂下发。

成功记录 `moving_arms`、已在位标志或 Base 的实际回位回执，并建立 `observation_pose_ready`。固定臂在派发前离开允许范围、释放证据不足或控制器未确认到位都会停止。后续新三图由相应观测节点采集。 [契约](../skill_catalog/move_to_observe/contract.json) · [技能说明](../skill_catalog/move_to_observe/SKILL.md) · [runner](../src/luna_mujoco/runner.py) · [observation_motion](../src/luna_mujoco/observation_motion.py)

<a id="skill-check_remaining_inputs"></a>

#### `check_remaining_inputs`　核对还有没有下一件

**图参数**　`{}`

**契约前提**　`grasp_held=false`、`task_grounded=true`、`observation_pose_ready=true`

空手并确认回观测位后，核对本次交付、已领取件和任务范围。明确 ID 或数量从账本核对。清空任务在回位后取新三图，得到来源区覆盖、是否有余件和可定位的下一件顺序。

还有合格输入时返回 `success`，数量/名单已满足或已证明来源清空时返回 `empty`，其中带有已完成 ID。来源被遮挡、余件无法定位或上件尚未交付都会阻止成功结案。 [契约](../skill_catalog/check_remaining_inputs/contract.json) · [技能说明](../skill_catalog/check_remaining_inputs/SKILL.md) · [controller](../src/luna_mujoco/runtime/controller.py) · [task_ledger](../src/luna_mujoco/runtime/task_ledger.py)

<a id="skill-verify_task_completion"></a>

#### `verify_task_completion`　按用户原始要求做整项验收

**图参数**　`{}`

**契约前提**　`grasp_held=false`、`task_grounded=true`

合并任务规格、原件与产物谱系、原始取件来源、执行臂、释放/落点回执、数量与顺序，以及任务要求的观测位到位证据。仅对编译时声明的附加视觉条件再读取相应证据。

输出 `task_verified`。指定件数按不同永久 ID 计，清台须有回位后的来源全覆盖且零余件，原位计数分支需核对原句授权、初帧计数和未搬动条件。有欠项、姿态未确认或证据版本不符时保留未完成项。 [契约](../skill_catalog/verify_task_completion/contract.json) · [技能说明](../skill_catalog/verify_task_completion/SKILL.md) · [controller](../src/luna_mujoco/runtime/controller.py) · [task_ledger](../src/luna_mujoco/runtime/task_ledger.py)

<a id="processing"></a>

### 加工与产物

<a id="skill-prepare_unpack"></a>

#### `prepare_unpack`　将双臂送到拆包能力的准备关节

**图参数**　`{}`

**契约前提**　`table_release_verified=true`、`grasp_held=false`、`scene_available=true`

读取与当前输入相符的工作区桌面释放回执、配置的方形工作区及当前地图。确认包装在区内、姿态满足加工前提，然后规划并执行双臂到配置的 VLA 准备姿态，按 1° 复核。

输出 `vla_pose_ready` 和双臂执行证据。若工作区绑定错误、原释放回执已失效或实际准备姿态不符，加工不能开始。 [契约](../skill_catalog/prepare_unpack/contract.json) · [技能说明](../skill_catalog/prepare_unpack/SKILL.md) · [processing](../src/luna_mujoco/robot_skills/processing.py) · [vla_configuration](../src/luna_mujoco/vla_configuration.py)

<a id="skill-vla_unpack"></a>

#### `vla_unpack`　对已绑定的包装执行拆包能力

**图参数**　`{}`

**契约前提**　`vla_pose_ready=true`、`table_release_verified=true`、`grasp_held=false`

要求作用域已声明加工，工作区释放及准备关节仍有效。在加工前采集同步三图参考，将指定输入、区域、代次和任务身份绑定到 Base VLA 请求。仿真由效果实现改变物理场景，真实模式使用所选 Base 的 VLA 能力。

处理回执建立 `unpack_pending`，并使受影响物体的旧几何失效。产物是否出现、包装是否消失以及新 ID，由下一个验证节点确定。部分执行或未确认的回执保留在原动作上。 [契约](../skill_catalog/vla_unpack/contract.json) · [技能说明](../skill_catalog/vla_unpack/SKILL.md) · [processing](../src/luna_mujoco/robot_skills/processing.py) · [unpack](../src/luna_mujoco/robot_skills/unpack.py)

<a id="skill-verify_unpack"></a>

#### `verify_unpack`　确认包装消失和独立产物出现

**图参数**　`{}`

**契约前提**　`unpack_pending=true`

针对同一加工动作，比对准备位的前后两组三路原图。在一次 Responses 请求内分别判定主桌面出现新的独立黑色工件、被绑定的粉色包装已移除。数值定位再用本帧的掩码和 RGBD 核对产物。 同时记录产物位置落在哪些臂的工作空间，后续搬运再选执行臂。

两项视觉条件与测量均成立，才登记独立产物 ID、输入消耗和加工谱系，输出 `unpack_verified`、`product_id` / `output_entity_id`，供后续图用 `$product` 引用。遮挡、旧黑件混淆或深度缺失会保留未确认状态。 [契约](../skill_catalog/verify_unpack/contract.json) · [技能说明](../skill_catalog/verify_unpack/SKILL.md) · [processing_evidence](../src/luna_mujoco/robot_skills/processing_evidence.py) · [processing](../src/luna_mujoco/robot_skills/processing.py)

<a id="replay"></a>

## 用一次仿真回放核对实现

实验 `04af6d05e4354b60a5728c2d28c69e2a` 的指令是“把桌面上的两个黑色CAD物体逐一放进右侧蓝盒。”归档标记 `runtime_mode=simulation`、`status=succeeded`。这次实验早于本次 1° 配置变更，可用来核对规划器选择和实际下发的臂。[在工作台打开该次回放](http://127.0.0.1:8350/#replay?run=04af6d05e4354b60a5728c2d28c69e2a&view=graph)

| 事件 ID | 在 `events.jsonl` 中查什么 | 能确认什么 |
|---|---|---|
| 173 | 求解器结果含 `graph_planner_algorithm="prm"`、`enable_timeopt=true` | 这次运行记录的有效规划配置 |
| 274 → 280 | `plan_dual_observation_motion` 请求带 `moving_arm="B"`，通过 `validate_dual_observation`，随后是 `observe_pose_B`。回执中 `arms=["B"]`、`physical_completion_confirmed=true` | 第一次回观测位只向 B 下发且到位 |
| 537 → 543 | 第二次回位也有 `moving_arm="B"`、`observe_pose_B` 和 B 臂完成回执 | 同一批次的两件交付分别有自己的回位记录 |

查具体问题时，从工作台回放定位技能名及事件 ID，再对照同一实验下的 `observations/`、`model_calls/`、`collision/`、`events.jsonl` 和 `result.json`。例如“有候选却抓不了”先看 `generate_grasps` 的原始/开口合格数，再看 `filter_grasp_poses` 的拒绝原因，最后看 `plan_grasp` 的候选、求解与命令验证结果。“已经松爪但任务失败”先看开爪和撤退回执，再看 `verify_release`、必要的 `verify_placement` 以及任务账本未满足的条件。[实验回放与归档](experiments.md) · [工作台当前参数](http://127.0.0.1:8350/api/planning-settings)

<a id="traj-recovery"></a>

## 真机 B 臂停在 `traj=1` 时如何判读

控制器为每条臂分别报告轨迹状态。Marvin SDK 定义 `0` 为空闲、`1` 为正在接收、`2` 为接收完成、`≥3` 为运行中。上传期间可以短暂出现 `1`。下表两次真机故障中，B 臂上传失败，Base 请求停止并等待 1.5 秒后，读到的仍是 `1`。[供应商 SDK 状态字段](../../tianji_base/extensions/adapters/marvin/vendor_sdk/fx_robot.py)

| 2026-12-06 现场时间（UTC+8） | Agent 当时在做什么 | 真机记录 |
|---|---|---|
| 21:40:43 | B 臂下发 250 点抓取轨迹 `grasp_sequence` | 原生 SDK 报 `OnSetTrajSet_B` 接收失败。21:58:47 的 Base 清错回执仍为 `A=0、B=1`。[抓取回放，事件 415](http://127.0.0.1:8350/#replay?run=43a6bc5f82d5459b971327bae2515697&view=graph) |
| 22:48:08 | B 臂闭爪后下发 100 点抬升轨迹 `grasp_lift` | 原生 SDK 报相同错误，停止超时。Agent 收尾时因遥测不新鲜，未确认下使能。[抬升回放，事件 162](http://127.0.0.1:8350/#replay?run=763825a373dc495989993eb005aa3c40&view=graph) |

两次执行回执均为 `dispatch_uncertain=true`，控制盒实际接收的点数未知。当前 Base 对点数恰为 50 的整数倍的路径追加一个相同末点，以 50 Hz 保持终点 20 ms。在隔离仿真中，旧版发出的原始 100 点和当前版发出的 101 点都被接收。要确定现场哪一批或哪一步应答出了问题，需要同一时刻控制盒的接收记录，或上传批次与应答记录。[位置点列下发约定](../../tianji_base/extensions/adapters/marvin/API.md)

**清错与恢复使能。** 旧版清错发送双臂报警复位，随后读取状态。如果 B 臂仍在接收，按钮会报错，这条清错路径本身没有停止残留轨迹的步骤。当前版先以新反馈确认控制器和每臂七轴伺服报警，再对残留 `traj=1/2` 的臂调用 `StopPln`。若通道仍卡住，且新反馈确认该臂已经下使能、双臂控制器无故障，Base 才对该臂补发一次 `Disable` 并再次停止、核验。通道持续非零时，清错返回失败，使能请求也会被拦截。[Base 清错与模式切换实现](../../tianji_base/extensions/adapters/marvin/driver.py)

读清错回执时，`errors_cleared=true` 表示报警已清。还要看 `last_trajectory_states` 和反馈帧序号。`trajectory_channel_stuck` 表示在更新的反馈中通道持续非零，`trajectory_feedback_stale` 表示停止时缺少足够的新反馈。隔离虚拟控制盒已验证普通停止、已下使能后的恢复，以及通道持续为 `1` 时拒绝使能三种情形。真机发生持续卡死后能否经这条软件路径恢复，仍需现场回执确认。
