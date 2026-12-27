# 天机双臂机器人的 Agent 架构与技能手册

部署与源码导航见[仓库目录索引](repository-layout.md)。五个算法客户端在同一目录。真机和仿真任务启动时均自动归档，成功、失败和手动停止的记录均可回放。归档无法建立时任务不会启动。仿真四视角录像可单独开关。回放按永久 ID 读取 `data/state/instances/`。控制台的单选与批量删除均为永久删除，确认后清除相应归档、实例数据库和日志。

2026-12-17 · 依据 guangyu 的 Ubuntu 工作区、当前工作台配置和已注册的 24 个技能整理。本文中的“技能”指机器人任务图能调用的操作。角度示例使用度，代码字段名带 `_rad` 时使用弧度。

[系统分工](#architecture) · [自然语言与记忆](#memory) · [实例与顺序审计](#instance-audit) · [抓姿与规划](#planning) · [碰撞建图](#mapping) · [关节与指端到位容差](#arrival) · [全部技能](#skills) · [仿真实例与排查](#replay) · [真机轨迹故障](#traj-recovery)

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
| 模型与感知服务 | Decisions 负责文本路由和低开度验握，Responses 负责场景理解、在线编排和视觉验收，SAM3 分割，FoundationPose 配准，GraspGen 生成未知物体抓姿，cuRoboV2-Fast 规划轨迹和检查碰撞。 |
| cuRoboV2-Fast 机器人服务 | 持有双臂模型、当前碰撞世界和 GPU 求解器，执行 FK、IK、抓放及回位规划、碰撞与路径核验 | 轨迹、数值检查、拒绝原因、场景标识 |
| Base / Robot Bridge | 接受带会话身份的请求，管理控制权、使能、下发和停止，检查控制器反馈和采集同步 | 执行 ID、是否接受、实际完成状态、关节与夹爪反馈、带标定的 RGBD |
| 真机 / Simulation | 真机由设备驱动读写机械臂、夹爪和相机。Simulation 持有物理场景、模拟控制器、夹爪接触与相机渲染 | 两种模式都经 Base 向任务提供传感器结果 |

普通搬运模板的执行顺序为观测 → 绑定目标和目的地 → 发布目标碰撞场景 → 确定放置区域和执行臂 → 生成并过滤抓姿 → 规划、抓取、验握 → 规划放置、开爪、上撤 → 核验释放 → 子图返回 → 当前位置验放。桌面空间条件用于生成目标位姿。批量任务由外层图判断是否继续并验收整项任务。调用方紧接 `verify_placement` 或 `verify_unpack`，视觉确认后才能登记交付或产物。模板在编译时展开，每个实际节点和分支都能在回放中查看。[应用组合入口](../src/tianji_agent/app.py) · [控制器](../src/tianji_agent/runtime/controller.py) · [子图模板](../config/task-graphs/subgraphs.json) · [主图编排规则](../src/tianji_agent/orchestration/graph_prompt.py)

### 真机与 Simulation 怎样接入

| 环节 | 真机 | Simulation |
|---|---|---|
| Base 下游 | Marvin 控制器接口、实际夹爪反馈与已绑定序列号的相机标定 | 模拟控制器提供兼容的控制与反馈接口，RGBD 对应仿真物理状态，物理积分在 Simulation |
| 三路任务图像 | 相机 1 是 B 臂右腕，2 是 A 臂左腕，3 是固定头部。按真实曝光时刻匹配各自的关节反馈、外参和深度 | 相同相机角色，从同一冻结物理帧取三路图像和关节，核对相机与控制器的关节读数 |
| 稳定观测 | 共享采集时钟下，三组 RGB/深度共六个时间戳跨度最多 20 ms。双臂无活动轨迹、无故障，关节速度至多 0.2°/s，图像稳定窗口 0.75 s，至少 5 个不同帧 | 以共同的冻结帧标识、物理状态和标定进行核验。仿真走同一个 Base 任务接口 |
| 场景和物体 | 从当前 RGBD 和已注册物体模型取得世界几何 | 操作员可在工作台编辑物理场景，经 Base 转交 Simulation。任务感知和规划使用当次 RGBD，场景编辑器的物体真值只用于仿真侧 |
| 启动与身份 | Agent 用 `bash start.sh real` 选择对应 Base 地址 | Agent 用 `bash start.sh simulation` 选择仿真 Base。工作台的 `runtime_mode` 来自 Base 回复 |

三个项目分别管理各自服务。Agent 通过 `/api/core/v1/ws` 与 Base 交换常规机器人和相机请求。VLA 使用同一 Base 的独立 HTTP 接口。常规运动以 `session_id`、`bridge_instance_id`、`generation` 和几何版本检查测量和命令的归属。算法服务单独运行。设备准备会建立连接、启动相机深度和夹爪反馈、取得完整观测。轨迹运动另行取得控制权。双臂位置轨迹按同一时间轴检查，两组等长点列一次提交。Base 按 `position_dispatch=sequential` 下发 A，随后核对 B 的状态和起点并下发 B，无需等待 A 到位。[Base 接入与启动细节](operations/base-integration.md) · [WebSocket 传输](../src/tianji_agent/robot/base_transport.py) · [Robot Bridge 接口](../../tianji_base/extensions/operations/robot-bridge/API.md) · [Simulation 控制器](../../tianji-simulation/marvin/twin/controller.py) · [仿真相机](../../tianji-simulation/marvin/twin/mujoco_cameras.py)

### 在源码里跟踪一次任务

从工作台提交任务后，[应用入口](../src/tianji_agent/app.py) 将请求交给 [运行控制器](../src/tianji_agent/runtime/controller.py)。[Decisions](../src/tianji_agent/orchestration/decisions.py) 选择[固化 Graph](../config/task-graphs/graphs.json)或[在线编排](../src/tianji_agent/orchestration/responses.py)，[图执行器](../src/tianji_agent/runtime/native_graph.py) 按执行回执推进。查图与技能参数时先看 [契约校验](../src/tianji_agent/task_graph/registry.py)与[处理函数绑定](../src/tianji_agent/runtime/skill_bindings.py)。

| 现象 | 对应源码 |
| --- | --- |
| 图像有目标但身份或几何不对 | [视觉输入](../src/tianji_agent/perception/instances/visual_input.py)、[实例证据](../src/tianji_agent/perception/instances/identity.py)、[CAD 目录](../src/tianji_agent/cad/catalog.py) |
| 抓放规划或场景更新有误 | [抓放规划](../src/tianji_agent/planning/manipulation.py)、[碰撞场景更新](../src/tianji_agent/memory/spatial.py) |
| 运动回执、空抓与放置失败 | [Base 网关](../src/tianji_agent/robot/gateway.py)、[抓放验收](../src/tianji_agent/robot_skills/transfer_receipts.py)、[恢复流程](../src/tianji_agent/runtime/recovery.py) |
| 实验回放或物体历史不符 | [实验存储](../src/tianji_agent/lab/store.py)、[实例数据库](../src/tianji_agent/memory/database.py)、[释放事件登记](../src/tianji_agent/memory/release.py) |

<a id="memory"></a>

## 自然语言、任务图与记忆

```mermaid
flowchart TD
    T[自然语言任务] --> R[Decisions · 纯文本单选]
    R -->|命中固化任务| L[加载已声明的主图和恢复授权]
    R -->|在线或存在额外约束| C[Responses · 首帧定位并编排主图]
    L --> B[Responses · 首帧定位与角色绑定]
    B --> V[展开 Subgraph 并校验主图]
    C --> V
    V --> E[统一 Graph 执行器]
    E --> G[ground_task · 用首帧证据登记实例]
    G --> S[按主图执行 Skills 与 Subgraph]
    S -->|已授权且满足恢复前提| F[恢复 Subgraph]
    F -->|原步骤效果成立| S
    S -->|交付及终态通过| D[完成]
```

图外先路由再读取首帧。两条路径各调用一次 Decisions 和一次 Responses。固化图从当前任务绑定物体 ID、姿态和回执。在线 `compile_task` 编排 Graph 和 `propose_object_poses` 生成放置位姿使用 `gpt-6.2-sol`。固化 Graph 的首帧绑定、场景定位、验放、拆包验收与其他 Responses 使用 `gpt-6.1-terra`。Decisions 保持 `gpt-6-luna`。

首帧 Responses 在同一请求中对照三路 RGB、CAD 目录类别和模型外形图，为每个物理实例返回 `cad_asset_id` 或 `null`。用户明确指定的有效 CAD ID 或源别名优先。颜色和“CAD”字样不足以选型。无法确认的普通物体使用实测 OBB，桌面仍按平面测量。执行中的验放、验拆包及必要的补充观测按各自的 Skill 契约请求。

固化 Graph 从配置加载 `version=2` 主图，在线 Graph 由首帧 Responses 编排。两者共用子图展开、前置条件、效果、恢复授权与控制流校验，失败即停止。

回放的 Graph 标题旁展示路由和首帧定位，节点内显示该次调用的模型证据。固化任务的图来自 `graphs.json`，只有在线编排提供“Responses 原始 Graph”。`task1` 是 task 1 的模板 ID。历史记录只转换显示名。

每次验放或验收加工时，程序把本次任务单和实际执行记录整理成 `review_context`。其中列出已确认的交付顺序与加工谱系、本件目标、其他待办件各自的目的地，以及本步通过后仍需完成的动作。模型只核验当前效果，按需在同一帧定位后续对象、清点来源并回答附加条件。遇到条件分支，程序保留待判断的原句，等图走到路由节点再判断。 在请求正文中，可对照 `confirmed`、`input_goal`、`outstanding_if_verified` 和 `requested_evidence`。`on_success` 记录成功边上的下一技能及前提。`undecided_condition` 表示路由尚未执行。

场景记忆（Scene Memory）通过永久 ID 连接物体历史和当前碰撞场景。任务单按输入记录义务与完成证据。位置、姿态、CAD 和 OBB 均属于物体几何。自然语言提到过去的关系时，按指定的观测或事件核对。当前位姿始终来自有效测量。参阅[时间与空间关系](architecture/task-graph-and-scene-memory.md)。

1. **编译。** 任务启动时核对双臂关节反馈、冻结规划设置并获取同步三图。Responses 结合用户原句、技能契约、配置区域、可用模板和初帧，生成 `TaskSpec`、任务图、目标声明、视觉框和角色顺序。`scope` 取 `ids`、`count` 或 `all`，同时声明来源、目的地、允许的中间位置、加工步骤、顺序、放置条件和最终姿态。
2. **把语言绑定到实体。** 同一物体在可见视角中的框可组成一组，每组每相机至多一个框。首帧三路框、来源清点和角色绑定由同一次 Responses 返回。适用的历史参考和原地计数条件也在该次请求中处理。后续新帧需要定位时，一次 Responses 调用可同时给出逐相机框、历史归属、角色和来源覆盖。登记器按 Responses 的框组和历史归属提交永久 ID，头部、左腕或右腕任一视角均可提供身份。SAM3 轮廓和有效深度用于后续几何测量。
3. **执行。** 注册表把技能名关联到 Pydantic 参数模型和 handler。每次调用先检查布尔前提、参数和条件契约，再执行。运行图按结果选已声明的边，边有最大遍历次数。`empty` 是选择或余件查询的业务结果。节点首次返回 `failure` 或 `unknown` 时，运行器保留诊断与已派发动作的回执，并结束本次运行。
4. **验收。** 单件需要原件、来源、同一次搬运的执行臂以及目的地证据。指定 ID、指定数量与清空来源采用不同核对方法。根任务结束时，核对配置的观测关节和双臂到位证据。若指令明确要求双臂回到任务开始时的关节位置，编译规则将整项任务标为不支持。[任务规格](../src/tianji_agent/task_graph/graph.py) · [Responses 编译](../src/tianji_agent/orchestration/responses.py) · [技能注册与契约](../src/tianji_agent/task_graph/registry.py) · [图执行器](../src/tianji_agent/runtime/native_graph.py)

| 需要回答的问题 | 记录在哪里 | 使用规则 |
|---|---|---|
| “这还是刚才那件吗，最后一次在哪里看到？” | 每个实验的 `data/state/instances/<run_id>/object-memory.sqlite3`。对象、观测、掩码、操作历史与变化记录写入 SQLite，`ObjectMemory` 提供运行时对象视图 | 临时图像分组由登记器分配或匹配永久 ID，同帧一对一。一件暂时看不见时保留最后测量及时间。新实验有独立实例库 |
| “哪件已领取、哪件交付、加工产物来自谁？” | 任务进度账本、实体操作和交付回执 | `all` 可以在后续帧加入新物体。交付件保留原 ID 和回执，可见时继续关联，不计入本轮余件。拆包停机后由 `verify_unpack` 结合加工前后三图确认产物，再以独立永久 ID 登记并记录与输入的谱系 |
| “这张图和这条路径还能用吗？” | `SpatialMemory` 记录已发布场景、`scene_token`、数据库版本、来源帧和失效层。`MotionPlanBinding` 绑定目标、目的地、执行臂、代次、观测 ID、场景及设置哈希 | 动作或数据库变更可能使观测、某个物体层或计划过期。执行节点重新核对绑定与实测起点。重新看到目标和重新发布可用于规划的图，是两个步骤 |
| “以前哪类编排失败过，怎样复盘？” | `data/state/compilation-memory.sqlite3` 按技能契约和配置指纹保存编译与执行失败证据。每次实验另在 `data/experiments/<分类>/<开始时间>/` 保存事件、模型输入输出、观测、碰撞快照及可用的视频 | 编排记忆给下一次编译提供失败上下文。物体当前是否存在、是否持有或已交付，仍由本次实验的证据确定 |

[实例登记与事务](../src/tianji_agent/memory/registration.py) · [对象数据库](../src/tianji_agent/memory/database.py) · [空间记忆](../src/tianji_agent/memory/spatial.py) · [任务账本](../src/tianji_agent/runtime/task_ledger.py) · [计划绑定](../src/tianji_agent/task_graph/manipulation.py) · [编排记忆](../src/tianji_agent/orchestration/compilation_memory.py)

<a id="instance-audit"></a>

### 逐件执行时，身份、验收和位置怎样配合

每次实验有独立的实例库。某件原料第一次被领取后，任务账本保留它的 ID。已交付、这帧看见、知道当前位置是三件不同的事。开爪时按本件、目的地、执行臂和反馈登记物理释放。`verify_release` 核对本件的开爪和上撤，`verify_placement` 在本次上撤后关联原 ID、核实落点关系，确认后才登记交付。紧接拆包时，同一次 Responses 还要确认本件直接在桌面上。`task1` 交付后可将粉件留在 A 位，下一件沿用其已交付身份并保留可见占据。遮挡和视野外会保留最后一次测量的时刻。

每次进入 task1 或结束根任务时，先核对同一控制会话和运动轮次的实测状态。双臂静止、14 个关节各自距配置值不超过 1°、两爪实测均达到 10000 且双臂下使能才可使用该位姿。需要图像的技能另行核对目标、帧和动作回执。 两种拆包共用 `unpack_v1`，原地使用 `observed`，搬运后使用 `released`。两种入口都须确认本件在桌面。Agent 在首次读到推理进度 60 秒后请求停止，确认有动作帧且策略已结束后，`verify_unpack` 在当前位置采新三图验收。

补抓时，当前件的领取关系保留。恢复用新观测寻找同一 ID。运行时只处理观测失败、抓取规划失败、空抓、放置规划失败和放置失败五类恢复。已经完成的件按交付回执排除。超出可恢复范围或仍无法区分原件时，会保留诊断和既有回执。跨实验重新启动会使用另一份实例库。

**空间顺序。** “左侧盒子里的粉件”指定来源盒，自身没有规定两个粉件谁先取。“从左到右逐个取”约束取件顺序，“从右到左”则相反。Responses 关联当前实例并给出顺序，程序在同帧对照目标水平中心。能看见头图目标时采用当前框中心，只在腕图可见时将实测中心投到头部相机的标定坐标系。排序冲突、首件缺少测量或两中心处于同一像素列时，观测恢复重新确认。进入任一盒子或从该盒取物还需核对已绑定盒体的当前几何。

| 仿真回放 | 已核对的事实 |
| --- | --- |
| 从右到左逐件放 A（历史归档） | 首帧候选水平列为 37、11，先取右件。首件在 51.24 秒通过释放验收，69.72 秒才选第二件。两件完成，共 113.26 秒。 |
| 从左到右逐件放 A（历史归档） | 首帧候选水平列为 8、38，先取左件。两件完成，共 109.32 秒。两场仿真的 ID 分别分配。 |
| 新版逐件放 A（历史归档） | 任务未限定两件的取件顺序。两件通过验收，共 110.18 秒。 |
| 新版规划失败、抓空与观测恢复（历史归档） | 隔离仿真中给 #2 注入一次抓取规划失败，给 #4 注入一次抓空。两件分别恢复并各交付一次。最后一次清点遇到观测不足，重新观测后结案，共 166.05 秒。 |
| 运输途中掉落（历史归档） | #2 已交付。#4 掉落，事件 407 进入恢复，513 返回，514 从原件的放置规划继续，559 通过 #4 的释放验收。 |

#### 物体数据库字段审计

每个实验的 `object-memory.sqlite3` 有五张业务表。以下核对了两个顺序实验、普通搬运、掉落和已登记拆包产物的历史库，并追踪登记、关联、规划、任务结算和回放的读取路径。

| 业务表与全部列 | 使用者与作用 |
| --- | --- |
| `entities` · `id`, `creation_key`, `initial_json`, `state_json` | 分配实例 ID、避免重试重复登记，分别保留首次登记与最新状态。 |
| `history` · `sequence`, `entity_id`, `event_key`, `kind`, `payload_json`, `recorded_at` | 记录身份依据、动作、回执和技能检查点。`event_key` 防止同一事件重复写入。相邻同状态且满足复用条件的载荷可引用旧序号。 |
| `captures` · `observation_id`, `metadata_json`, `rgb_npz` | 为带时间的身份证据提供原始图像、可用深度和标定。 |
| `instance_masks` · `observation_id`, `entity_id`, `masks_npz` | 按曝光和实例读取各路掩膜，支持历史参考及回放。 |
| `object_changes` · `revision`, `entity_id`, `state_json` | 按提交版本维护每个永久 ID 的最近一次实测实体。操作位姿失效单独记录。 |

下表覆盖当前 `ObjectRecord` 接受的 48 个顶层字段，含兼容旧记录的字段。任务账本另存领取顺序、根输入与尚未完成的义务。

| 实例字段 | 当前用途 |
| --- | --- |
| `id`, `kind`, `color`, `description`, `world_key`, `roles` | 实例主键、世界范围、物理角色和外观描述，用于登记、匹配、测量或碰撞层。 |
| `appearance_keywords`, `segmentation_query` | 感知的外观与分割提示。普通新登记的关键词常为空，实际分割查询仍有用途。 |
| `initial_parent_id`, `initial_reference` | 有初始父实例时恢复来源，保存首次参考、观测编号、位置、候选框和声明。加工谱系有独立字段。 |
| `reference_camera_id`, `reference_observation_id`, `bbox`, `identity_source`, `registration_basis`, `identity_request_hash`, `current_identity_proposal` | 找回具体图像和框，追溯该帧如何绑定永久 ID。主参考相机可以是腕相机。 |
| `asset_id`, `geometry_policy` | 对应 CAD 资产及几何建模方式，供相关路径使用。 |
| `asset_source`, `geometry_policy_instruction` | 保留来源或旧建模说明，可计入观测输入版本。审计未发现控制流程直接以这两个值作出决策。 |
| `status`, `visibility`, `observation_id`, `last_visibility_evidence`, `tracking_loss`, `retirement` | 分开表示实例生命周期、当帧可见性、最后证据、跟踪中断和退出原因。 |
| `visual_visibility` | 兼容旧字段。当前序列化已排除，由 `visibility` 表示可见性。 |
| `last_position_measurement`, `geometry_reference`, `observed_support`, `current_region`, `confirmed_observation_id` | 分别记录带时刻的测量、几何版本、支撑关系、区域及确认帧。机器人仅用满足本步骤时效要求的测量。 |
| `observed_landing` | 回放可显示已有独立落点测量。三相机视觉验收记录定性空间关系，六自由度落点需有独立测量。 |
| `transport_status`, `last_motion_receipt`, `visual_release`, `box_release_feedback`, `surface_release_feedback` | 连起抓持、挂载和释放。历史命名 `visual_release` 承载动作与反馈关联，当前放置验收读取绑定回执。 |
| `container_entry`, `surface_release`, `transfers` | 绑定本次投盒或桌面交付，保存多段搬运与去重依据。 |
| `processing_history`, `input_entity_id`, `output_entity_id`, `processing_skill`, `process_id`, `creation_evidence` | 在同一次加工中链接输入和产物，防止重复创建，供后续定位与整件验收。 |

已停止登记 `first_head_relations`、`last_head_relations` 及初始参考中的 `head_bounds`。旧库的 4 件普通搬运样本有 75 条历史，其中 11 条专门记录头图两两方位。在新版从右到左的实验中，同样是 4 个实例、3 帧、7 组实例掩膜，共 64 条历史，方位登记为零。旧实验仍可回看原始历史。选臂、生成抓姿和轨迹规划等技能也会在实例历史留下检查点，主要用于追溯，相同物理状态可以由历史序号引用。

[实例字段定义](../src/tianji_agent/memory/contracts.py) · [当前方位核对](../src/tianji_agent/memory/head_relations.py) · 数据库回放（历史归档）

<a id="planning"></a>

## 从 GraspGen 位姿到可执行的抓放轨迹

### 候选从哪里来，坐标怎样换算

**未知物体。** 每个 RGB 掩码独立核对深度。至少有 30 个有效深度点且深度覆盖率至少 50% 的视角可以贡献几何。有效深度像素数指当前实例掩码内标记有效、有限且大于零的深度像素总数。按剔除机器人和分配重叠像素后的轮廓统计，先于边界腐蚀、去桌面和体素去重。有效深度覆盖率用于准入。剔除桌面点时同时检查实测桌面范围和到平面的距离，保留桌外与桌面等高的物体点。首帧编排和后续定位时，Responses 按各路当前 RGB 框出实例可见部分，不推测画外边界。目标被画面边缘裁剪或从斜侧看到都可以选取。清点时，仅见边缘也能证明有余件，判空仍需覆盖来源。无 CAD 取件在剔除机器人和重叠像素、清理边缘后，保留的深度点需覆盖原 SAM3 掩码的至少一半，并通过去桌面、去重和连通性检查。普通目标、黑件和左右盒的几何只用头部相机 3。头部缺测时保留视觉身份，不切换到腕部深度。task1 从左盒取粉件送往桌面 A 点时，OBB 和 GraspGen 只用左腕相机 2。左腕不可用时按观测缺口处理，不切换相机。取件深度覆盖率不足时报告 grasp_view_has_insufficient_mask_points，按图中 observation 授权补看一次。已在观测位就原地取得新三图，否则须空手、上一步动作已核实、避障图和规划均通过才回位。仍不合格就停止。OBB 和 GraspGen 使用同一路实测点。Agent 将基座系点云减去均值，作为平移后的局部点云，场景点数组为空。模型配置为 `robotiq_2f_140`。同一输入调用四批 top-100，预算 400，按分数降序、批号和批内索引稳定排序。一次抓取规划消费这一轮固定候选池。[深度准入](../src/tianji_agent/perception/instances/association_depth.py) · [选取测量视角](../src/tianji_agent/perception/geometry/object_surface.py) · [GraspGen 调用与排序](../src/tianji_agent/planning/services.py) · [候选池轮次](../src/tianji_agent/planning/grasp/sampling.py)

GraspGen 返回 Robotiq 接触 TCP。Agent 还原点云原点后，把接触位姿沿局部 Z 退回 195 mm 到模型安装端，再沿同一方向前进 185 mm 到天机指端。对分数排序后的原始编号 i，保留天机指端原方向（2i）和绕局部 Z 轴转 180° 的方向（2i+1）。两个方向共用原始评分，X、Y 同时反向，Z 和指端中心保持不变。每个方向只应用一次 `rag_mount_advance_m`。默认总前移 20 mm，其中 10 mm 补偿夹爪长度差，指端比 GraspGen 接触点沿局部 +Z 深入 10 mm。回放分别记录原始编号、旋转角度和候选编号。[TCP 标定与变换](../src/tianji_agent/robot/frames.py) · [伸入与指垫检查](../src/tianji_agent/planning/grasp/poses.py)

**张爪能否容纳物体。** 把本次测得的目标表面转入候选指端坐标系。在实体指垫覆盖的 Y、Z 带内取点，检查其 X 向两端是否落在两片张开指垫内沿之间。内沿约在 −50.105 mm 和 +49.481 mm，名义开口约 99.586 mm。带内没有实测点与跨度超出开口会记录不同的拒绝原因。**有已注册 CAD 的物体**走离线库路径，用实测 `T_world_source` 放置已标定的指端抓姿。CAD v2 按库序展开基本姿态及绕自身 Z 轴 180° 的变体，抓取深度取库内标定值。已知 CAD 的库或来源不匹配会报告诊断。[指垫带定义](../src/tianji_agent/planning/grasp/poses.py) · [CAD 抓姿库](../src/tianji_agent/cad/grasps.py)

### 哪些位姿可以交给规划器

基座 +X 向前、+Y 向左、+Z 向上。指端 TCP 的 +X 是闭合轴，+Z 是接近方向。普通抓放默认开启三项限制，各 45°，可关闭。`task1` 抓取、补抓和放置始终应用独立上限，默认各 15°，放置目标继承所选抓姿的旋转。两组角度均可在「抓取/放置姿态限制」中预览和修改。零滚转参考为本臂朝内方向，左臂 A 取基座 −Y，右臂 B 取 +Y。绕指端 +Z 的滚转、+Z 偏离前下扇区的夹角、+Z 的外偏角只在候选筛选时核对。开闭爪的到位依据是实测七轴，开爪前另用当前关节核对挂载碰撞。两种抓姿来源还要经过指垫开口、工作空间、IK 和碰撞检查。[共用的指端姿态判定](../src/tianji_agent/planning/tcp_orientation.py)

IK、单臂和双臂规划按 Marvin SDK 与 URDF 关节区间的交集分别设置上下限。对插值后的指令逐点检查 J6、J7 的耦合范围，越限轨迹禁止下发。

绑定当前物体、目的地、同步三图、实测支撑面和碰撞场景后，`perceive_placement_zone` 调用 Responses。在抓姿生成前启动异步请求，根据全开手指尺寸、障碍和支撑条件生成 4 个 CAD 或 OBB 六维释放位姿。无解或证据不足时返回空列表。每个候选使用 Link_Base 下物体坐标系原点 XYZ（米）和四元数 xyzw。程序保持 XY 和旋转，沿世界 +Z 偏移 0、5、10、15、20、25、30、35 mm 得到 32 个候选。

当且仅当本段目标是粉色物体、来源是左侧盒子、目的地是桌面 A 点时，调用完整 `task1`，包括拆包前的中间搬运。指端 XY 取 A 点配置值，Z 取该点实测桌高加 105 至 140 mm，间隔 5 mm，8 个候选同批求解，低位优先。演示保持抓取时的指端旋转。挂载球和夹爪球使用规划配置的碰撞间距（默认 0 mm），不额外增加平面净距。到位开爪后上撤 150 mm，核对回执、回位验放，验放通过才登记交付。普通搬运不能绑定 A 点，也不能把用户指定的 A 点改成普通桌面。

按执行臂核对已启用的三项姿态限制，对通过的 GraspGen 候选检查目标在实际方向上的指垫开口。CAD 抓姿按工件截面求两指闭合至首次接触时的共同关节角。以较浅一侧的指垫前沿计，沿局部 +Z 的闭合伸入量须严格大于 15 mm。全行程指尖不能越过工件，双侧指垫连续覆盖至少 16 mm。直接在桌面取件时，按离线全行程几何核对指尖净距，须大于 5 mm。规划后按抓取终点 FK 复核 CAD 闭合伸入量、指尖边界、指垫覆盖和桌面净距。规划后按进抓终点的实际 FK 核对张开手指与非目标实测表面的干涉。抓取规划只求接近、进抓和上提路径。抬升后确认持物并挂载，才由 `plan_place` 求解带载放置路径。

抬升、验握和挂载完成后，按实际挂载和全开手指几何复核净距、边界及已启用的姿态限制。淘汰不合格的候选，保留原始编号和位姿。cuRobo 从当前实测关节出发，在可行候选集中求解带载路径。对每个物体候选与抓姿，按 `T_world_tcp_release = T_world_object_release @ inv(T_world_object_pick) @ T_world_tcp_grasp` 计算指端位姿。校验失败或设备异常时停止。全程核对机械臂、手指和挂载碰撞，开爪后保留挂载上撤，完成后脱附。

### 点云使用规则

一次观测可以产生多种输入。融合限于同一代次、同一观测、同一实例或已绑定的支撑区域。每一路以本相机的标定把掩码内的有效深度投影到基座系，去除机器人自身。重叠体素保留一个原始测量点。只有一路合格时使用该路。关键输入缺失时上报观测或点云不足。匿名碰撞地图仍只使用头部 TSDF/ESDF 与已保存场景。

| 用途 | 使用的几何或图像 | 选取依据 |
|---|---|---|
| 无 CAD 物体的点云 | 选定一路实测点，按 1 mm 体素去重，最大连通分量至少 30 点并超过一半 | 普通目标、黑件和左右盒的几何只用头部相机 3。头部缺测时保留视觉身份，不切换到腕部深度。task1 从左盒取粉件送往桌面 A 点时，OBB 和 GraspGen 只用左腕相机 2。左腕不可用时按观测缺口处理，不切换相机。OBB 与 GraspGen 共用这一路清理后的点云。中心、物高、碰撞与挂载共用同一份 OBB。 |
| 已知 CAD 配准与跟踪 | FoundationPose 接收一路对齐的 RGB、深度、掩码、相机内外参和已知 CAD 网格 | FoundationPose 对工件和左右盒只使用头部相机 3 的同帧掩码与深度，要求至少 33 个有效深度像素。工件和盒体直接使用 FoundationPose 返回的 6D 位姿。Agent 只做坐标变换，不用深度、轮廓或点云二次验收、拟合或修正位姿。 |
| 桌面 cuboid | 从一路桌面掩码剔除前景和机器人，拟合平面、可见边界和模型 | 桌面和显式彩色桌面标记只用头部深度。桌面 A 使用配置的基座系 XY。桌面遮挡时可复用同代、来自头部测量的有效桌面。缺少有效头部测量时报告观测失败。 |
| GraspGen | 送入单路目标掩码深度 | 直接使用本帧的 OBB 拟合点云，与执行臂无关。已匹配 CAD 的物体使用离线抓姿。 |

相机 3 为头部、2 为左腕、1 为右腕。实例视角至少有 30 个有效深度点，深度覆盖掩码至少 50%。
### cuRoboV2-Fast 怎样判定能抓、能放

cuRobo 的单臂、双臂、批量规划和 IK 均按双爪全开建模（A、B 夹爪驱动关节均为 0 rad）。固定臂仍采用实测七轴姿态。抓取从当前实测关节独立规划预抓、进抓和抬升。预抓目标沿夹爪工具 −Z 距抓取点 150 mm。从当前姿态到预抓点允许绕障。进抓沿工具 +Z 跟踪直线参考，闭爪后沿基座 +Z 跟踪 150 mm 抬升参考。抓取终点 FK 用于手指几何检查。闭爪前的到位依据为实测七轴。抓取规划阶段不拟合挂载球。

在线 GraspGen 对同一目标点云连续请求四批 top-100。服务复用仅由该点云确定的去离群点结果，每批各自采样、打分，并在 GPU 上稳定排序。CAD 和在线抓姿共用同一套天机指端实体检查。cuRobo 的指令碰撞复核复用由连杆、关节、碰撞连接关系和球数确定的模板，每个物体都重新装入实测球心与半径，并绑定当前世界和场景净距。[GraspGen 服务](../../tianji-algorithms/algorithms/graspgen/service/graspgen_service/service.py) · [指令碰撞复核](../../tianji-algorithms/algorithms/curobov2fast/robot_service/src/curobov2fast_robot_service/carrying.py)

- **求解。** 机器人服务使用 cuRoboV2-Fast v0.9.0 的公开 IK、运动规划、FK 和碰撞查询接口。当前构造器沿用 SDK 默认图规划器 PRM 和启用的轨迹时间优化。CAD 和 GraspGen 都按筛选后的顺序分批，每批最多 32 个独立抓姿。每批只调用一次 `BatchMotionPlanner.plan_grasp`，每个抓姿分别返回预抓、进抓和抬升的结果。cuRobo 内部以 5 mm 位置精度和 0.05 rad 旋转精度求解 IK，批量抓取每个问题默认使用 16 个 IK 种子、2 个 TrajOpt 种子。抓放沿用原生笛卡尔求解结果。放置三段的末点误差仅作记录。抓放执行以编码器与所选轨迹终点的逐轴偏差验收。执行前仍须检查关节限位、轨迹衔接和碰撞。[机器人规划器构造](../../tianji-algorithms/algorithms/curobov2fast/robot_service/src/curobov2fast_robot_service/backend_builder.py) · [SDK 默认配置](../../tianji-algorithms/algorithms/curobov2fast/upstream/curobo/_src/motion/motion_planner_cfg.py) · [Agent 规划入口](../src/tianji_agent/planning/services.py)
- **抓取。** 预抓目标沿夹爪工具 −Z 距抓取点 150 mm。从当前姿态到预抓点允许绕障。进抓沿工具 +Z 跟踪直线参考，闭爪后沿基座 +Z 跟踪 150 mm 抬升参考。`plan_grasp` 三段均按夹爪张开、尚未挂载物体的几何规划。这三段都忽略执行夹爪的 Link3、Link4 碰撞球。闭爪前核对七个实测关节与进抓段最后一帧，每轴误差须 ≤ 1°，闭爪后从关节反馈复核抬升起点。[接触连杆规则](../src/tianji_agent/robot/gripper_geometry.py) · [抓取执行与起点复核](../src/tianji_agent/runtime/runner.py)
- Agent 只发开合终点。仿真和真机普通抓放时，Base 从执行爪的实测开度平滑过渡到全闭 0 或全开 10050。开合速度在 Base 的「夹爪 → 实时目标 → 高级设置 · 开合速度」中设置。Base 和 Agent 的手动闭合按钮共用 0.5× 至 4.0× 设置，普通任务闭合固定 2.0×。张开仍共用 0.5× 至 2.0× 设置。默认设置均为 1.0×。4.0× 全程闭合的标称指令时长约 0.45 秒，实际到位取决于反馈。VLA 沿用独立控制。保存只影响下一次开合，不下发指令。最后一条指令发出后才开始计算到位超时。同一最终指令下连续取得 5 次时间戳递增的反馈。后 4 次均在首个读数 ±50 内，超出就从新读数重计。闭爪在任意开度停稳后都先抬升。张开还要求全部读数在 10000 到 10050 之间。上传前若超出稳定窗口就复核同一指令下的新窗口及关节起点。Base 在预张开后接近、闭合后抬升、释放后上撤的轨迹上传前复查执行爪的指令和实测状态。持物判断仍在抬升后。取消或超时会阻止下一段轨迹。普通抓放的开合曲线不改设备速度和力矩设置，不用于回放或 VLA。
- 预抓、进抓和抬升只豁免执行爪两侧的 Link3、Link4，Link2 参与碰撞检查。正式挂载时，挂载物可以与执行爪的全部碰撞球相交，包括底座和两侧 Link1 至 Link4。腕部相机、安装座及其余机械臂仍与挂载物避碰。夹爪和挂载物均检查环境与另一臂。全开到位后从释放点的静止关节位姿上撤，不继承上一段的采样间隔和导数。
- **持物**　抬升并确认持物后立即建立挂载，无需等待放置候选。验握成功后由 cuRobo 的 AttachmentManager 挂载。三段放置规划、开爪前后的实测检查和回放共用同一组球，上撤后解除挂载。每臂默认预留 32 个槽位，上限 64。黑件 CAD 球库含 32 球，槽位不足时在抓取规划前报错，禁止截断。[持物参考生成](../src/tianji_agent/planning/place/surfaces.py)
- **放置** 抬升、验握和挂载完成后，按实际挂载和全开手指几何复核净距、边界及已启用的姿态限制。淘汰不合格的候选，保留原始编号和位姿。cuRobo 从当前实测关节出发，在可行候选集中求解带载路径。
- **派发。** 每条 cuRobo 轨迹只用原始关节位置、速度、加速度和采样间隔做一次五次 Hermite 插值。默认每个区间扩为 3 段，N 个原始点得到 3 × (N − 1) + 1 个点。Base 缓冲接口的 20 ms 名义播放周期用于计时和速度、加速度检查，不参与补点。放置时实测起点与首点逐关节偏差在 1° 内，按原点列下发。单臂运动时固定另一臂的实测姿态，双臂运动时按同步进度检查。保留 cuRobo 自碰撞、双臂、环境和持物检查，不再对两臂任意不同时刻施加额外的 30 mm 净距。Agent 通过 Robot Bridge 提交的轨迹由调用方校验碰撞。Base 控制台的 Marvin 碰撞扩展默认额外间距为 0 mm，两臂凸包接触或相交时仍拒绝执行。[轨迹后处理](../src/tianji_agent/planning/trajectories.py) · [指令验证](../../tianji-algorithms/algorithms/curobov2fast/robot_service/src/curobov2fast_robot_service/carrying.py)

GraspGen 和已预热的 cuRobo 抓取规划在可用显存满足 22 GiB 的联合预算时可以并行。模型启动和维护遵循独占调度。

2026-12-11 在 RTX PRO 6000 Blackwell 上以同一黑件和右盒点云进行开、关录像对照。旧实时四视角渲染把 8 个候选的模型用时从约 3 秒推高到约 9.3 秒。当前仿真任务中只采样原生状态，结束后按原时间戳在后台渲染四路 RGB 并编码。模型 8 个候选在关闭、开启、再次关闭录像时分别为 2.86、3.01、3.06 秒。在旧的 50 步参数下，32 个多区域候选分别为 12.72、12.61、12.63 秒。新任务对下一帧回放渲染有优先权。同份点云对照改用 10 步后，32 候选在黑件上用时 3.54 至 3.66 秒，在粉包上用时 4.02 至 4.11 秒。这是两份点云的计时，放置成功仍由带载规划与执行核验决定。

服务在开始监听前预热感知和规划模型，按当前注册表检查就绪状态。

相机分割的 CUDA Graph 使用专用的单帧正运动学工作区。变长批次的几何计算使用独立缓冲区，避免重新分配相机图已捕获的显存地址。显存分配失败单独报告。若发生非法地址等致命错误，cuRobo 从 GPU 准入到请求结束同步均会废止当前场景与挂载、拒绝后续请求，并让故障进程退出。服务重新就绪后，规划须重新绑定实测场景和实际夹持状态。

<a id="mapping"></a>

## 碰撞场景怎样建立与更新

Isaac 仿真把同一次物理采样的头部 RGB、深度和关节反馈交给 Base。移动机械臂后，RTX 的首次渲染可能仍输出上一姿态的图像。仿真渲染进程现在保持该快照静止，等当前姿态的 RGB 和深度就绪再发布一次曝光。cuRobo 根据该曝光的两臂和夹爪关节，以及含相机及支架的机器人模型生成掩膜。匿名层在头部深度剔除自体后融合 TSDF，再重算 ESDF。两次早期深度更新中，画面里的机械臂位置与上一曝光的关节吻合。对同一回位阶段，修复前的一幅图有 101 个位于基座 Z 高于 0.72 m 的匿名表面体素，修复后的归档图中为 0。这里的高度仅用于对照回放。

| 时机或层 | 使用的证据 | 发布规则 |
|---|---|---|
| 首次建图 | 同步三图和该帧两臂的实测七关节 | 初始化碰撞场景。各相机曝光及发布前的反馈与采集参考逐关节核对，容差 1°。任务可从实测起始姿态开始 |
| 显式物体和桌面 | 已登记 CAD 用当前配准姿态，无 CAD 物体用同一实例选定的实测点拟合各自的 OBB。桌面 cuboid 只用头部相机 3 的有效深度拟合。敞口盒用实测姿态的盒壁与盒底 | 以永久 ID 发布具名层。未领取的同批物体在搬运当前件时仍是障碍，帧级临时障碍随下一版地图替换。容器保留中空结构，桌面支撑高度在目标 XY 上求值 |
| 场景中的匿名环境 | 固定头部相机 3 的深度，结合实测机器人状态、已提交模型 | 从空 TSDF 融合当帧深度后，对场景中的显式模型去重，再重算 ESDF。无 CAD 物体按实测 OBB 沿自身三轴向各面外扩 20 mm，清理范围内重复的匿名体素，随后重算 ESDF。清理范围不改变 OBB 尺寸。桌面 cuboid 每面外扩 20 mm，实心 CAD 用实体和距离真实表面 20 mm 的带，敞口盒只沿壁底处理。 |
| 重新建图 | 本次提交版本下各 ID 最近一次建成的实体与本次同步三图 | 实体逐 ID 读取，历史测量只供避障。匿名体素仅来自当前头部深度。没有当前 Responses 和已提交的观测不能建图。 |
| 确认下一件 | 当前有效的验收三图或运动后新三图、来源覆盖和领取顺序 | 需要继续取件时，这个新视角可用于更新下一件的碰撞场景。已确认清空时，可直接做整项验收。同一轮观测、同一数据库版本、排除状态及目标均匹配时可复用已发布场景 |

桌面 cuboid 只用头部相机 3 的有效深度拟合。重测桌面时按当前有效的支撑平面与桌面范围发布碰撞层。不以跨帧桌高差或可见边缘变化要求重置。避障使用最近一次测得的桌面，注明原始测量帧。操作所需的支撑位姿失效时必须重新测量。补抓需要更新支撑时，直接采用本帧头部测得的有效桌面，不比较前后桌高或可见边缘。当前支撑范围仍用于放置和碰撞检查。保留测量来源、法向、尺寸与机器人净距检查。

**每次更新都要核对当前三图的 Responses 定位。** 数据库按永久 ID 提供截至同一提交版本最近一次成功建立的实体，当前头部相机提供匿名深度。相机标定、曝光时间和实测关节用于把深度变换到基座系，并剔除机器人本体。

例如，从左盒取一件粉件放到 A 后，原抓取位姿已失效。本件在验放三图中按原 ID 定位，若需要移动则用头部重测 OBB。本件或盒子测不全时，各自取数据库中最近一次成功的 OBB 或 CAD，保留原位姿和测量时间，直到重新测量、确认移除或消耗。盒沿遮挡的匿名区域保持未知，只有本帧可见的深度参与积分。

头部深度不可用、当前三图证据不全或必要碰撞层缺失时阻止发布。`collision_scene_decision` 记录测量帧、请求、版本与操作依据，`collision_scene_archived` 保存各层的原始测量来源和本帧覆盖。

A 点仅限 `task1` 使用。子图核验开爪和上撤，外层核对同件视觉交付。下一件不要求移走上一件，保留已交付件的永久 ID 和头部可见占据。

工件和蓝盒沿用同一条位姿处理路径。先用相机外参把 FoundationPose 原生输出转换到世界坐标，黑件按模型坐标系换算离线抓姿和挂载球。盒底、盒沿和内腔边界由 CAD 模型和该位姿计算。盒内若有 CAD 未建模的衬垫，垫面可能高于模型内底。抓姿、放置和碰撞仍按各自的约束检查。[位姿绑定](../src/tianji_agent/cad/registration.py) · [内腔几何](../src/tianji_agent/cad/placement_region.py)

`update_scene` 按当前测量更新同一碰撞场景。清点、选件和来源核对只需当前证据。确需空手运动时使用默认参数，搬运在目标和目的地核对后用 `bind_target=true` 绑定本次实测目标，连续抓放共用该场景。回位要核对当前三图的 Responses 和已提交的测量，绑定本件动作或授权恢复。拆包在停机后就地验收，需要搬运黑件时复用验收帧测量抓取几何。新 RGBD、数据库新记录、已发布碰撞图分别有自己的版本，计划使用其中已核对的组合。[更新碰撞场景](../skills/update_scene/SKILL.md) · [地图与来源绑定](../src/tianji_agent/scene/objects.py) · [地图失效与发布](../src/tianji_agent/memory/spatial.py) · [匿名层融合](../../tianji-algorithms/algorithms/curobov2fast/robot_service/src/curobov2fast_robot_service/workspace_mapping.py)

## 如何区分释放预检和轨迹规划失败

`prepare_placement` 出现 `release_support_clearance` 时，该候选尚未进入放置轨迹求解。按实测支撑面的法向比较挂载球、物体模型和夹爪净距。负值表示几何穿过支撑面。仅黑件 CAD 使用与网格哈希绑定的离线球，按抓取变换把球心转到指端坐标系，保留半径。蓝盒使用 CAD 网格配准和避障，不配置挂载球。实测 OBB 按长宽高在预算内选择单格对角线最短的规则网格，格心为球心，半对角线为半径。每个球包住对应格子的八角，覆盖范围针对实测 OBB，不能推断遮挡部分。

查看 attachment_geometry 的 fit_method、sphere_count 和 OBB 的 grid_shape 可核对建球方式、实际球数和各轴分格数。

旧版拟合在 12 月 20 日 02:01:34 的演示中取桌面上方 100 mm 的指端释放位。模型最低角离桌面 8.85 mm，全开夹爪净距 82.76 mm。原生拟合在 32 球预算下返回 3 个球，其中一个穿过平面 7.28 mm。保持 OBB、抓姿和释放位不变，一次离线 64 球预算拟合返回 6 个球，最小净距为 2.61 mm。该结果仅说明本次平面预检可过，未测轨迹或执行。预算和释放高度均保持原值。

<a id="arrival"></a>

## 抓放、回位与让位共用逐轴 1° 到位容差

Base 对每条臂分别计算七个关节反馈角与目标角的最大绝对偏差 `max_i |q反馈[i] − q目标[i]|`。以下到位容差均包含边界。

**指端坐标如何得到。** 在真机和仿真中，Agent 将反馈关节角送入 cuRobo 做正运动学（FK），再应用从安装端到指端的标定偏移，算出基座坐标系中的指端位置。动作到位比较本臂编码器和已检查轨迹的终点。回放中的指端坐标用于记载姿态和变换持物几何。工具标定误差、受载变形等也会影响实际指端位置。核验真机指端相对实物目标的绝对误差需要独立的位置测量。[Base 关节反馈](../src/tianji_agent/robot/base_client.py) · [反馈关节角到指端位姿](../src/tianji_agent/robot/gateway.py) · [指端标定偏移](../src/tianji_agent/robot/frames.py)

| 判定 | 参考位置 | 阈值及动作 |
|---|---|---|
| 普通抓取、放置轨迹到位 | 本段轨迹的目标关节角 | 逐关节 ≤ 1°。工作台以 `0.017453292519943295 rad` 保存。Base 还核对空闲和连续三次稳定反馈 |
| 复用静止观测、建图及派发前复核 | 所比较的采集关节或已做碰撞检查的轨迹起点 | ≤ 1°。超出时旧观测需要更新，旧轨迹起点或本次实例测量证据失效 |
| 返回配置观测位 | 工作台配置的 A、B 观测关节 | 每臂独立检查七个关节，最大偏差 ≤ 1° 即达标。Base 的轨迹到位容差同为 1°。双臂均在范围内且空闲时跳过关节运动，仍须确认双爪全开。只一臂超出时只规划、下发该臂。两臂都超出时才做双臂规划 |
| 抓取闭爪、放置开爪 | 最后进抓段或放置下降段的关节终点 | 每轴 ≤ 1°。开爪回执用同一份 Base 反馈核对七轴终点与夹爪全开计数 |

例如 A 臂最大偏差 1°、B 臂 2° 时，接口名仍为 `plan_dual_observation`，请求中会有 `moving_arm="B"`。服务转入单臂关节规划，把 A 固定在当下实测关节，检查两臂碰撞，最终 Base 的运动回执只列 B。Agent 下发前按 1° 核对起点。Base 另有独立的 3° 起点预检，回位终点仍按 1° 验收。[观测位判断](../src/tianji_agent/planning/observation_motion.py) · [按臂派发](../src/tianji_agent/runtime/runner.py) · [回观测位的地图前提](../src/tianji_agent/robot_skills/return_pose.py) · [Base 起点预检](../../tianji_base/extensions/operations/robot-bridge/finite.py) · [Base 到位回执](../../tianji_base/extensions/operations/robot-bridge/execution.py)

例如，桌面 A 的一次仿真放置回放中，最大关节偏差为 0.227°，由关节反馈算出的指端与目标相距 5.015 mm，两者朝向相差 0.610°。0.227° 满足当前关节到位条件。其余两个数来自 FK。`ik_position_threshold_m` 用于求解器。到位后仍需核对当前关节下的开爪碰撞。[指端位置计算](../src/tianji_agent/robot/frames.py) · [开爪回执核对](../src/tianji_agent/robot_skills/transfer_receipts.py)

<a id="skills"></a>

<a id="algorithm-recovery"></a>

**Base 到位超时。** 抓放、回位和让位均采用逐轴 1° 的到位容差。到位仍须当前会话的新反馈、控制器结束与连续稳定样本。仅当原截止时关节误差仍明显收敛，或已进入容差但稳定样本未收齐，Base 最多再读 3 秒反馈。最终指令下发后，Base 只计入同一会话、同一指令且时间戳递增的反馈。连续 5 次读数中，后 4 次与首个读数之差均不超过 50 计数。超出时从新读数重计。闭合到 0 可在任意开度停稳，即使低于 300 也先抬升。张开到 10050 还要求这 5 次读数都在 10000 至 10050 之间。轨迹上传前复核同一指令和读数，若开度移出窗口就重新确认稳定并核对关节起点。超时只能报错。夹住物体与到达空闭行程终点有独立回执字段。持续超差会保留 `arrival_timeout` 与最近的误差序列。真机的绝对指端空间误差需要独立测量。[Base 到位判据](../../tianji_base/extensions/operations/robot-bridge/execution.py)

在 A 区释放并上撤后，先核对开爪和上撤回执，随后在当前位置验放。需要回位时沿用验放的定位结果和当前三图更新避障图。

<a id="recovery-subgraphs"></a>

### 当前有哪些子图，在哪里验收

固化图包括普通单件直接搬运 `single_transfer`、左盒单件粉件送 A 的 `task1_transfer` 和逐件送 A 拆包入右盒的 `unpack_all_to_right`。其他多件搬运、拆包变体和附加约束在线编排。只有当前段同时满足粉色物体、左侧盒子来源、桌面 A 点目的地，才必须由主图显式选用 `task1`，包括复合任务的中间搬运。已在桌面上的粉件若只要求拆包，可直接安排加工。全部成功路径须通过 `verify_task_completion`。详见[技能和视觉输入输出表](operations/skill-boundaries.md#任务图技能和视觉输入输出)。

`PASS` 后普通搬运从当前位继续，VLA 从实测关节规划到专用起始位。`FAIL` 只进入对应的授权恢复。`REOBSERVE` 时程序检查双臂与双爪，已在观测位就原地重拍，否则先空手回位。每次释放或停机只补验一次，仍缺证据就停止。

完整的 `unpack_all_to_right` 主图每轮依次调用 `task1 → verify_placement → unpack_v1(released) → verify_unpack → single_arm_transfer_v1($product) → verify_placement → check_remaining_inputs`。三个动作子图均在动作结束处返回。下一轮进入 task1 前确认观测位。两次验放使用不同调用节点，只有中间的 `verify_unpack` 能绑定新黑件。验收入盒时同帧清点左盒，验收通过后才决定是否进入下一轮。“全部入盒，再取出第一个”则先结清首批，在阶段间显式调用 `bind_next_transfer(phase=2)`，用本次实验首个已确认交付事件绑定 `$selected`。

| 可复用子图模板 | 本层的完成条件 |
| --- | --- |
| `ground_task_v1` | `ground_task` 在当前观测上绑定任务角色和实例，输出可用的任务绑定。 |
| `observe_map_v1` | 需要未绑定场景时复用有效采集或重新测量，再用 `update_scene` 准备空手避障。 |
| `task1` | 从双爪全开的观测位开始，左盒粉件到桌面 A 点。上撤后核验开爪回执并返回。调用方的 `verify_placement` 确认 A 点交付，若接拆包再同帧核实本件直接在桌面上。 |
| `next_input_map_v1` | 仅在明确需要测量和未绑定场景时调用。日常逐件流程用 `observe_scene(next_input)` 后选件，复用有效清点帧。 |
| `return_observe_v1` | 程序检查观测位。已满足就跳过运动，否则用当前动作对应的 Responses 与几何测量独立发布场景后执行 `move_to_observe`。 |
| `transfer_from_observation_v1` | 在已有观测上完成一次搬运。抓取抬升后验握，放置上撤后执行 `verify_release`。调用方紧接 `verify_placement`。 |
| `single_arm_transfer_v1` | 先执行 `observe_scene(reuse_current)`，再调用 `transfer_from_observation_v1`，继承其释放和上撤回执。外层只需验放一次。没有独立的 `prepare` 节点。 |
| `unpack_v1(input_mode)` | `observed` 用当前桌面支撑证据和实测目标，`released` 复用上撤后的同件验放和支撑证据。依次准备、执行 VLA、确认停机并返回。由调用方的 `verify_unpack` 验收并绑定黑件。 |

主图通过 `recovery_routes` 按调用点声明适用的恢复。观测失败返回重新取得的证据或原节点的重试结果。抓取规划恢复须基于当前目标的有效测量，重新通过原筛选或规划步骤。补抓前要找回原件，补抓后重新通过 `verify_grasp`，核对挂载的实例 ID，再为原目的地规划。恢复仍缺证或失败时，其结果返回调用方。恢复调用可嵌套。`execute_place` 中断、设备故障或部分执行时保留已有回执并停止。历史掉落案例仅说明当时的归档。

在「实验回放 → Graph → 执行图 → 失败处理 / 恢复」选择某次恢复。图中可查看触发技能、物体 ID、原因、回位与开爪回执、实际子调用及返回结果。点嵌套调用可进入下一级。若有后续主线执行记录，可以跳到该次调用。三图采集显示在所属观测技能的证据中。没有记录返回的调用保留中断或进行中状态。

三次恢复与实际返回（历史归档） · 掉落后重新规划放置（历史归档） · 掉落恢复中嵌套观测恢复（历史归档）

### 算法失败与恢复

两类主图都在 `graph.recovery_routes` 按调用节点显式授权固定恢复。每个主图调用点须覆盖自身和嵌套步骤适用的全部恢复。普通搬运声明 observation、planning、empty_grasp、place_planning，task1 搬运声明前三项。普通验放声明 observation、placement、planning、place_planning。task1 验放和拆包验收只声明 observation。定位、清点、选件、场景测量、带实例测量的场景更新和任务核验也须覆盖 observation。漏报时编译拒绝，不补写路由。恢复核对原故障、动作回执、持物状态和剩余次数。补拍后按原 ID 和参数重建已失效的来源、目的地及抓取输入，做到故障步骤为止。验放或拆包看不清时先核对观测位，必要时回位，再取更新的三图复核一次。原技能的即时效果全部成立后才返回，前提不足时保留原故障并记录 recovery_blocked。每类用一项 `{kind, sources}`，`sources` 填主图技能或子图调用的节点 ID。嵌套故障仍需相同调用点的相应授权。没有可恢复的调用点时才可使用空列表。当前物体 ID、原任务与目的地贯穿整个恢复过程。已经下发的轨迹先执行到有回执的边界。程序保存触发技能、原因和直接调用方，用于恢复后从正确的步骤继续。

固定恢复与主图共用技能注册表。每个子调用核对技能前置条件、参数和即时效果。空抓需要 `empty_grasp` 授权。明确空抓须匹配本次验握、执行回执、永久 ID、代次和动作轮次。空手恢复需要运动时，如果有本次释放上撤或 VLA 停机回执，`observe_scene(return_motion)` 先准备对应的头部深度。其余情况优先用当前有效且待发布的实例测量，缺少该测量才按故障后的空手反馈补拍头部深度。随后统一调用 `update_scene`。清单与实际图层不符或仍有未发布几何时停止。回位统一走 `move_to_observe`，已在位也要核实反馈。仅在全部候选被另一臂阻挡且让位有效时调用 `clear_obstructing_arm`，仅验收单臂让位。`clear_obstructing_arm` 仅限授权恢复使用。拆包待验收时只允许 `verify_unpack` 在观测位补验一次。

| 触发类型与授权类别 | 具体判据 | 获准后执行的动作 |
| --- | --- | --- |
| 观测失败 `observation` | 当前图像无法唯一关联原件，来源或目标区域覆盖不足，或者 RGBD 缺少当前技能必需的深度、支撑、盒底、盒沿或可用 CAD 配准。只看到部分物体时，程序按该步所需的证据判定。 | 用新三图核对缺失的证据，重做触发技能一次。仍有多个可能的同色件就保留原件为待处理。 |
| 抓取规划失败 `planning` | `filter_grasp_poses` 在所选臂姿态约束和张开指端碰撞检查后筛出零个候选，或 `plan_grasp` 返回已登记的候选、IK、无碰撞轨迹或起点失效错误。 | 普通 GraspGen 首池耗尽时，空手且双爪全开才能复用有效抓前帧，补采并重新筛选至原失败步骤。测量失效或让位后才重建输入。 |
| 抓空 `empty_grasp` | 抬升后开度小于 300 且执行腕图明确显示两指为空。超过 10000 是异常全开，无有效回答或异常全开时停止。 | 搜索来源盒及可见桌面，核对原件 ID 和当前支撑，补抓、验收并重新挂载。 |
| 放置规划失败 `place_planning` | 有效几何上的带物路径无解或放置候选不可达。 | 普通放置无解时保持持物，按实际挂载几何重新生成候选并规划一次。仍无解时持物停止。 |
| 放置失败 `placement` | 释放后由视觉确认本件未达指定位置。 | 普通验放明确不符时进入放置失败恢复。核对本次释放回执，优先原地找回同一 ID，重测当前支撑和几何，再补抓、重新规划到原目的地并核验新结果。 |

恢复时，空手且双爪全开可先在当前位置重测原件。观测证据不足时到配置观测位补看。确需回位时先核对双臂关节。到位后逐爪检查开度，未全开的夹爪通过碰撞检查后张开到 10050。两爪实测均达到 10000，才记录回位完成并使用此后的新图像。持物时禁止进入观测回位。

<a id="observation-boundaries"></a>

### 哪些情况算观测失败

观测失败的条件是，当前步骤需要一个关于现场的事实，系统拿到了可用的当前图像，但仍缺足以确认该事实的证据。看见半个物体时，只要已能确认身份，并且当前技能所需的掩码、深度、位置或支撑关系足够，该步就可以继续。单次 SAM3 搜索没有掩码时，先完成该技能原有的多视角和提示词查找，再按所需证据判定。

| 缺少的事实 | 具体触发条件 | 工位示例 |
|---|---|---|
| 可见性 | 被遮挡、出画、图像模糊或有效掩码为空，导致必需对象或部位无法定位 | 首帧必需物体不可见，或抓取排序所需的头部视图没有该件掩码 |
| 实例身份 | 跨视角框或历史图像无法把当前实例唯一关联到任务角色或永久 ID | 掉落后桌上和盒内各有相似粉件，Responses 无法确定原件，返回 `recovery_target_not_identified` |
| 物体几何 | 目标可见，但掩码内或支撑面之上的有效深度不足，各视角融合矛盾，或无法量出抓取视角的点云、有效外形或排序距离 | `grasp_view_has_insufficient_mask_points`。FoundationPose 的外层错误要查内因，只有有效深度不足走此恢复 |
| 支撑及位置 | 来源视觉证据或支撑面、参照物、位置标记、盒内几何的实测证据不足 | `observed_support_unknown` 表示无法证明当前支撑。 |
| 碰撞场景覆盖 | 执行当前步骤所需的物体层或回程障碍没有当前有效测量，无法发布符合覆盖要求的场景 | `collision_objects_incomplete`、`return_geometry_unconfirmed` |
| 整批清点 | 左盒未看全、清点数与已定位数不符、已知有件却无法定位下一件 | 定位到 0 件且盒底被遮挡时保持待确认。看全且已经清空时走正常结束边 |
| 需要视觉的技能结果 | 加工后或任务末尾剩余的必需条件全是视觉 unknown，其余必需条件已满足 | 普通放置遮挡或身份不明时，Responses 在观测位再判断一次 |

**边界与归属。** 相机断流、过期、不同步、标定或会话变化、缺少编码器新样本，由采集或 Base 返回原始故障。仿真相机短暂繁忙时，在本次采集时限内重取整组三图。最终失败后界面仅展示可用缓存预览，预览不进入算法。模型服务超时、显存不足、CAD 登记错误、数据格式或来源校验失败由对应服务报告。按出错技能区分抓取规划与放置规划。搬运途中不监测夹爪开度，普通任务的放置结果由后续视觉验收。纯放置规划错误、已确认被占用的目的地和设备错误均保留各自原因。

**执行与返回。** 图内可重做的视觉步骤由固定恢复子图接管。确认回观测位且空爪后，在新帧上重新执行需要的视觉判断。已在观测位且已全开时只核实反馈。抓取前测量失效时，用同一目标重新建立依赖它的场景、选臂和候选，再将结果交回原调用点。已经选定下一件时，若重观测替换了选件帧，先在新帧上发布碰撞场景，再返回原图识别该件。地图已经对应当前帧时可直接复用。已完成拆包的产物定位失败时，保留计时回执和产物 ID，从观测位重测当前黑件。首次编排尚无有效图，或已用尽一次新观测仍然不确定时，保留已知状态和具体原因结束该次调用。身份、区域是否看全、余件与工人取走由 Responses 看当前三图和适用的历史参考。数值配准、深度检查、到位或回执核实直接读取对应证据。[错误码与条件](../src/tianji_agent/runtime/observation_failures.py) · [恢复调用和返回](../src/tianji_agent/runtime/recovery.py)

**统一回位顺序。** 空手时先核对当前观测、Responses 和回位避障场景。持物时禁止进入回位流程。双臂所有关节均在观测位 1° 内且静止时复用到位反馈。其余情况执行经碰撞检查的回位，收到 Base 到位回执后再处理开爪。

普通放置规划无解且已授权 `place_planning` 时，保持当前持物、抓姿和挂载。用同一抓前帧、目标、目的地和碰撞图，将实际挂载球的物体系球心、半径、抓姿及上批原始位姿交给 Responses，再生成一批候选并规划一次。已有 4 个原始位姿时按原编号保留，只有能定位到具体高度候选的拒因才附上对应的挂载球与支撑面净距。整批无解单独报告，不推断为逐位姿碰撞。仍无解或绑定失效时持物停止。重规划期间不回位、不开爪、不脱附、不补抓。

到位并确认夹爪已全开后，采集时间晚于最后动作和反馈的三路图像。恢复子图调用 Responses，根据这组图和历史视觉参考判断实例身份、来源覆盖及剩余件数。Responses 判断支撑关系，实测深度提供表面高度和净距，夹爪与轨迹用 Base 回读。仿真工人取件事件仅供独立实验程序统计。夹爪全开时的读数、重新采集的帧号、绑定到的 ID 可在回放核对。[恢复子图](../src/tianji_agent/runtime/recovery.py) · [空手回位](../src/tianji_agent/runtime/recovery_view.py) · [重新观测](../src/tianji_agent/runtime/controller.py) · [视觉关联](../src/tianji_agent/runtime/grounding.py)

`recovery_target_not_identified` 表示像素证据无法唯一确认原件。`observed_support_unknown` 表示目标可见但当前支撑关系未证实。两者均走观测恢复。放置后的验放或拆包返回 `REOBSERVE` 时在配置观测位补采一次。再次 `REOBSERVE` 就停止。Base 拒绝与到位超时均交由设备层报告。

恢复中的新算法失败只有在同一主图调用点也授权该类恢复时才可调用相应子恢复。较内层结束后返回直接调用方，最外层成功后回主图。同次主调用内同类观测只补验一次。普通 GraspGen 筛选与规划共用一次同帧补采。空抓与释放后确认的放置失败共用每个永久 ID 一次补抓。已交付的其他件保留原回执。需要清点来源区和定位下一目标时，先复用本次验收三图和关联结果。恢复识别或交付后清点遇到 Responses 明确报告服务过载时，最多对此次相同图像和请求重发一次。状态未确认或重试耗尽时保留诊断和待处理记录。[原件与实测支撑](../src/tianji_agent/runtime/support.py)

## 24 个可编排技能

下列 24 个技能可由 Responses 编排。另有 `clear_obstructing_arm` 仅供已获授权的恢复使用。下列名称逐项对照 `PolicyController` 实际注册的 handler、参数模型与同名 `contract.json`。**图参数**是编排器直接填写的字段。`{}` 表示它从运行上下文取得目标、测量、场景或计划。**契约前提**列出调用前检查的布尔事实。每条末尾链接到机器可读契约和执行路径，契约中还有条件效果和完整错误码。

2026-12-07 核对了 `data/experiments` 中 126 份实验的任务图和调用记录。当时的 23 项中，20 项在这批实验里执行过。其余三项是拆包准备、执行和核验（`prepare_unpack`、`vla_unpack`、`verify_unpack`），在迁移前的运行日志（现存于本机历史归档的 `prior-run-workspace/`）里都有成功回执。

原来的 `capture_scene` 为首次定位失败后补拍再试服务，这个分支已经移除。任务启动时统一采集并冻结首帧，`ground_task` 在这组图上绑定身份，已进入主图且身份或来源证据不足时允许一次新观测。后续场景调查由 `observe_scene` 控制采集与复用。[启动与采集](../src/tianji_agent/runtime/controller.py) · [任务图模板](../config/task-graphs/subgraphs.json)

| 查阅主题 | 直接跳转 |
|---|---|
| [采集、身份与任务对象](#acquisition) | [`ground_task`](#skill-ground_task) · [`observe_scene`](#skill-observe_scene) · [`select_target`](#skill-select_target) · [`identify_target`](#skill-identify_target) · [`identify_destination`](#skill-identify_destination) |
| [场景、选臂与抓取](#scene-and-grasp) | [`update_scene`](#skill-update_scene) · [`perceive_placement_zone`](#skill-perceive_placement_zone) · [`choose_arm`](#skill-choose_arm) · [`generate_grasps`](#skill-generate_grasps) · [`filter_grasp_poses`](#skill-filter_grasp_poses) · [`plan_grasp`](#skill-plan_grasp) · [`execute_grasp`](#skill-execute_grasp) · [`verify_grasp`](#skill-verify_grasp) |
| [放置与交付](#delivery) | [`plan_place`](#skill-plan_place) · [`execute_place`](#skill-execute_place) · [`verify_release`](#skill-verify_release) · [`verify_placement`](#skill-verify_placement) |
| [回位、余件与任务验收](#return-and-finish) | [`move_to_observe`](#skill-move_to_observe) · [`check_remaining_inputs`](#skill-check_remaining_inputs) · [`bind_next_transfer`](#skill-bind_next_transfer) · [`verify_task_completion`](#skill-verify_task_completion) |
| [加工与产物](#processing) | [`prepare_unpack`](#skill-prepare_unpack) · [`vla_unpack`](#skill-vla_unpack) · [`verify_unpack`](#skill-verify_unpack) |

<a id="acquisition"></a>

### 采集、身份与任务对象

<a id="skill-ground_task"></a>

#### `ground_task`　把语言角色绑定到永久物体 ID

**图参数**　`{}`

**契约前提**　`capture_ready=true`、`grasp_held=false`

读取已冻结的 RGBD、任务选择条件、初帧框和带时间的身份参考，组织跨相机分组，再由登记器核对几何和数据库版本。单件和批量任务均复用首帧 Responses 返回的框。批量任务在本地核对来源总数、分组及实测 ID。指定数量时必须绑定足够的不同 ID；处理全部时还要核对来源区总数和已知未交付 ID。

产出 `entity_ref_bindings` 与 `task_grounded`，供图中的来源、目标、目的地符号解析。同帧重复认领同一 ID、采集代次改变或分组不足都会阻止提交。 [契约](../skills/ground_task/contract.json) · [技能说明](../skills/ground_task/SKILL.md) · [grounding](../src/tianji_agent/runtime/grounding.py) · [registration](../src/tianji_agent/memory/registration.py)

<a id="skill-observe_scene"></a>

#### `observe_scene`　生成可供任务使用的当前观测

**图参数**　`capture_mode` `reuse_current` / `fresh`（默认 `reuse_current`），`analysis_scope` `scene` / `return_motion` / `next_input`（默认 `scene`）

**契约前提**　`grasp_held=false`、`task_grounded=true`

空手并已完成任务绑定后，按节点的 `capture_mode` 取得或复用一帧。`analysis_scope=scene` 处理普通场景，`return_motion` 使用当前三图的 Responses、已提交的物体几何和头部深度准备避障，`next_input` 调查来源与下一件。每次建图均使用本帧 Responses 给出的可见框及实例归属。同帧掩膜与深度用于测量，已知 CAD 通过 FoundationPose 求抓取位姿。仅有 RGB 框时可保留 ID，当前三维位置待测。

批量主图在首轮和每次确认仍有余件后，各做一次抓取几何测量。选定目标后，搬运子图 `transfer_from_observation_v1` 直接从 `identify_target` 开始。具名单件首次抓取及 拆包验收后首次测量黑件使用 `single_arm_transfer_v1`，在入口做所需的测量。编译时逐条检查分支、循环和共享子图入口；同一条路径已有同用途的测量、清点或相同目标与排除状态的碰撞图时，重复节点会在运行前报出所在路径。

skill 仍独立核对帧 ID、动作代次、关节及夹爪反馈、物体变化、恢复和产物绑定。普通场景已成功测量且输入相同时，即使重复请求 `fresh` 也沿用已有结果。动作后的来源清点、加工后的新产物定位和失败恢复分别取得相应的新证据。回位避障核对本次释放或停机后的场景定位和测量。抓姿生成按目标、帧、测量版本和设置复用本轮候选。姿态筛选还核对执行臂、目的地、碰撞图和放置要求。图中对已有有效结果的重复生成、筛选、放置区域测量或轨迹规划，会在编译校验时指出重复节点。

更新当前物体、视角和观测证据，可置 `objects_ready`、`grasp_view_ready`。遮挡保留历史时间。相同失败分析、身份未确认或必需 CAD 配准失败会在本节点留下诊断。同帧目标已经在碰撞场景中时可以直接绑定。任务需要重新定位抓取目标时，由独立的任务观测提供实例几何。统一由 `update_scene` 发布碰撞场景。 [契约](../skills/observe_scene/contract.json) · [技能说明](../skills/observe_scene/SKILL.md) · [controller](../src/tianji_agent/runtime/controller.py) · [grounding](../src/tianji_agent/runtime/grounding.py)

<a id="skill-select_target"></a>

#### `select_target`　领取批次中的下一件

**图参数**　`{}`

**契约前提**　`observed=true`、`grasp_held=false`、`task_grounded=true`。本次放置执行完成后还须满足 `release_verified=true`。

读取当前观测中的角色排序、TaskSpec 的 ID/数量/顺序和任务账本，从可领取且可测量的候选中选择一件。已领取但尚未交付的物体会阻止继续领取。

成功输出 `selected_id` 和 `observation_id`，绑定 `$selected`。`empty` 走声明的空分支。来源覆盖不足、余件看得到却不能定位，或原件身份未决，都不能据此结算清台。 [契约](../skills/select_target/contract.json) · [技能说明](../skills/select_target/SKILL.md) · [controller](../src/tianji_agent/runtime/controller.py) · [task_ledger](../src/tianji_agent/runtime/task_ledger.py)

<a id="skill-identify_target"></a>

#### `identify_target`　绑定本次取件及其实际来源

**图参数**　`target_id` 字符串（必填）

**契约前提**　`observed=true`、`grasp_view_ready=true`、`grasp_held=false`、`task_grounded=true`。本次放置执行完成后还须满足 `release_verified=true`。

按 `target_id` 在当前观测中找回永久实例，核对活动任务作用域和用户指定来源。首帧和后续观测只用本帧 Responses 判断直接支撑和容器归属。抓取使用本件 CAD 或 OBB。桌高与 CAD 底面间隙不参与归属判定。每个候选只引用同帧的直接支撑物或容器分组，给出 on、in 或空值。程序先核对分组、永久 ID、采集帧、控制代次和请求记录，再检查任务指定的来源及顺序。来源不明按原有观测恢复处理，明确冲突时停止取件。未指定来源且没有位置约束时可以只量工作面高度。恢复时先确认原取件和当前来源，再由 `identify_destination` 按原参数重新绑定目的地。先前生成的放置区域不作为本帧物体查找。身份关联只回答分组与支撑关系。普通放置由独立的 Responses 请求提供物体 6D 候选。程序负责测量支撑高度、换算末端位姿、检查区域和碰撞、规划及核对执行回执。抬升验握和 VLA 控制边界不变。倾斜盒中的支撑高度在目标下方求值。

输出 `target_selected`、`source_support_current` 与 `$current`。有来源约束时保存该次取件的来源证据。找不到原件、支撑几何过期或当前视觉来源冲突时停止。 [契约](../skills/identify_target/contract.json) · [技能说明](../skills/identify_target/SKILL.md) · [controller](../src/tianji_agent/runtime/controller.py) · [support](../src/tianji_agent/runtime/support.py)

<a id="skill-identify_destination"></a>

#### `identify_destination`　选择获准的目的地和释放方式

**图参数**　`destination_id` 字符串（必填），`destination_kind` `support_region` / `container`（必填），`release_mode` `surface_setdown` / `container_release`（必填），`placement_mode` `configured_xy`，`placement_preference` `clearance` / `reach`（默认 `clearance`）

**契约前提**　`target_selected=true`、`observed=true`、`task_grounded=true`

读取目标、当前观测和编译时授权的最终位置、工作区或中间位置。绑定实际目的盒 ID 或支撑区域，以及释放模式。`support_region` 搭配 `surface_setdown`，`container` 搭配 `container_release`。

输出 `destination_id`、`destination_ready` 和本次释放方式。重绑会使相关落点和运动计划失效。未获准的中转位置、矛盾的类型组合、缺少当前目的地证据都会被拒绝。 [契约](../skills/identify_destination/contract.json) · [技能说明](../skills/identify_destination/SKILL.md) · [controller](../src/tianji_agent/runtime/controller.py) · [placement](../src/tianji_agent/runtime/placement.py)

<a id="scene-and-grasp"></a>

### 场景、选臂与抓取

<a id="skill-update_scene"></a>

#### `update_scene`　更新碰撞场景

**触发与前提**　空手且本次测量有效。首次发布须有同步三图、实测双臂关节和已提交的实例测量。曝光与发布反馈相对采集值逐轴偏差不超过 1°。缺少当前 Responses 证据时不得发布场景。无需处于配置的观测位。

**参数和完成判断**　`bind_target` 默认关闭，抓取前设为 `true` 并核对同帧实测目标。已有同帧有效场景时可直接复用或只绑定目标。每次核对采集、版本、必要物体及匿名环境碰撞层。历史障碍仅供避障，当前目标和目的地须有实测依据。缺层、禁用、过期或待发布时停止运动。 [契约](../skills/update_scene/contract.json) · [技能说明](../skills/update_scene/SKILL.md) · [场景发布](../src/tianji_agent/runtime/runner.py) · [空间记忆](../src/tianji_agent/memory/spatial.py)

<a id="skill-perceive_placement_zone"></a>

#### `perceive_placement_zone`　测量区域并取得物体放置候选

**图参数**　`{}`

**契约前提**　`target_selected=true`、`destination_selected=true`、`observed=true`、`scene_ready=true`、`grasp_held=false`

普通搬运的 `perceive_placement_zone` 绑定目标、目的地、同步观测和场景后直接异步请求 Responses。输入包括相关 RGB 和掩码、实测 OBB 或配准 CAD、全开手指尺寸、支撑面、障碍和任务引用。抓取规划与执行不等待候选。抬升并确认持物后立即建立挂载，无需等待放置候选。`plan_place` 核对目标、目的地、观测、代次、场景、抓姿与实际挂载。

Responses 在 `ready` 时返回 4 个物体在 Link_Base 下的绝对位姿，每个包含 `xyz_m` 和 `quaternion_xyzw`。证据不足或无解时返回空列表。普通任务收到结果后立即将每个物体候选沿世界 +Z 分别偏移 0、5、10、15、20、25、30、35 mm，保持原 XY 和旋转。4 个候选展开为 32 个，各自按 `T_world_object_release @ inv(T_world_object_pick) @ T_world_tcp_grasp` 反推指端并独立检查。通过预检的候选按物体原点实际世界 Z 升序排列，同高保留模型顺序。一次提交给 cuRobo BatchMotionPlanner，每行独立求解一个位姿，按顺序选首个可行解。仅入盒允许在盒口附近松爪，让物体落入盒内（drop）。以盒口为旋转后物体底面的高度参考，优先选择安全的低位，无需将夹爪深入盒底。验放仍须确认同一件物体位于指定盒内。实际张开的夹爪、容器深度、姿态、可达性和整段带载路径仍须通过数值校验。

当且仅当本段目标是粉色物体、来源是左侧盒子、目的地是桌面 A 点时，调用完整 `task1`，包括拆包前的中间搬运。判断依据是用户要求的来源、目标和本段目的地。该段用固定 XY 和八档高度，跳过普通放置位姿请求。指端 XY 取 A 点配置值，Z 取该点实测桌高加 105 至 140 mm，间隔 5 mm，8 个候选同批求解，低位优先。保持抓取时的指端旋转。开爪并上撤后，核对释放。子图成功返回后由外层验放。若接拆包，同时核实本件直接在桌上。逐件执行 `task1` 时，无需移走已交付的粉件。

<a id="skill-choose_arm"></a>

#### `choose_arm`　按取件点与目的区域的可达性锁定同一条臂

**图参数**　`arm` `auto` / `A` / `B`（默认 `auto`）

**契约前提**　`target_selected=true`、`destination_selected=true`、`grasp_completed=false`、`scene_ready=true`、`placement_zone_ready=true`

同一条臂的离线工作空间必须覆盖取件点和目的区域内至少一个采样点。两臂都符合时，取件点与目的区域参考点的基座 Y 均值非负选左臂 A，否则选右臂 B。指定臂或已锁定的臂也须通过两端筛选。

普通任务按实测支撑面查表。指定落点只查该点，自由区域按不超过 1 cm 的间距采样，并纳入区域参考点和多边形顶点，过滤区域外和不满足空间约束的点。task1 直接查已有的 8 个释放位置。命中点只记录为选臂依据，实际释放位姿由 `plan_place` 确定。

没有一条允许的臂同时覆盖两端时返回 `no_reachable_transfer_arm`。选臂不等待模型候选，也不调用 cuRobo。后续只对锁定臂规划抓放，实际姿态、带载碰撞与路径可行性由规划技能检查。

成功建立 `arm_selected`、`arms_evaluated`、`same_arm_transfer_ready` 并把臂锁定到本次搬运。实际抓姿与带载路径仍由后续数值规划验证。 [契约](../skills/choose_arm/contract.json) · [技能说明](../skills/choose_arm/SKILL.md) · [controller](../src/tianji_agent/runtime/controller.py) · [transfer_reachability](../src/tianji_agent/planning/transfer_reachability.py)

<a id="skill-generate_grasps"></a>

#### `generate_grasps`　建立有来源记录的指端候选池

**图参数**　`{}`

**契约前提**　`target_selected=true`、`grasp_completed=false`、`views_ready=true`、`scene_ready=true`、`grasp_view_ready=true`

从当前目标、抓取视角、已发布的目标图和冻结设置生成共同指端候选。CAD 路径读取对应库和登记姿态。未知物体路径进行 GraspGen 采样、TCP 换算、沿局部 +Z 伸入和指垫带开口检查。 抓姿生成后即可筛选并交给 cuRobo 抓取规划。

产出 `grasp_candidates_generated`、候选索引/分数、来源和重放数据。缺少合格深度、模型帧不匹配、CAD 库契约错误或候选均不能容纳实测目标时失败。图节点不接受采样数、朝向或伸入量作为参数。 [契约](../skills/generate_grasps/contract.json) · [技能说明](../skills/generate_grasps/SKILL.md) · [algorithms](../src/tianji_agent/planning/services.py) · [demo_grasp](../src/tianji_agent/planning/grasp/poses.py)

<a id="skill-filter_grasp_poses"></a>

#### `filter_grasp_poses`　按所选臂筛选指端姿态

**图参数**　`{}`

**契约前提**　`grasp_candidates_generated=true`、`target_selected=true`、`arm_selected=true`、`grasp_completed=false`、`views_ready=true`、`grasp_view_ready=true`、`scene_ready=true`

按执行臂核对已启用的三项姿态限制，再检查目标指垫开口或 CAD 闭合接触和桌面净距。

输出 `grasps_ready` 和 `pose_filter`，逐候选保留索引、原矩阵及拒绝原因。按原顺序将通过的候选交给 `plan_grasp`。 [契约](../skills/filter_grasp_poses/contract.json) · [技能说明](../skills/filter_grasp_poses/SKILL.md) · [demo_grasp](../src/tianji_agent/planning/grasp/poses.py) · [demo_algorithms](../src/tianji_agent/planning/manipulation.py)

<a id="skill-plan_grasp"></a>

#### `plan_grasp`　验证 IK 并生成三段抓取计划

**图参数**　`{}`

**契约前提**　`source_support_current=true`、`arm_selected=true`、`scene_ready=true`、`grasp_plan_ready=false`、`grasp_completed=false`、`grasps_ready=true`、`grasp_view_ready=true`。

`plan_grasp` 独立规划预抓、进抓和抬升。预抓目标沿夹爪工具 −Z 距抓取点 150 mm。从当前姿态到预抓点允许绕障。进抓沿工具 +Z 跟踪直线参考，闭爪后沿基座 +Z 跟踪 150 mm 抬升参考。只依据本臂抓取质量、运动约束和碰撞检查选择方案。闭爪前每个实测关节与进抓末点的偏差须 ≤ 1°。

规划后按进抓终点的实际 FK 核对张开手指与非目标实测表面的干涉。全部批次完成后，只在通过三段完整检查的候选中选原始分数最高的一项。GraspGen 使用模型返回的 score，CAD 使用离线库的 source_score。同分时保留筛选顺序靠前的一项。选中的完整轨迹产生 `grasp_plan_ready` 和计划绑定。求解器返回成功与控制器点列通过检查分别记录。候选耗尽、关节越限、场景过期等会留下可定位的阶段。 [契约](../skills/plan_grasp/contract.json) · [技能说明](../skills/plan_grasp/SKILL.md) · [operations](../src/tianji_agent/robot_skills/operations.py) · [algorithms](../src/tianji_agent/planning/services.py)

<a id="skill-execute_grasp"></a>

#### `execute_grasp`　执行抓取、闭爪和抬升

**图参数**　`{}`

**契约前提**　`grasp_plan_ready=true`、`arm_selected=true`、`lifted=false`、`grasp_completed=false`、`task_grounded=true`

执行前复核计划、当前场景和 Base 反馈。取得所选臂的位置模式控制权，预开爪，执行预抓和进给，七轴与进抓段终点的偏差均 ≤ 1° 后下达全闭指令。使用闭爪实测起点确认已检查的抬升路径，再提交抬升。

输出 `lifted`、各段回执、闭爪事件和待验的持物参考。抬升到位后由 `verify_grasp` 判断是否持有。若某段已派发而后续反馈中断，已完成前缀和控制权状态会被保留。 [契约](../skills/execute_grasp/contract.json) · [技能说明](../skills/execute_grasp/SKILL.md) · [runner](../src/tianji_agent/runtime/runner.py) · [robot_runtime](../src/tianji_agent/robot/gateway.py)

<a id="skill-verify_grasp"></a>

#### `verify_grasp`　区分抓空和持物，建立挂载

**图参数**　`{}`

**契约前提**　`lifted=true`、`grasp_verified=false`

抬升后读取执行臂 Base 开度计数。大于 10000 表示全开并判抓空。300 到 10000（含两端）按持物判据处理。小于 300 时，向 Decisions 提交一次执行臂腕图全景及同帧指尖裁剪，只在 held 和 empty 中选择。

持物证据通过且抓取动作链完整时，沿用本次绑定的目标 ID，准备挂载，供带载放置规划使用。腕图回答是否持物，身份来自本次绑定的动作链。无有效回答时停止。明确抓空进入补抓，Base 实测反馈缺失按设备错误处理。 [契约](../skills/verify_grasp/contract.json) · [技能说明](../skills/verify_grasp/SKILL.md) · [grasp_verification](../src/tianji_agent/robot_skills/grasp_verification.py) · [decisions](../src/tianji_agent/orchestration/decisions.py)

<a id="delivery"></a>

### 放置与交付

<a id="skill-plan_place"></a>

#### `plan_place`　生成带载放置及卸载撤退计划

**图参数**　`{}`

**契约前提**　`needs_place=true`、`grasp_held=true`、`target_selected=true`、`destination_selected=true`、`scene_ready=true`、`place_plan_ready=false`、`released=false`、`placement_zone_ready=true`、`grasp_verified=true`、`attached=true`

抬升、验握和挂载完成后，按实际挂载和全开手指几何复核净距、边界及已启用的姿态限制。淘汰不合格的候选，保留原始编号和位姿。cuRobo 从当前实测关节出发，在可行候选集中求解带载路径。对每个物体候选与抓姿，按 `T_world_tcp_release = T_world_object_release @ inv(T_world_object_pick) @ T_world_tcp_grasp` 计算指端位姿。校验失败或设备异常时停止。全程核对机械臂、手指和挂载碰撞，开爪后保留挂载上撤，完成后脱附。

`release_clearance_conflict` 表示将所持物体的碰撞球置于请求的释放位时，硬碰撞检查已测到障碍。可将错误回执中的世界系球心与头部 RGB、匿名表面和桌面模型对齐，确认占位来源。一次放到桌面 A 的回放中，开局时 A 上已有粉件，24 个持物球中有 22 个与其冲突，冲突球外缘距桌面模型至少 15 mm。该记录来自已移入回收区的仿真实验。

另一条左盒到 A 的归档中，抓取已通过三段张爪规划并确认持物。放置报 `place_no_valid_candidate` 时，先看 `candidate_failures[].details.compound_phase`。这次记录为 `release_goal_preflight`。夹爪 Link2_L 碰撞球与一颗粉包挂载球重叠 3.10 mm。用同一观测的原始 OBB 对照，夹爪球到该粉包包围盒表面的几何净距为 1.93 mm，扣除 1 mm 挂载余量后为 0.93 mm。隔离回放中只放开本件与同爪 Link2 的碰撞对，两次都得到释放点关节解，但带物接近段仍未通过。带物起点的另一颗挂载球与相邻粉包 ID 5 的观测包围盒重叠约 0.12 mm。上述数值均来自 Agent 的相机几何、机器人模型和关节反馈。该记录来自已移入回收区的仿真实验。

输出 `place_plan_ready`、释放目标、工作空间证据和三段带绑定计划。目标越界、持物与环境碰撞、撤退不可行或开爪余量不可验证，都会阻止进入执行。 [契约](../skills/plan_place/contract.json) · [技能说明](../skills/plan_place/SKILL.md) · [demo_algorithms](../src/tianji_agent/planning/manipulation.py) · [释放目标和回执](../src/tianji_agent/planning/manipulation.py)

<a id="skill-execute_place"></a>

#### `execute_place`　搬运至绑定释放点、开爪并撤退

**图参数**　`{}`

**契约前提**　`needs_place=true`、`grasp_held=true`、`place_plan_ready=true`、`released=false`、`task_grounded=true`

沿用本次抓取的 Base 控制权，以闭爪状态执行带载路径。执行臂七轴与放置段终点的偏差均 ≤ 1° 且开爪端点碰撞检查通过后发开爪命令，开爪后核对同一挂载下的实测起点并执行原生上撤，上撤完成后脱附并结束这次搬运的控制权。

cuRobo 原生规划的三段都保留挂载并检查碰撞。Agent 只对开爪前后的实测关节检查碰撞。执行下降到位后，若实测指端 Z 与轨迹末点 Z 相差不超过 15 mm，仅允许执行臂挂载球与任意环境物体接触。两处高度分别由实测关节和最后一帧指令关节做正运动学计算。15 mm 仅用于判断接触许可，到位仍按关节误差判定。Base 回执提供下降末点反馈，无法据此推断途中首次接触的时刻。开爪端点与上撤起点的实测检查只允许原有挂载球延续接触。上撤沿用同一行的原生 Lift，完成后才解除挂载。夹爪和机器人本体的环境碰撞、自碰撞、双臂碰撞和关节越界均拒绝。

保存 `place_execution_completed`、实际释放位姿、开爪及撤退回执，更新持物/地图状态。若开爪已发生而撤退失败，保留开爪事实，整段运行仍可失败。verify_release 核对本次目标位姿和实测全开。 [契约](../skills/execute_place/contract.json) · [技能说明](../skills/execute_place/SKILL.md) · [runner](../src/tianji_agent/runtime/runner.py) · [operations](../src/tianji_agent/robot_skills/operations.py)

<a id="skill-verify_release"></a>

#### `verify_release`　核对本次到位和开爪回执

**图参数**　`release_mode` `bound` / `surface_setdown` / `container_release`（默认 `bound`）

**契约前提**　`needs_place=true`、`released=true`、`place_execution_completed=true`、`release_verified=false`、`grasp_held=false`

校验动作、目标、目的地和执行臂属于同一次释放。核对开爪时的七个实测关节角与本次放置段最后一帧，每轴容差 1°。开爪目标为 10050，动作后的实测计数须达到 10000。`bound` 从现有执行证据解析模式，显式模式必须与绑定一致。

本技能只核对释放。保留原 ID，后续在当前位置确认同件交付。 [契约](../skills/verify_release/contract.json) · [技能说明](../skills/verify_release/SKILL.md) · [operations](../src/tianji_agent/robot_skills/operations.py) · [释放回执](../src/tianji_agent/robot_skills/transfer_receipts.py)

<a id="skill-verify_placement"></a>

#### `verify_placement`　视觉验收放置效果

**图参数**　`{}`

**契约前提**　`release_verified=true`、`grasp_held=false`、`place_verification_completed=false`。本件开爪和上撤回执一致。

普通搬运和 task1 成功返回后，调用方显式执行 `verify_placement`，本次上撤反馈后在当前位置采集同步三图。验收只判断本段动作。`task1` 核对原粉件与桌面 A 区，接拆包时另问是否直接在桌面上。普通搬运按本次释放绑定的 ID 验指定盒内部、支撑或相对关系。黑件入盒须认出本次产物，盒里已有的同类件和数量增加都不足以证明交付。到达整轮终点时按需合并来源清点、下一件排序及附加视觉条件。未关联同一件、遮挡或关系不明时不登记交付。视觉核验不比较数值落点。 [契约](../skills/verify_placement/contract.json) · [技能说明](../skills/verify_placement/SKILL.md) · [controller](../src/tianji_agent/runtime/controller.py) · [交付回执校验](../src/tianji_agent/robot_skills/transfer_receipts.py)

<a id="return-and-finish"></a>

### 回位、余件与任务验收

<a id="skill-move_to_observe"></a>

#### `move_to_observe`　逐臂决定是否返回配置观测位

回位无解即停止。

**图参数**　`viewpoint` `configured`

根任务先用有效证据执行 `verify_task_completion`，再由 `return_observe_v1` 检查实测姿态。成功出口同时复核任务单版本、动作轮次和最终实测反馈。每次进入 `task1` 前也必须满足观测位要求，若发生回位运动，重新采图建立抓取测量。

**契约前提**　`observation_pose_ready=false`、`scene_available=true`、`observation_motion_scene_ready=true`、`grasp_held=false`

要求空手且有可用于回位的碰撞图。读取双臂实测关节，按每臂最大偏差是否超过 1° 分别判定。需要运动的只有一条臂时，把另一臂固定在实测姿态做规划和碰撞核验，仅向活动臂下发。

成功记录 `moving_arms`、已在位标志或 Base 的实际回位回执，核对双臂静止、下使能、逐轴偏差不超过 1°、两爪实测读数均至少 10000 后建立 `observation_pose_ready`，此时 `grasp_view_ready=false`。固定臂在派发前离开允许范围、释放证据不足或控制器未确认到位都会停止。后续新三图由相应观测节点采集。 [契约](../skills/move_to_observe/contract.json) · [技能说明](../skills/move_to_observe/SKILL.md) · [runner](../src/tianji_agent/runtime/runner.py) · [observation_motion](../src/tianji_agent/planning/observation_motion.py)

<a id="skill-check_remaining_inputs"></a>

#### `check_remaining_inputs`　核对还有没有下一件

**图参数**　`{}`

**契约前提**　空手，任务已登记，本轮交付或仅加工已验收。还要交付产物时须先完成本件产物交付。

核对本次交付、已领取件和任务范围。明确 ID 或数量从账本核对。清空任务优先复用已验收的当前三图，得到来源区覆盖、是否有余件和可定位的下一件顺序。

还有合格输入时返回 `success`，数量/名单已满足或已证明来源清空时返回 `empty`，其中带有已完成 ID。来源被遮挡、余件无法定位或上件尚未交付都会阻止成功结案。 [契约](../skills/check_remaining_inputs/contract.json) · [技能说明](../skills/check_remaining_inputs/SKILL.md) · [controller](../src/tianji_agent/runtime/controller.py) · [task_ledger](../src/tianji_agent/runtime/task_ledger.py)

<a id="skill-bind_next_transfer"></a>

#### 绑定下一阶段取件 `bind_next_transfer`

Responses 在相邻的顺序搬运阶段之间显式声明此节点。图参数 `phase` 从 2 起。任务角色已绑定，上一阶段空手、无待验释放或剩余输入。核对已完成的责任和本实验逐件放置证据。全量任务还须确认来源已空。按先前阶段事件序号或已绑定的固定选择器生成 `$selected`，归档命中证据。不能取证时停止。它不采集、不运动，显式子图负责本次重新观测和规划。 下一阶段可以在同一有效帧上沿用身份、框和支撑关系，清除上一阶段的选件角色与来源清点。由已确认的交付顺序绑定目标，当前抓取几何仍须测量。

[契约](../skills/bind_next_transfer/contract.json) · [阶段结算与动作检查](../src/tianji_agent/runtime/task_ledger.py) · [事件查询](../src/tianji_agent/memory/relations.py)

<a id="skill-verify_task_completion"></a>

#### `verify_task_completion`　按用户原始要求做整项验收

**图参数**　`{}`

**契约前提**　`grasp_held=false`、`task_grounded=true`、`task_verified=false`、`more_inputs=false`。不能有待验收释放或加工。

合并任务规格、原件与产物谱系、原始取件来源、执行臂、到位开爪回执、数量与顺序。根任务成功出口另核验观测位到位证据。优先复用同一验收帧已经回答的任务条件。 复用验收答案须匹配控制代次、观测 ID 和回执中的请求哈希。复用附加条件还须匹配动作轮次、问题原文和对应对象。

输出 `task_verified`。指定件数按不同永久 ID 计，清台须有本轮来源全覆盖且零余件，原位计数分支需核对原句授权、初帧计数和未搬动条件。有欠项、姿态未确认或证据版本不符时保留未完成项。 [契约](../skills/verify_task_completion/contract.json) · [技能说明](../skills/verify_task_completion/SKILL.md) · [controller](../src/tianji_agent/runtime/controller.py) · [task_ledger](../src/tianji_agent/runtime/task_ledger.py)

<a id="processing"></a>

### 加工与产物

<a id="skill-prepare_unpack"></a>

#### `prepare_unpack`　将双臂送到拆包能力的准备关节

**图参数**　`unpack_v1` 的入口节点 `prepare` 调用技能 `prepare_unpack`。调用子图时须显式传入 `input_mode`（`observed` 或 `released`）。单独调用技能时参数默认值为 `released`。

**契约前提**　双手未持物，本件没有待验收或已验收的加工。`observed` 复用当前已识别的粉件、桌面支撑和同帧碰撞场景。`released` 核实本件释放 ID、当前验放证据、采集、代次、请求哈希与当前关节。验放时 `placement` 与 `input_on_table` 必须同时为 `yes`。遮挡或身份不明只能在验放技能内按授权补验。准备阶段既不采图也不再调用 Responses。

VLA 起始关节由配置指定。原地和搬运后拆包都从当前实测关节出发，由 cuRoboV2-Fast 联合规划双臂到 VLA 起始位。按同一时间轴检查两臂、环境碰撞和关节限制。Agent 一次提交两组等长点列，Base 按 `position_dispatch=sequential` 先下发 A，A 的提交调用返回后立即下发 B，双臂运动可重叠。启动策略前重新核对双臂每个关节偏差不超过 1°、没有活动命令且双臂下使能。

准备拆包和回观测位共用双臂关节规划。空手、原生求解次数耗尽且原图上的起点和终点都通过硬检查时，服务才更换双臂规划器，按原目标和参数独立复核一次。若触发复核，保留首次失败证据 `fresh_backend_verification.first_failure`。任一端未通过检查或复核仍无解就停止。

搬运后准备拆包时，先检查双臂关节。仅需就位运动时才使用验放帧的 Responses 定位提交测量，并用完整实体和同帧头部深度发布场景，保留三图供加工后比较。粉件的实际落点可能影响双臂到达策略起始位的路径，不改变目标关节角。

输出 `vla_pose_ready`、同一输入的加工前画面和双臂执行证据。 [契约](../skills/prepare_unpack/contract.json) · [技能说明](../skills/prepare_unpack/SKILL.md) · [processing](../src/tianji_agent/robot_skills/processing.py) · [vla_configuration](../src/tianji_agent/workcell/unpack.py)

<a id="skill-vla_unpack"></a>

#### `vla_unpack`　对已绑定的包装执行拆包能力

**图参数**　`{}`

**契约前提**　`pink_on_table=true`、`vla_pose_ready=true`、`grasp_held=false`、`unpack_pending=false`

要求作用域已声明加工，本件输入证据及准备关节仍有效。Agent 核对双臂下使能和 VLA 空闲后，通过所选 Base 的独立 VLA Client 提交本次提示词。VLA 使用自己的推理地址、相机输入、关节与夹爪控制策略。Agent 不上传文件、不修改共享配置，也不经 Robot Bridge 转发 VLA 请求。

Agent 从首次读到有效推理进度起计时 60 秒。到时核对已接收的动作帧，按本次接管代次请求停止。Client 工作线程退出、接管释放且无待清理命令后，策略执行结束。Agent 绑定输入 ID、任务和代次，允许保持位置使能。下次运动前或整图结束时，Agent 单独处理设备交接。准备位运动单独统计。

收到 `inference_connection_failed` 时停止任务并保留故障回执。先检查推理端的监听地址、端口和握手。

停机回执建立 `unpack_pending`。输入 ID、运行号与停机回执随子图返回，交给外层验收。 [契约](../skills/vla_unpack/contract.json) · [技能说明](../skills/vla_unpack/SKILL.md) · [processing](../src/tianji_agent/robot_skills/processing.py) · [unpack](../src/tianji_agent/robot_skills/unpack.py)

<a id="skill-verify_unpack"></a>

#### `verify_unpack`　用停机后的三图验收拆包并交接黑件 ID

**图参数**　`{}`

**契约前提**　`unpack_pending=true`、`grasp_held=false`。本件加工前证据、执行记录和停机回执一致。

从当前位置采集新三图，核对设备会话、代次、实例和几何版本。每路曝光都须晚于本次停机和静止反馈。

一次 Responses 确认桌面上有本件新增、已露出的黑色 CAD 工件。拆掉的粉色泡沫棉可以留在画面中，也可以完全看不见，不计为余件。结合加工前三图、停机后的新三图及 CAD 外观排除旧黑件。任一清楚视角可提供证据。后续需要搬运时，同次请求定位新黑件、各视角的可见框、当前直接支撑及可见的目的地。无法确认新黑件位于桌面时返回 `REOBSERVE`。若桌面属于已声明类别，产物组须以 `on` 关联该桌面组。后续抓取另核对测量和规划前提。若本轮只要求拆包，按需同帧清点、定位下一件与核验附加条件。确认后同一事务消耗粉件并登记黑件，清除旧 `$current` 和 `$selected`，输出 `unpack_verified` 和 `$product`。后续建图复用本帧感知声明，包含已登记的产物。原件仍被包裹或只拆开一部分时报 `unpack_visual_not_completed`，遮挡、身份不明等报 `unpack_visual_unconfirmed`，获授权时可在观测位补验一次，不重跑策略。后续抓取复用验收帧和框，再用深度测得运动几何。 [契约](../skills/verify_unpack/contract.json) · [技能说明](../skills/verify_unpack/SKILL.md) · [回位逻辑](../src/tianji_agent/runtime/recovery_view.py) · [processing](../src/tianji_agent/robot_skills/processing.py)

<a id="replay"></a>

在任务页填写“实验中文名”，从“保存到”选择真机实验（`real_robot`）、粉色物体实验（`pink_objects`）、黑色 CAD 物体实验（`black_cad_objects`）或其他实验（`other`）。控制台同时显示中文名和实验开始时间。Ubuntu 目录例如 `real_robot/2026-12-06_22-47-39/`，以 UTC+8 命名。在“实验管理与下载”中可以改名或移动目录，原回放链接和实例数据库继续使用同一实验 ID。[打开实验室](http://127.0.0.1:8350/#replay) · [归档操作](experiments.md)

## 用一次仿真回放核对实现

实验 `04af6d05e4354b60a5728c2d28c69e2a` 的指令是“把桌面上的两个黑色CAD物体逐一放进右侧蓝盒。”归档标记 `runtime_mode=simulation`、`status=succeeded`。这次实验早于 1° 配置变更，归档已移入回收区。下表保留了规划器选择和实际下发的臂所对应的事件记录。

| 事件 ID | 在 `events.jsonl` 中查什么 | 能确认什么 |
|---|---|---|
| 173 | 求解器结果含 `graph_planner_algorithm="prm"`、`enable_timeopt=true` | 这次运行记录的有效规划配置 |
| 274 → 280 | `plan_dual_observation_motion` 请求带 `moving_arm="B"`，通过 `validate_dual_observation`，随后是 `observe_pose_B`。回执中 `arms=["B"]`、`physical_completion_confirmed=true` | 第一次回观测位只向 B 下发且到位 |
| 537 → 543 | 第二次回位也有 `moving_arm="B"`、`observe_pose_B` 和 B 臂完成回执 | 同一批次的两件交付分别有自己的回位记录 |

查具体问题时，从工作台回放定位技能名及事件 ID，再对照同一实验下的 `observations/`、`model_calls/`、`collision/`、`events.jsonl` 和 `result.json`。例如“有候选却抓不了”先看 `generate_grasps` 的原始/开口合格数，再看 `filter_grasp_poses` 的拒绝原因，最后看 `plan_grasp` 的候选、求解与命令验证结果。“已经松爪但任务失败”先看开爪和撤退回执，再看 `verify_release` 以及任务账本未满足的条件。[实验回放与归档](experiments.md) · [工作台当前参数](http://127.0.0.1:8350/api/planning-settings)

<a id="timed-unpack-order"></a>

### 粉件逐件拆包的顺序和回执

当前 guangyu 仿真工位开局含一张主桌、左右两个盒子和左盒内两个粉色包装件，桌面初始黑件为零。调整的是持久化场景布局。黑件 CAD 仍可用于识别拆包产物。

可直接使用这条指令。

> 逐件处理左盒里的所有粉色包装件。每次只取一件，放到桌面 A 后启动拆包 VLA。拆开粉色包装会得到这件对应的黑色 CAD 工件。回观测位找到该黑件并放进右盒，完成这一件后再取下一件，直到左盒没有粉色包装件。

每个动作子图在回到观测位后返回。调用方紧接验收技能。第一次验放核实同一粉件到了 A 点并直接受桌面支撑。拆包验收核实并登记桌面上本次新增的黑件。第二次验放合并确认黑件入右盒、关联同件、清点左盒余件和所需视觉条件。此后才能决定是否进入下一轮。

| 产物在当前三图中的情况 | 数据库与下一步动作 |
|---|---|
| 一个视角足以确认桌面上有本次新增、已露出的黑件，且能排除旧件 | 登记新的黑件 ID，关联粉件 ID，保存该视角的框。若还有搬运任务，使用该帧测量抓取位姿。 |
| Responses 能认出本件，但 SAM3 缺少轮廓或可见视角均缺深度 | 保存子 ID、父 ID、引用相机和本次框。当前三维位姿待测，先补测再规划。 |
| 包装仍包住工件或仅拆开一部分 | 报 `unpack_visual_not_completed`，主图停止，粉件 ID 保持有效。 |
| 只有旧黑件、看不见产物，或多个相似件无法区分 | 报 `unpack_visual_unconfirmed`，主图停止，粉件 ID 保持有效。 |
| 已在右盒目标位实测开爪 | 上撤并核对释放、回观测位，再用新三图核实本件入盒，确认后按需处理下一件。 |

环境的匿名 TSDF 只融合头部相机 3 的深度，ESDF 从该 TSDF 计算。这个相机限制只作用于环境距离场。抓取几何按契约用头部 3，只有 task1 从左盒抓粉件用左腕 2，指定相机缺测时停止测量。

早期的视觉验收实验使用保持原关节目标的拆包推理测试服务。事件 223 记录 50 秒停机，233 记录局部图，241 记录双臂回位，248 记录 Responses 判定包装仍在。数据库保留本件粉色 ID，没有生成黑件。另用项目 CAD 渲染拆包前后的三视图，并保留一个旧黑件作对照。实际 Responses 认出新露出的工件，独立测试数据库保存父子 ID，后续抓取读取同一次请求的框。仿真实验（历史归档）

| 正常仿真入口 | 耗时 | 结果 |
| --- | ---: | --- |
| 8006 训练模型驱动仿真双臂（历史归档），`ecadb1378f9444818f627c48174658f9` | 122.4 秒 | 模型 `pi0-5-rlinf-step-000020000-2b87772ac158`。策略执行 50.000446 秒，71 次推理，Base 接受 360 个动作帧。策略期间 299 组双臂阻抗模式下的关节反馈显示，A 臂第 5 轴活动范围 88.10°，B 臂第 6 轴 16.53°。事件 223 确认双臂停机下使能。事件 232 中 Responses 判定 A 臂仍夹有材料，任务在回位前停止。 |
| 移除桌面初始黑件后，两件逐一送 A（历史归档），`178462f4d98e45e18e33363c2e8e3537` | 114.7 秒 | 两件均到位释放，独立仿真工人取走两件。 |
| 同一布局，工人未取件（历史归档），`8857d15ecb184cac91edc669b813bcee` | 62.8 秒 | 第一件在 A 到位释放。回位后 Responses 确认 A 仍被占用，图报 `delivery_station_occupied`，在取第二件前停止。 |
| 普通逐件到 A，`6f6f1f931e2a40dca7a7da26ab02b127` | 157.7 秒 | 两件均送到 A，独立工人取走两件 |
| 新版拆包视觉验收，`b132939e73e843e3918073db41edbefd` | 130.5 秒 | VLA 实际计时 50.000776 秒。回位后一次 Responses 判定包装仍在，任务停止。 |
| 旧版计时即登记的历史实验，`93830dd08ef54cd894c08a5a00bdabbf` | 129.1 秒 | 静止推理测试服务，实际计时 50.000603 秒。登记一个黑件 ID 并回位，两次当前观测均无法定位它，选择粉件一次 |
| 推理服务未连接，`65139d7338bc4a18b1aa64a924f4aa0d` | 59.1 秒 | 确认停机后回位，未登记产物 |

另有一次拆包指令在 A 区放置规划未得到可行轨迹，另一次普通批次在第二件的抓姿筛选未得到满足当时配置的姿态限制的候选。这两轮都停在当件。

两件顺序与三个中断点另用实际编译出的任务图和测试回执回放。右盒交付的账本校验另用了已有的入盒执行回执。静止推理测试服务只返回关节目标。实体泡沫拆除与真机黑件交付待真机验证。

<a id="pink-line-regression"></a>

### 2026 年 12 月 10 日粉件仿真复测

普通批次通过工作台启动，独立的仿真工人在每件的 A 区释放回执后取件。拆包指令在粉件释放后进入 VLA 准备位。以下耗时取实验归档的全程时间。

| 正常入口任务 | 实验 ID | 全程 | 结果 |
| --- | --- | ---: | --- |
| 左盒粉件逐个送 A | `4a2e02d59c9440d3900a752f803cc329` | 106.9 秒 | 交付两件，工人取走两件 |
| 左盒粉件逐个送 A | `60ccbc6c705f4542a32708187e8de6e5` | 105.7 秒 | 交付两件，工人取走两件 |
| 指定最靠机器人左侧的一件送 A | `c6235cf811b6415a9e374344be54a503` | 48.4 秒 | 交付指定件 |
| 左盒 → A → 拆包 → 右盒 | `0aeeff34eb0b45638413b446b03d6e36` | 60.2 秒 | A 区释放一次，到达 VLA 准备位，推理连接失败后回观测位并停止 |

相同仿真布局下，原两条进抓轨迹各执行三次，六次中两次到位超时。第一处原轨迹左指末端与盒体观测点重叠，第二处与相邻粉件观测点重叠。现在对候选的张开指端和规划 FK 终点做检查。仿真 Base 以相同的 1° 阈值执行替换轨迹，各三次均到位，最大关节偏差为 0.09°。第二处原有抓姿池耗尽后，用相同的实测点云重新生成了候选。该组定点测试记录张爪进抓终点，整件交付见上表。

历史建图实验 `084b5fe1eaa845ef81265f83724d639f` 的同一头部深度帧重放后，两个盒子和另一粉件仍有碰撞层。已在 A 区释放的目标由当前匿名深度覆盖，旧位置保留保守障碍。旧会话、旧回执、全遮挡和其他盒体几何失效均未放行。

历史编译实验 `a75294a965d6466099366f226f613741` 和 `6cfee0940f814d54b319fcaf693ba9f5` 按当时的先搬运再拆包方案检查 A 区释放回执。单件任务把指定目标、目的地、区域类型和释放方式传入搬运子图。

两轮双件搬运合计四件。按 Agent 归档的单次算法调用墙钟耗时，生成抓姿 2.14 至 2.56 秒，筛选抓姿 0.17 至 0.24 秒，规划抓取 0.97 至 1.05 秒，规划放置 1.52 至 2.23 秒。

更早的实验 `10ee3f2f07e74e50bc11925b450b4c99` 在闭爪等待阶段报同名超时，当时最大关节偏差为 0.15°。查回放时应核对失败阶段、关节偏差和夹爪采样数。当前 Base 根据最终闭合指令后的 5 个独立读数确认开度稳定。

<a id="traj-recovery"></a>

## 12 月 20 日拆包准备在左腕目标处报碰撞

01:14:46 的实验中，双臂从上撤后的实测关节直接规划到 VLA 起始关节。上撤起点通过。终点只有 A 臂 Link7_L 的第 127 号球触发环境碰撞，球心在基座坐标 (275.6, 309.6, 773.8) mm。球面距左盒 CAD 约 132 mm、桌面约 212 mm、粉件原 OBB 约 223 mm，距当前粉色区域的可见深度点约 295 mm。移动 A 点不能消除这组近景测量。

父图在 (270, 330, 750) mm 没有对应的 TSDF 样本。上撤后头相机像素 (54, 354) 的深度从 552 mm 变为 424 mm。附近新增 102 个深度点，距采集时的机器人球面最近 208 mm，其中 9 个落在未来的左腕目标球内。初始图与上撤后图对比，左盒前沿出现一根黑线。两只腕相机看不到这一区域，仍需在现场确认线缆和深度的关系。

机器人剔除使用曝光时的实测姿态。RobotSegmenter 在融合前按机器人球面外 50 mm 过滤深度。带实例测量的地图另对 OBB、桌面与 CAD 清理重复体素，外扩 20 mm。用目标姿态清图会隐藏即将进入区域的障碍。2 cm ESDF 离线对照通过了 661 个采样点的检查，但原始深度与目标球仍有重叠。现场保留 5 cm ESDF，未下发动作。

## 真机 B 臂停在 `traj=1` 时如何判读

控制器为每条臂分别报告轨迹状态。Marvin SDK 定义 `0` 为空闲、`1` 为正在接收、`2` 为接收完成、`≥3` 为运行中。上传期间可以短暂出现 `1`。下表两次真机故障中，B 臂上传失败，Base 请求停止并等待 1.5 秒后，读到的仍是 `1`。[供应商 SDK 状态字段](../../tianji_base/extensions/adapters/marvin/vendor_sdk/fx_robot.py)

| 2026-12-06 现场时间（UTC+8） | Agent 当时在做什么 | 真机记录 |
|---|---|---|
| 21:40:43 | B 臂下发 250 点抓取轨迹 `grasp_sequence` | 原生 SDK 报 `OnSetTrajSet_B` 接收失败。21:58:47 的 Base 清错回执仍为 `A=0、B=1`。[抓取回放，事件 415](http://127.0.0.1:8350/#replay?run=43a6bc5f82d5459b971327bae2515697&view=graph) |
| 22:48:08 | B 臂闭爪后下发 100 点抬升轨迹 `grasp_lift` | 原生 SDK 报相同错误，停止超时。Agent 收尾时因遥测不新鲜，未确认下使能。[抬升回放，事件 162](http://127.0.0.1:8350/#replay?run=763825a373dc495989993eb005aa3c40&view=graph) |

两次执行回执均为 `dispatch_uncertain=true`，控制盒实际接收的点数未知。当前 Base 对点数恰为 50 的整数倍的路径追加一个相同末点，以 50 Hz 保持终点 20 ms。在隔离仿真中，旧版发出的原始 100 点和当前版发出的 101 点都被接收。要确定现场哪一批或哪一步应答出了问题，需要同一时刻控制盒的接收记录，或上传批次与应答记录。[位置点列下发约定](../../tianji_base/extensions/adapters/marvin/API.md)

工位部署的 Base 合并提交为 `9020b28`，保留 Ubuntu 父提交 `4d60989` 中的双臂分发、RGBD 首帧及设备传输修复。检查当日上游 main 为 `61cbfbe`。工位的 `bridge_history_full` 归档修复位于本地工作树，随合并提交单独检出时需要另行带入。[归档与并发去重](../../tianji_base/extensions/operations/robot-bridge/history.py)

补点由 Marvin 位置轨迹适配器 `_position_point_sets` 执行，独立模式分别处理 A、B，同步模式先对齐两臂再处理整倍数。例如输入 A 50 点、B 100 点，分别下发 51 和 101 点，同步下发两臂各 101 点。[控制器发送实现](../../tianji_base/extensions/adapters/marvin/driver.py)

**清错与恢复使能。** 旧版清错发送双臂报警复位，随后读取状态。如果 B 臂仍在接收，按钮会报错，这条清错路径本身没有停止残留轨迹的步骤。当前版先以新反馈确认控制器和每臂七轴伺服报警，再对残留 `traj=1/2` 的臂调用 `StopPln`。若通道仍卡住，且新反馈确认该臂已经下使能、双臂控制器无故障，Base 才对该臂补发一次 `Disable` 并再次停止、核验。通道持续非零时，清错返回失败，使能请求也会被拦截。[Base 清错与模式切换实现](../../tianji_base/extensions/adapters/marvin/driver.py)

读清错回执时，`errors_cleared=true` 表示报警已清。还要看 `last_trajectory_states` 和反馈帧序号。`trajectory_channel_stuck` 表示在更新的反馈中通道持续非零，`trajectory_feedback_stale` 表示停止时缺少足够的新反馈。隔离虚拟控制盒已验证普通停止、已下使能后的恢复，以及通道持续为 `1` 时拒绝使能三种情形。真机发生持续卡死后能否经这条软件路径恢复，仍需现场回执确认。
