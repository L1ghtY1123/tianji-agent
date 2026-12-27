# 从任务指令到动作验收

[主图配置](../../config/task-graphs/graphs.json) · [子图模板](../../config/task-graphs/subgraphs.json) · [技能绑定](../../src/tianji_agent/runtime/skill_bindings.py) · [视觉调用](../../src/tianji_agent/orchestration/visual_contracts.py) · [离线回放](../reports/2026-12/agent-architecture-replay.md) · [同帧复用和缺测装配](../reports/2026-12/scene-contract-replay.md)

## 1. Agent 控制流

```mermaid
flowchart TD
    U["自然语言任务"] --> D{"Decisions · route_task<br/>一次纯文本选择"}
    D -->|命中一个完整任务| F["固化 Graph + 固定角色"]
    D -->|在线编排| O["在线 Graph 约束"]
    C["Base 同步三路 RGBD<br/>标定、曝光与双臂反馈"] --> R["首帧三路 RGB"]
    F --> I["Responses · initial_scene<br/>绑定角色与实例"]
    O --> J["Responses · compile_task<br/>编排并绑定实例"]
    R --> I
    R --> J
    I --> G["校验图、动作边与恢复授权<br/>ground_task 核对并登记"]
    J --> G
    G --> X{"Graph 执行器<br/>进入作用域、选择显式边"}
    X -->|技能调用| S["Registry · 参数与前提<br/>唯一绑定的处理函数"]
    X -->|调用模板| H["Subgraph<br/>入口前提、显式 end"]
    H --> S
    S -->|按需提问| V["Responses / Decisions"]
    S -->|提交与查询| M["MemoryManager<br/>实体、操作、空间投影"]
    S -->|算法请求| A["独立算法服务"]
    S -->|机器人与相机| B["Base / 独立 VLA 接口"]
    V --> E["核对结果和即时效果<br/>登记待验收项"]
    M --> E
    A --> E
    B --> E
    E -->|GraphSkillResult| X
    X -->|根成功出口| Z["任务账本版本、动作轮次<br/>实测终态、无待验收项"]
```

两个首帧分支互斥。路由只选择图，固化分支不能改写图。每条路径只做一次首帧 Responses。在线图和本地图都经过模板展开、类型检查、作用域数据流和边次数校验。`ground_task` 消费已保存的首帧答案，只有获准恢复才可请求新帧。模型输出的组号、任务角色和节点 ID 都不能充当永久物体 ID。

| 层 | 负责 | 边界 |
|---|---|---|
| [图](../../src/tianji_agent/runtime/native_graph.py) | 选择后继，控制次数，追踪等待验证的效果 | 不从空队列推断完成，不直接操作设备 |
| [技能](../../src/tianji_agent/task_graph/registry.py) | 每个名字对应一份契约、一种参数类型、一个处理入口 | 共享运行上下文，按契约消费事实。入口不按继承顺序逐个试运行 |
| [任务进度](../../src/tianji_agent/runtime/task_ledger/policy.py) | 当前任务的领取、交付、数量、顺序与验收责任 | 不把编排状态写进实体库 |
| [感知](../../src/tianji_agent/perception/) | 掩码、测量、坐标转换 | 身份与支撑由当帧视觉证据确定。拒绝用桌高猜归属 |
| [记忆](../../src/tianji_agent/memory/manager.py) | 事务、版本、查询、实体状态与空间投影 | 不调用模型，不安排动作，不导入运行控制器 |
| [场景](../../src/tianji_agent/scene/request.py)与[规划](../../src/tianji_agent/planning/services.py) | 分别构造请求和传输数据 | 服务端只消费请求，不回读 Agent 文件或实验库 |
| [应用入口](../../src/tianji_agent/app.py) | 组合实际网关与服务客户端 | 设备经 Base，算法经公开接口，仿真真值不进入任务输入 |

## 2. 三张固化主图

下图展示固化配置的成功路径和业务分支。通用失败、未知与恢复边见后文。

```mermaid
flowchart TD
    A["ground_task"] -->|single_transfer| B["普通搬运准备 → transfer_from_observation_v1"]
    B --> C["verify_placement"]
    C --> V["verify_task_completion"]
    A -->|task1_transfer 或 unpack_all_to_right| P{"实测已在观测位？"}
    P -->|否| Q["observe_map_v1 → move_to_observe"]
    P -->|是| S["observe_scene · 仅提交取件测量"]
    Q --> S
    S --> T{"select_target"}
    T -->|单件为空| F["失败"]
    T -->|批次为空| V
    T -->|选中| U["task1 → verify_placement"]
    U -->|单件终点| V
    U -->|批次已证本件直接在桌上| W["unpack_v1 · released"]
    W --> X["verify_unpack · 输入与产物关联"]
    X --> Y["普通搬运准备 → transfer_from_observation_v1 · 产物入右盒"]
    Y --> Z["verify_placement · 验收黑件"]
    Z --> L{"check_remaining_inputs"}
    L -->|还有输入| N["observe_scene · next_input"]
    N --> T
    L -->|来源已空| V
    V --> E["根出口复核实测状态"]
```

- `single_transfer` 做一次普通搬运。`task1_transfer` 只用于粉件、左盒、桌面 A 点同时成立的一段。验放在调用方完成。
- `unpack_all_to_right` 的循环体每次绑定一个输入，产物另分配 ID。黑件交付后才结清该输入。相关循环边上限 128 次。`empty` 仍要经过任务验收，`all` 要求当前来源覆盖完整、已证清空。单件选空直接失败。
- 根任务用 `verify_task_completion` 核对任务事实，在成功出口复核账本、动作轮次和最终实测反馈。已完成动作验收时不重复回位。
- 通用 `failure`、`unknown` 进入对应终止出口。恢复必须有主图调用点授权，核对故障、原 ID、动作回执、持物状态和剩余次数。空抓和确认的放置失败共用每个 ID 一次补抓。设备故障、部分执行或执行状态未知时终止。恢复不重放完成动作，不能重置边次数。

## 3. 固化子图与交接

```mermaid
flowchart TD
    A["ground_task_v1"] --> G["ground_task"]
    B["observe_map_v1 · 需要首次空手运动"] --> C["observe_scene → update_scene"]
    C --> D["调用方 move_to_observe"]
    E["调用方 · observe_scene 或复用测量"] --> I["identify_target → identify_destination"]
    I --> J["perceive_placement_zone · 异步请求位姿"]
    J --> L["transfer_from_observation_v1 · choose_arm"]
    L --> N["generate_grasps → filter_grasp_poses"]
    N --> M["update_scene · bind_target=true"]
    M --> P["plan_grasp → execute_grasp → verify_grasp"]
    K["task1 · 已在观测位且有当前观测"] --> K1["identify_target → identify_destination"]
    K1 --> K2["update_scene · bind_target=true"]
    K2 --> K3["perceive_placement_zone → choose_arm<br/>generate_grasps → filter_grasp_poses"]
    K3 --> P
    P --> Q["plan_place → execute_place → verify_release"]
    Q --> R["本件已释放 · 交付待验"]
    R --> T["子图内部 return_observe_v1"] --> U{"实测已回位？"}
    U -->|是| V["子图成功返回 → 外层 verify_placement 采新三图"]
    U -->|否| W["capture_return_rgbd · 同步三相机<br/>update_scene · 最近实体与新头部深度<br/>move_to_observe · 核实到位"]
    W --> V
```

普通搬运在筛选后、规划前发布场景。放置请求、选臂、抓姿生成和筛选仅依赖当前测量和各自输入。`task1` 保持原模板、入口、参数和顺序。普通放置由 Responses 给出 4 个物体 6D 候选，每个沿世界 +Z 展开 8 个偏移。`task1` 直接用桌面 A 点与实测桌高加 105 至 140 mm 的 8 个指端候选，间隔 5 mm，保持抓取旋转，同批求解并优先低位。`verify_release` 核对开爪与上撤回执，仍须外层 `verify_placement` 证明同一件到同一目的地。

**Task1 的两个事实。** 机械回执保留 `table-position-A` 与配置的释放 XY。回位后的 Responses 只确认本次粉件 ID 与白色桌面 ID 的直接支撑关系。桌面上任意位置均可。任务账本按本次动作回执核销，`current_region` 记录实际桌面 ID。接拆包时沿用此帧和判断。看不清同一件就保留待验。

### 拆包交接

```mermaid
flowchart TD
    A["observed · 同件在桌上"] --> R{"unpack_approach<br/>先查双臂实测反馈"}
    B["released · 验放同帧已证本件直接在桌上"] --> R
    R -->|已就位，或原地任务已有可用图| P["prepare_unpack"]
    R -->|放置后需要移动| S["observe_scene · 复用验放同帧身份"]
    R -->|原地任务已测量，待发布| M["update_scene"]
    S --> M
    M --> P
    P -->|需要移动| T["核对覆盖 → 联合规划并到位"]
    T --> F["核对本件、双臂空手静止<br/>逐关节误差 ≤ 1°、无活动命令、下使能"]
    P -->|已就位| F
    F --> V["vla_unpack · 一次策略并核实停机"]
    V --> E["交还控制权 · 保留待验回执"]
    E --> G["子图内部 return_observe_v1"] --> H["外层 verify_unpack<br/>比较加工前与回位后的新三图"]
    H -->|确认| I["消耗输入、登记产物与谱系"]
```

`unpack_v1` 的调用方提供 `observed` 或 `released`。就位后启动策略不依赖碰撞图，不补拍，不请求 Responses。停机只证明加工动作结束。验收需证明本件包装已移除并关联新黑件。证据不明时只按授权补验，不重跑 VLA。

## 4. 碰撞场景的两个输入

### 谁决定调用 Responses，谁决定建图

具名感知必须取得当前三图的 Responses 框、同物分组和支撑关系。首帧编排、验放、验拆包或清点已覆盖同一帧所需事实时直接复用。采集新帧后不得拿旧回答确认新位置。SAM3 提供掩码，深度、OBB 和 CAD 配准给出实测几何。

感知提交时校验模型证据，固定本帧测量绑定、永久 ID 和未覆盖的障碍。`update_scene` 核对该提交或本次回位采集，组装几何并验证覆盖。规划读取有效场景和相应的动作输入。建图与规划都不解析原始 Responses 回答，也无权向模型补问。

固化图从配置载入。在线图由 Responses 编排。[模板展开](../../src/tianji_agent/task_graph/subgraph_library.py)和[成功路径检查](../../src/tianji_agent/task_graph/validation.py)对二者相同。`task1`、`transfer_from_observation_v1`、`unpack_v1` 内部完成回位。主图成功边立即验放或验拆包。绕过回位或验收的路径在编译阶段拒绝。

```mermaid
flowchart LR
    G[固化或在线 Graph] --> P{下一步需要什么证据}
    P -->|实例、来源、支撑| M[observe_scene<br/>必须有同帧 Responses 分组]
    M -->|可用测量| DB[(实体库)]
    P -->|动作待验且需要回位| R[capture_return_rgbd<br/>三路同步采集，无模型请求]
    P -->|需要规划| S[update_scene]
    DB -->|同一版本按运动用途选取实体| S
    M -->|实测帧与本帧掩码| S
    R -->|回位帧，无实例掩码| S
    S -->|场景令牌| C[cuRobo 避障规划]
    P -->|已回位，交付或加工待验| V[新三图与本次动作回执<br/>Responses 验收]
    V -->|同帧身份和框可复用| M
    V -->|本件效果| L[任务账本]
```

| 主线运动 | 必需的物体信息 | 场景使用方式 | 上游 Responses |
|---|---|---|---|
| 抓取 `plan_grasp` | 当前目标 ID、取件几何及来源证据，历史位置仅供避障 | 同版本完整清单与本帧头部深度，绑定本帧目标 | 必须有本帧身份分组，同帧复用 |
| 放置 `plan_place` | 已验握的同件、实际挂载、目的地支撑与释放候选 | 沿用抓取场景并校验挂载，持物期间不重建 | 普通候选由 `perceive_placement_zone` 在抓取前异步申请，Task1 使用固定候选 |
| 动作后双臂回观测位 `move_to_observe` | 本次上撤或停机回执、空手和已提交实体，无需新定位 | 未到位才同步采三路 RGBD，用已有桌面、料盒和新头部深度建空手场景 | 无。回位帧不授权取件或验收 |
| 双臂到 VLA 初始位 `prepare_unpack` | 已确认同一粉件直接在桌上，双臂状态有效 | 未到位才需要空手场景，采用确认帧的桌面、料盒与头部深度，仅复用同帧有效空手场景 | 复用验放或原地识别的同帧结果，不为就位补问 |

两种双臂运动共用 `plan_dual_observation`。入口回位和授权恢复可使用当前已提交测量。恢复中的阻挡臂让位也用此接口，只移动获准的机械臂。需要新定位时由独立的 `observe_scene` 请求本帧 Responses。

`verify_placement`、`verify_unpack` 在实测回位后另采三图验收，不要求场景令牌。`verify_task_completion` 读取账本、回执和反馈，仅额外视觉要求需要图像。所有匿名 TSDF/ESDF 只使用当前头部 3 去本体深度。

### 组装与发布

只框任务原文提及的目标、来源、目的地、支撑和参照实例。首帧按角色引用的类别与实例号或明示的计数条件筛选，后续按任务角色、永久 ID 和拆包产物证据关联。未点名的同类盒子、内衬和其他物体不登记，仅由本帧头部深度提供匿名障碍。

若双臂实测已在观测位、空手、静止、双爪全开、无活动命令且下使能，跳过回位建图和运动。否则 `capture_return_rgbd` 在本次上撤或停机后同步采集三路 RGBD，保留腕图，无需 Responses、Decisions、SAM3 或 FoundationPose。只读已提交实体，禁止更新物体身份与位姿。`update_scene(bind_target=false)` 只装配同一已提交版本中已有桌面和料盒的最近有效几何，叠加仅用本帧头部 3 去本体深度从空 TSDF 重建并重算的 ESDF。历史实体不得清除本帧匿名占据。通过覆盖和令牌校验后才规划回位。回位图只供避障。验收另采三图，各路曝光晚于动作和回位反馈。

```mermaid
flowchart TD
    S{"下一步需要 cuRobo 避障规划？"} -->|否| Z["按技能契约执行，不建图"]
    S -->|需要测量| O["observe_scene<br/>有效同帧复用，否则按权限同步采集"]
    O --> R["三路 RGB · Responses<br/>仅定位任务实例、历史 ID、直接支撑"]
    R --> V["SAM3 · 保留各可见视角掩码<br/>指定相机深度测量"]
    V --> K["精确 CAD + FoundationPose<br/>实测 OBB / 桌面 cuboid"]
    K --> DB["MemoryManager.commit_observation<br/>事务提交并同步版本"]
    DB -->|取件观测| I["选件 → 核对来源与目的地"]
    I -->|抓放规划| A["按永久 ID 选取全部有效实体"]
    DB -->|入口、让位或拆包就位| F0["仅选取已有桌面和料盒"]
    F0 --> B
    S -->|动作后需回位| J["capture_return_rgbd<br/>同步三路，不调用 Responses"]
    J -->|只读同一版本| F0
    J -->|当前头部 3、标定、实测关节，无实例掩码| Q
    A --> B{"本帧成功建立实体？"}
    B -->|是| N["取新实体"]
    B -->|否| H0{"数据库有该 ID 的历史实体？"}
    H0 -->|有| H1["取最近一次成功测量<br/>沿用原位姿、相机和时间，仅供避障"]
    H0 -->|从未建成| X["保留缺口，按授权补测或停止"]
    H1 --> P["update_scene · 完整清单、版本和用途"]
    N --> P
    P -->|同帧同用途同绑定且有效| T["复用场景"]
    P -->|新建| Q["组装本次请求<br/>实体清单与本帧掩码分别传输"]
    O -->|本帧深度、标定、曝光关节| Q
    Q --> M["服务端 · 具名层<br/>全量 CAD、OBB、桌面"]
    Q --> H["服务端 · 匿名层<br/>清空工作区，只融合头部 3 去本体深度"]
    M --> D["按本帧实测模型去重<br/>历史模型不清除占据"]
    H --> D
    D --> E["重算 ESDF"]
    M --> L["组合全工作区几何"]
    E --> L
    L --> C["核对实际层、覆盖、来源、数据库版本"]
    T --> C
    C -->|覆盖或绑定不符| X
    C -->|通过| F["scene_token → cuRobo 规划 → 核对绑定、关节与挂载 → Base 派发"]
```

每次新建只依赖**一个已提交的数据库版本和一次有效观测**。没有父图输入。抓放装配所有有效实体，空手只装配已有桌面和料盒。各自按永久 ID 使用最近一次成功建立的实体。其余物体仅用本帧头部可见深度。移动会撤销当前操作位姿，避障几何仍随原测量保留。工作区可复用已分配内存，历史匿名体素不会作为下一次建图的输入。因此，未入实体库且本帧头部看不见的遮挡物无法由这条匿名通道保留。

| 情况 | 具名层 | 本帧掩码和时间 |
|---|---|---|
| 本帧新测 | 采用已提交的实测物体或桌面 | 当前帧、指定相机和曝光时间 |
| 遮挡、只见残片、移动后未重测或失去跟踪 | 取最近一次成功测量的模型与位姿，仅作避障 | 保留原帧、相机、时间和测量版本。不提交该 ID 的几何掩码 |
| 从未建成过必要实体 | 报告缺少的 ID 和观测依据 | 根据观测授权补测或停止 |
| 已交付仍在工作区 | 仍可按原 ID 关联，不计本轮余件 | 回执证明交付，当前位姿另需测量 |
| 已确认移出工作区或作为输入被消耗 | 从活动清单退出，历史可查 | 退出依据绑定回执与视觉证据 |

**测量与去重。** 普通实例和桌面使用头部 3。只有 task1 从左盒取粉件用左腕 2 测 OBB 并供 GraspGen。指定视角深度至少 30 个有效点、覆盖率至少 50%，FoundationPose 至少 33 点。指定相机的测量不合格时不切换。OBB 和桌面按各自局部轴向外 20 mm 清理匿名体素，物体自身的尺寸保持实测值。实心 CAD 处理实体及距真实三角面 20 mm 内的带。敞口盒按壁和底清理，远离它们的独立物体仍占用空间。

**采集与操作。** 首帧只核对采集来源、时序和实测关节。编排、身份分组和测量提交完成后，才能按运动需要发布。历史桌面只供避障。缺少本帧桌面测量时不能拿旧桌高放置或去除抓取点云中的桌面。

**复用与失效。** [实体记忆](../../src/tianji_agent/memory/measurements.py)从已提交记录计算几何变化。支撑关系单独更新不改变测量版本。新曝光、位置变化、模型或有效清单变化要求重新核对。[空间记忆](../../src/tianji_agent/memory/spatial.py)检查世界、采集、控制代次、请求绑定、完整几何和版本。新建核对当前提交版本，复用保留原构建版本，同时记录本次已核对的版本。请求期间版本改变则拒收。`global` 在用途或绑定变化时重建。`reuse` 要求用途与绑定也相同。已装载的运动计划还须通过目标、臂、目的地、参数和实测起点检查。历史数据库状态本身不能授权运动。

**搬运交接。** `identify_target` 确认下一件时核对交接依据，结束临时交接。场景发布只验收版本、用途与覆盖，保留准备好的候选和执行臂。抓取和放置独立规划，连续搬运共用同一份已绑定的场景。验握并挂载后带载规划临时移除本件原位副本。放置及上撤沿用已规划路径，完成后解除挂载。后续空手运动另核对动作后的证据。回放只将有成功回执的有效组装快照列为阶段，绑定、复用与阻断归到对应调用。

**服务端入口。** 独立算法仓库 `algorithms/curobov2fast/robot_service/src/curobov2fast_robot_service/` 下，`semantic_transport.py` 核验传输与静止采集，`hybrid_mapping.py` 组装模型，`workspace_mapping.py` 处理匿名层，`collision_mapping.py` 计算碰撞层边界与预览。Agent 不导入这些实现。

## 5. 实体库的增删改查

```mermaid
flowchart LR
    G["登记 / 观测 / 操作 / 交付 / 加工"] --> M["MemoryManager"]
    M --> T["单次实验 SQLite 事务"]
    T --> E["entities · 当前状态"]
    T --> H["history · 事件证据"]
    T --> C["captures / instance_masks"]
    E --> R["object_changes · 单调版本"]
    R -->|提交后| P["ObjectMemory · 实体投影"]
    R -->|提交后| Q["GeometryState · 各 ID 最近实体与独立的操作位姿状态"]
    P --> L["scene_input · 单一提交版本"]
    Q --> L
    Q -->|变更 ID 与版本| S["SpatialMemory · 已发布场景与覆盖"]
    L -->|清单和来源| S
    C --> A["历史视觉参考"]
    H --> A
    H -->|物理回执| X["PolicyTaskProgress · 阶段、完成与再选"]
    S -->|已验证的覆盖与 ID| Y["空手运动 · 核对动作回执与反馈"]
```

路径为 `data/state/instances/<run_id>/object-memory.sqlite3`。每个实验从 1 分配永久 ID。参见 [MemoryManager](../../src/tianji_agent/memory/manager.py)、[ObjectDatabase](../../src/tianji_agent/memory/database.py)、[测量投影](../../src/tianji_agent/memory/measurements.py)和[实体契约](../../src/tianji_agent/memory/contracts.py)。

| 操作 | 入口 | 写入与约束 |
|---|---|---|
| 增 | `commit_grounding`、`commit_observation`、`register_product` | 登记器分配 ID，`creation_key` 唯一。加工产物新建 ID，同时登记来源 ID 和加工回执 |
| 删 | `record_delivery_observation`、`register_product` | 逻辑退出。后续同一会话、晚于交付的观测须证明交付点清晰为空且本件已离开工作区才记 `removed`。加工验收后输入记 `consumed`。保留历史，不物理删除。不以漏检、已交付或任务结束代替退出证据 |
| 改 | `commit_observation`、`record_operation`、`record_release`、`record_missing_inputs` | 更新已确认的框、直接支撑、几何、可见性、操作与释放证据。未见仅记录 `unseen`。动作使操作位姿失效。`GeometryState.latest` 保留最近的实体和原提交版本，`lost` 不等于离场 |
| 查 | `active_entities`、`reference`、`scene_input`、`revision` | 分别读取活动身份、历史参考、建图输入与已提交版本。底层 `get`、`entities`、`events`、`changes_since`、`identity_archive` 和 `head_camera` 用于按 ID、范围、版本和采集追溯 |

`history` 以实体与事件键去重。实体插入和更新触发 `object_changes`。只有事务提交后两份内存投影才消费同一批变更。`captures` 的元数据包含场景事实，掩码单独存储。事后回放保留当时版本。执行层缓存只在仍能对应已提交测量时显示位置。

任务进度持有本任务的责任、回执与结算状态。观测只传入已见 ID、采集 ID 和查找范围，不把感知坐标再复制到任务记录。选择动作只传永久 ID。产物登记保留输入、产物、加工证据和交付责任。取件来源在动作发生时冻结为回执，不能当作当前位置。

| 存储 | 写入和读取 | 失效与删除 |
|---|---|---|
| [空间投影](../../src/tianji_agent/memory/spatial.py) | `accept_publication` 接受已核验发布，`collision_snapshot` 与 `motion_binding` 提供查询 | `invalidate` 令相应发布失效。`mark_carried` 处理已持物。投影不写回实体位置 |
| [历史查询](../../src/tianji_agent/memory/relations.py) | `ObjectHistory.confirmed_placements` 将当前阶段回执与同次实验的已确认交付按提交顺序关联。`relation_at` 查询指定观测的关系 | 只读，顺序查询不能改写身份或位置 |
| [编排记忆](../../src/tianji_agent/orchestration/compilation_memory.py) | `data/state/compilation-memory.sqlite3` 中 `record_failure` 按请求记录编排失败，`record_execution_failure` 按实验记录执行失败。`snapshot` 按可执行契约指纹选取证据 | 同键去重。新任务和任务重置保留，`forget_run` 删除指定实验关联的两类失败 |
| [实验归档](../../src/tianji_agent/lab/store.py) | 按实验 UUID 关联目录、事件、模型调用与实例库 | [DELETE /api/experiments/{identifier}](../../src/tianji_agent/lab/routes.py) 仅在已结束且未被占用时执行整次物理删除，包括对应实例目录、事件日志、失败记录与归档。运行时技能不调用这个接口 |

单个物体退出、场景过期和删除实验是三件独立的事。离线核对使用只读归档，不改写原始实验。

## 6. 颜色、形状、资产与实例

独立库入口为 Ubuntu 的 `/home/guangyu/projects/CAD/runtime/cad_catalog.json`，运行时由 `LUNA_CAD_ROOT` 选择库根。当前 web 挂载点为 `/opt/cad`。项目的 [CAD 运行副本](../../assets/cad-library/)用于未设置库根的环境。模型库与每个实验的实体库各有自己的标识。

| 当前精确模型 | 可用编号 | 识别与几何 |
|---|---|---|
| 黑色工件 | `black_workpiece`、`THREADED_VISUAL_SAMPLE_MM` | 小型中空矩形壳体、厚直壁、暗色内腔。排除实心块与杯。999 个三角面 |
| 蓝色盒子 | `blue_box`、`blue_box_410x310x145` | 大号蓝色敞口料盒、凸起直边。1000 个三角面。左右盒可共用资产，各有自己的 ID 和 6D 位姿 |

这两个 `visual.stl` 的三角面属性均为零。外观参考来自目录信息、预览和[可见特征配置](../../config/workcell/cad-bindings.json)。仿真显示颜色不能作为识别真值。

1. [首帧与后续关联](../../src/tianji_agent/orchestration/scene_grounding.py)先将任务角色、同物分组和相关历史绑定。完整模型编号或已知别名显式指定时，以指令绑定为准，仍核对角色、类别和历史冲突。
2. 未给编号时，Responses 对照三路当前 RGB、预览和可见特征逐实例选择 `cad_asset_id`。只有一个模型吻合才选中。仅凭“黑色”“蓝色”或“CAD”不能绑定。没有可信匹配的新对象允许用实测 OBB，桌面单独拟合。已固定资产和本次绑定冲突时停止。
3. 资产 ID 确定使用哪个网格。FoundationPose 用指定头部相机的当前 RGBD、SAM3 掩码和标定求该件 6D 位姿。程序核对模型来源、网格哈希和实例绑定。相同资产不代表同一物体。已知 CAD 缺深度时不能偷偷改用另一相机或改造位姿。

## 7. 模型调用契约

**Decisions 和 Responses 是两种模型接口。** 它们没有独立的图技能名。图外路由和首帧编排、技能处理函数、授权的视觉路由分别按用途调用。`check_request` 在发出 HTTP 请求前核对调用方、触发原因、待解决问题、接口与证据。`resolved_effects` 记录问题是否已回答。有效的否定可以解决一个问题，同时使动作验收失败。不能通过重复请求把否定改成通过。

| 接口与用途 | 授权调用方 | 前提 | 必答事实 |
|---|---|---|---|
| Decisions · `route_task` | `route_task` | `authorized_caller`、`unresolved_need`、`task_text`、`one_question` | `task_route` |
| Responses · `initial_scene` | `initial_scene` | `authorized_caller`、`unresolved_need`、`current_triplet` | `boxes`、`identity`、`roles`、`support` |
| Responses · `compile_task` | `compile_task` | `authorized_caller`、`unresolved_need`、`current_triplet` | `graph`、`boxes`、`identity`、`roles`、`support` |
| Responses · `locate_and_assign_instances` | `observe_scene`、`check_remaining_inputs`、`ground_task`、`verify_placement` | `authorized_caller`、`unresolved_need`、`current_triplet` | `boxes`、`identity`、`roles`、`support` |
| Responses · `scene_identity_and_roles` | `observe_scene`、`check_remaining_inputs`、`ground_task`、`verify_placement` | `authorized_caller`、`unresolved_need`、`current_triplet` | `identity`、`roles`、`support` |
| Responses · `propose_object_poses` | `perceive_placement_zone` | `authorized_caller`、`unresolved_need`、`current_triplet`、`bound_target`、`measured_placement` | `object_poses` |
| Responses · `verify_unpacking` | `verify_unpack` | `authorized_caller`、`unresolved_need`、`current_triplet`、`post_action_frame`、`post_return_frame` | `unpack_result`、`boxes`、`identity` |
| Responses · `evaluate_graph_condition` | `router` | `authorized_caller`、`unresolved_need`、`current_triplet` | `branch` |
| Responses · `verify_task_visual_conditions` | `verify_task_completion` | `authorized_caller`、`unresolved_need`、`current_triplet` | `visual_conditions` |
| Decisions · `verify_grasp_held` | `verify_grasp` | `authorized_caller`、`unresolved_need`、`executing_wrist`、`one_question`、`after_lift`、`low_opening` | `object_held` |

- 上表列基础契约。两个定位用途由 `verify_placement` 调用时，还要核对 `bound_target`、`post_action_frame`、`post_return_frame`，同时要求 `placement` 和 `delivery_identity`。按需合并 `unpack_input`、来源清点、下一件定位和独立视觉条件。后续需要框时一次返回框和归属，能复用则不重复请求。
- `route_task` 在采集前只问一个纯文本问题。`verify_grasp_held` 仅在抬升后开度小于 300 时，用执行臂腕图询问一次。300 至 10000 含边界按持物处理，超过 10000 异常停止。未知、失败和有效空抓分别处理。
- `ground_task` 的后续定位仅限获准恢复。`plan_place` 消费已有请求或固定候选，放置规划无解直接持物停止。`verify_task_completion` 只为未解决的独立视觉条件提问。`router` 不采图。`select_target`、`update_scene` 和 `vla_unpack` 不自行请求视觉模型。
- 模型配置分工为 Decisions 使用 `gpt-6-luna`，所有 Responses 统一使用 `gpt-6.2-sol`。历史回放使用归档答案，不能用旧记录推断新请求的正确率。

## 8. 契约对照

表格取自本次实际加载的注册表和模板库，使用代码中的事实名以便反查。入口还要核对 `requires`、`requires_any`、`requires_after`、作用域与参数。`preconditions` 是运行时证据，不能仅靠图状态置位声明满足。表中列出基础契约，调用参数可能增加要求。`outputs` 是结果字段，`provides` 与 `planning_effects` 供图状态流转。只有立即验证项全成立且处理程序正常完成，才能按成功边推进。`verify_by` 的效果留待指定调用方证明。根图结束时不得剩余待核验效果。

### 子图

| 名称 | 运行前证据 | 即时效果 | 延后效果 → 验收者 |
|---|---|---|---|
| `observe_map_v1` | `roles_bound`、`no_held_target` | `current_measurement`、`collision_scene`、`scene_updated` | — |
| `return_observe_v1` | `roles_bound`、`no_held_target`、`pending_action` | `observation_pose` | 保留待验动作 |
| `task1` | `scene_observed`、`no_pending_release` | `opening_bound`、`retreat_completed`、`observation_pose` | `target_at_destination` → `verify_placement` |
| `transfer_from_observation_v1` | `target_measured`、`destination_bound`、`scene_observed`、`release_region` | `opening_bound`、`retreat_completed`、`observation_pose` | 回位后由 `verify_placement` 核实 `target_at_destination` |
| `ground_task_v1` | `compiled_task`、`rgb_triplet` | `roles_bound` | — |
| `unpack_v1` | `no_held_target`、`unpack_input_bound` | `process_stopped`、`observation_pose` | `unpacked_product` → `verify_unpack` |

`ground_task_v1` 是可引用的模板。三张固化主图直接调用 `ground_task`。`return_observe_v1` 从路由进入，仍须先验证任务已绑定、无持物，保留本件待验回执。`task1` 的图状态还要求观测位与当前取件测量。每张子图都必须走到自己的 `end`。

### 技能

| 名称 | 运行前证据 | 即时效果 | 延后效果 → 验收者 |
|---|---|---|---|
| [`bind_next_transfer`](../../skills/bind_next_transfer/contract.json) | `roles_bound`、`no_held_target`、`no_pending_release` | `selection_known` | — |
| [`capture_return_rgbd`](../../skills/capture_return_rgbd/contract.json) | `roles_bound`、`no_held_target`、`pending_action` | `return_rgbd` | — |
| [`check_remaining_inputs`](../../skills/check_remaining_inputs/contract.json) | `no_held_target`、`no_pending_release` | `remaining_known` | — |
| [`choose_arm`](../../skills/choose_arm/contract.json) | `target_measured`、`destination_bound`、`scene_observed`、`release_region` | `arm_bound` | — |
| [`clear_obstructing_arm`](../../skills/clear_obstructing_arm/contract.json) | `recovery_bound`、`no_held_target`、`collision_scene`、`return_map`、`arm_obstructed` | `arm_cleared` | — |
| [`execute_grasp`](../../skills/execute_grasp/contract.json) | `target_measured`、`source_matched`、`no_held_target`、`arm_bound`、`collision_scene`、`grasp_path` | `lift_completed` | `holding_target` → `verify_grasp` |
| [`execute_place`](../../skills/execute_place/contract.json) | `holding_target`、`destination_bound`、`collision_scene`、`place_path` | `gripper_open`、`retreat_completed` | `target_at_destination` → `verify_placement` |
| [`filter_grasp_poses`](../../skills/filter_grasp_poses/contract.json) | `grasp_pool`、`arm_bound`、`scene_observed` | `filtered_pool` | — |
| [`generate_grasps`](../../skills/generate_grasps/contract.json) | `target_measured`、`scene_observed` | `grasp_pool` | — |
| [`ground_task`](../../skills/ground_task/contract.json) | `compiled_task`、`rgb_triplet` | `roles_bound` | — |
| [`identify_destination`](../../skills/identify_destination/contract.json) | `target_measured` | `destination_bound` | — |
| [`identify_target`](../../skills/identify_target/contract.json) | `scene_observed`、`no_pending_release` | `target_measured`、`source_matched` | — |
| [`move_to_observe`](../../skills/move_to_observe/contract.json) | `no_held_target`、`collision_scene`、`return_map` | `observation_pose` | — |
| [`observe_scene`](../../skills/observe_scene/contract.json) | `roles_bound`、`no_held_target` | `current_measurement` | — |
| [`perceive_placement_zone`](../../skills/perceive_placement_zone/contract.json) | `target_measured`、`destination_bound`、`scene_observed`、`rgb_triplet`、`no_held_target` | `release_region` | — |
| [`plan_grasp`](../../skills/plan_grasp/contract.json) | `target_measured`、`source_matched`、`arm_bound`、`filtered_pool`、`collision_scene` | `grasp_path` | — |
| [`plan_place`](../../skills/plan_place/contract.json) | `holding_target`、`destination_bound`、`release_region`、`collision_scene` | `placement_candidates`、`place_path` | — |
| [`prepare_unpack`](../../skills/prepare_unpack/contract.json) | `no_held_target`、`unpack_input_bound` | `pink_on_table`、`unpack_ready` | — |
| [`select_target`](../../skills/select_target/contract.json) | `scene_observed`、`no_pending_release` | `selection_known` | — |
| [`update_scene`](../../skills/update_scene/contract.json) | `no_held_target`、`scene_update_input` | `collision_scene`、`scene_updated` | — |
| [`verify_grasp`](../../skills/verify_grasp/contract.json) | `lift_completed` | `holding_target` | — |
| [`verify_placement`](../../skills/verify_placement/contract.json) | `opening_bound`、`retreat_completed`、`no_held_target` | `target_at_destination` | — |
| [`verify_release`](../../skills/verify_release/contract.json) | `gripper_open`、`retreat_completed` | `opening_bound` | — |
| [`verify_task_completion`](../../skills/verify_task_completion/contract.json) | `roles_bound`、`no_held_target`、`no_pending_release` | `goal_confirmed` | — |
| [`verify_unpack`](../../skills/verify_unpack/contract.json) | `process_stopped`、`no_held_target` | `unpacked_product` | — |
| [`vla_unpack`](../../skills/vla_unpack/contract.json) | `no_held_target`、`pink_on_table`、`unpack_ready` | `process_stopped`、`observation_pose` | `unpacked_product` → `verify_unpack` |

共 26 个处理入口，24 个可由主图编排。`capture_return_rgbd` 专供动作后内部回位。`clear_obstructing_arm` 仅用于有明确臂间干涉及可解除证据的获准恢复。查阅 [效果判断](../../src/tianji_agent/runtime/skill_effects.py) 和 [调用与作用域检查](../../src/tianji_agent/runtime/controller.py)。

### 如何判断一个步骤是否真的完成

同一次调用要能追到触发原因、图节点、前提证据、处理结果、即时效果和待验收项。例如 `execute_grasp` 完成抬升后，`holding_target` 仍待 `verify_grasp` 确认。`execute_place` 与 `verify_release` 不能替代视觉验放。`vla_unpack` 核实停机后，不能先登记产物再补验。终止任务用 `task_failure`，技能异常用带调用 ID 的 `skill_error`。

## 仓库分层与提交边界

| 入口 | 所有权 | 输出 |
|---|---|---|
| [感知适配](../../src/tianji_agent/perception/instances/registration.py) 与 [归属证据](../../src/tianji_agent/perception/instances/bindings.py) | 解释 Responses 身份分组、当前框、候选、支撑关系和请求来源 | 本帧实例登记、交付观测与测量绑定 |
| [实例登记](../../src/tianji_agent/memory/registration.py) | 核对物理状态和库版本，在事务内分配永久 ID、写入测量和历史 | 已提交实体和分组对应的永久 ID |
| [任务账本](../../src/tianji_agent/runtime/task_ledger/) | 读取身份、动作回执和任务范围，记录选择及完成责任 | 任务阶段、余件和完成判断 |
| [场景发布技能](../../src/tianji_agent/runtime/scene_publication.py) | 固定输入、申请建图或选定目标、取得回包、归档 | 本次发布证据 |
| [空间记忆](../../src/tianji_agent/memory/spatial.py) | 统一验证新建、目标绑定和复用的版本、场景令牌、图层与头部深度来源 | 场景可用性及已核验的实体 ID |
| [共享几何](../../src/tianji_agent/geometry/) | 只计算投影、几何边界和位姿一致性 | 数值或核对结果 |

完整观测独立提交物理记忆。没有任务账本时，合法观测仍可提交。回位采集不写入实例测量。普通观测在提交后按需更新任务账本。任务结算不改变碰撞清单。登记产物与消耗输入在同一事务内完成。普通写入无法通过只改状态移除加工输入。

```mermaid
flowchart LR
    V[Responses 与三路观测] --> A[感知适配]
    A --> M[物理记忆与 SQLite]
    M -->|已提交身份与回执| L[任务账本]
    M -->|同一版本按运动用途选取实体| U[update_scene]
    H[当前头部深度] --> U
    U --> C[cuRobo]
    C -->|候选场景| S[空间记忆核验]
    S -->|令牌和通过核验的覆盖| P[规划与执行]
```

在仓库根目录运行 `python3 scripts/diagnostics/check_layers.py`。检查器解析 Python 导入并报告包级循环及关键越层引用。运行时仍需核对每个物理回执和当前帧。
