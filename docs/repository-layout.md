# 仓库目录索引

应用入口是 src/tianji_agent/app.py。工作台提交任务后，orchestration 编排任务图，runtime 驱动 robot_skills。各技能通过 robot 联系 Base，通过 algorithm_clients 联系算法服务。实验结果由 lab 归档。

## 本机运行数据

| 路径 | 写入者 | 读取者与用途 |
| --- | --- | --- |
| data/experiments/{real_robot,pink_objects,black_cad_objects,other}/ | 实验录制器 | 实验室按中文名和时间目录展示，永久 ID 保持回放链接有效。 |
| data/experiments/…/日期_时间/ | 实验录制器、视频编码器 | 清单、逐步事件、图证据、录像、模型调用和记录的图像。同秒并发用序号区分。 |
| data/experiments/.pending/ | 旧版实验兼容目录 | 实验室仍可读取先前待保存的条目。新实验直接写入所选正式目录。 |
| data/state/instances/运行 UUID/object-memory.sqlite3 | MemoryManager | 当前任务与历史回放按同一永久 ID 读取各自独立的物体和观测。 |
| data/state/compilation-memory.sqlite3 | Responses 编译记忆 | 跨任务保留按版本筛选的编排示例和失败记录。 |
| data/state/event-logs/ | 独立执行器 | 未启用实验录制时保存事件流，按需建立。 |
| data/state/release.lock | 部署工具 | 有后台发布者时协调工作台的连接切换。 |
| data/settings/planning.json | 工作台规划设置 | Agent 启动及设置接口读取操作员已保存的值。 |
| data/settings/base.json | 部署服务 | 当前选择的 Base 连接。工作台空闲时应用切换。 |
| data/cache/cad-build/ | 离线 CAD 构建工具 | 重建模型时产生的中间文件。 |

服务启动时由 deploy/upgrade_state.py 迁移旧数据卷中的编译记忆、实例库、事件日志和设置。脚本可重复执行，遇到同名实例会报告冲突并保留两份数据。启动器已经发布新 Base 连接时，旧连接会留在 data/settings/base-before-upgrade.json。

## 本次清理的旧位置

| 原位置 | 核对结果与去向 |
| --- | --- |
| src/luna_mujoco/ | 应用包已改名为 src/tianji_agent/。真机与仿真通过同一 Base 接口接入。 |
| dependencies/algorithm-clients/ | 三个发布 wheel 与实际使用的 cuRoboV2-Fast 源码客户端现统一在 src/tianji_agent/algorithm_clients/。 |
| resources/ | 工位与机器人配置在 config/，CAD 数据、可达域和 VLA 程序在 assets/，碰撞标定报告在 docs/reports/robot-calibration/。 |
| resources/planning-service/ | 165 个文件逐个与算法仓库的 curobov2fast/robot_service/resources/planning-service 核对内容。算法仓库存有对应文件，Agent 的重复副本已移除。 |
| data/acceptance/、recovery-test-*/ | 早期验收与恢复演练的证据，已移出工作目录。 |
| data/gap-native-20261103/、gap-policy-examples/、sync-backups/ | 外部工程迁移包、旧策略示例与工作树备份，已移出工作目录。 |
| data/foundationpose-registry/、render_meshes/ | 旧注册和渲染缓存，现役算法服务使用自己的注册数据。assets/render_meshes/ 是空的旧浏览器缓存目录，已清理。 |
| data/runs/ | 编译记忆和当前保留的真机实例库迁到 data/state/。旧日志、历史实例库、临时脚本与报告已移出工作目录。 |
| data/object-memory.sqlite3、world-inventory.sqlite3 | 旧版整库的历史快照，已移出工作目录。 |
| data/web-target/、planning-settings.json | 当前值分别迁到 data/settings/base.json 和 planning.json。 |
| 原 data/experiments/.trash/ | 旧回收区中 1,188 条已删除记录及其独立实例库、日志均已永久清除。 |

Ubuntu 原有历史材料保存在 ~/.local/share/tianji-agent/archives/layout-20261210/。其中 migration.json 登记迁移路径。当前实验和数据库留在仓库的 data/。Git 元数据由 .git/ 管理，web/dist/ 和 web/node_modules/ 分别由前端构建与包管理器生成。

## 后端

| 路径 | 职责 |
| --- | --- |
| `src/` | 可安装的 Python 源码。 |
| `src/tianji_agent/` | Agent 应用、命令行和服务重载入口。 |
| `src/tianji_agent/algorithm_clients/` | 五个独立算法服务的客户端。 |
| `src/tianji_agent/algorithm_clients/curobov2fast/` | 实际 HTTP 规划及机器人几何客户端、数据契约和 CPU 传输。 |
| `src/tianji_agent/algorithm_clients/foundationpose/` | FoundationPose 的已发布 HTTP 客户端 wheel。 |
| `src/tianji_agent/algorithm_clients/graspgen/` | GraspGen 的已发布 HTTP 客户端 wheel。 |
| `src/tianji_agent/algorithm_clients/sam3/` | SAM3 的已发布 HTTP 客户端 wheel。 |
| `src/tianji_agent/cad/` | 关联 CAD、位姿估计、跟踪和离线抓姿。 |
| `src/tianji_agent/console_api/` | 工作台相机及场景编辑接口、Base 连接选择。 |
| `src/tianji_agent/lab/` | 实验命名与保存、日志、录像编码及归档只读回放。 |
| `src/tianji_agent/memory/` | `manager.py` 按实验管理物体库与场景版本。`registration.py` 绑定永久 ID，`measurements.py` 提交实测几何，`relations.py` 查询物理历史。 |
| `src/tianji_agent/orchestration/` | 任务路由、固化图绑定、Responses 在线编排和视觉判断。 |
| `src/tianji_agent/perception/` | 串联相机观测、分割、测量与证据有效性。 |
| `src/tianji_agent/perception/geometry/` | 深度投影、机器人剔除、物体表面、料盒和支撑平面。 |
| `src/tianji_agent/perception/instances/` | 候选、分组、身份、观察顺序和测量归属。此处把 Responses 协议转换为物理登记输入。 |
| `src/tianji_agent/geometry/` | 无状态的投影与碰撞图层几何核对，感知、规划与记忆共享。 |
| `src/tianji_agent/planning/` | 编排抓放规划，处理轨迹、规划设置和可达性。 |
| `src/tianji_agent/planning/grasp/` | 抓姿生成结果、角度限制和夹爪接触几何。 |
| `src/tianji_agent/planning/place/` | 容器和桌面释放、支撑面、空间关系及目标姿态计算。 |
| `src/tianji_agent/robot/` | 与 tianji_base 通信、关节反馈、夹爪与坐标系。 |
| `src/tianji_agent/robot_skills/` | 执行观测、抓放、回位、拆包及验收。 |
| `src/tianji_agent/runtime/` | 执行任务图、处理动作回执、调度恢复。场景发布与归档在 `scene_publication.py`。 |
| `src/tianji_agent/runtime/task_ledger/` | 按当前任务记录责任、顺序、回执和阶段结算。 |
| `src/tianji_agent/scene/` | 准备碰撞场景请求和传输数据。场景有效性由物理记忆中的空间记忆统一核验。 |
| `src/tianji_agent/task_graph/` | 任务图结构、技能注册、前提和结果校验。 |
| `src/tianji_agent/workcell/` | 读取工位、命名位置与拆包配置。 |

## 静态模型与配置

| 路径 | 职责 |
| --- | --- |
| `assets/` | 部署所需的只读二进制与模型资产。 |
| `assets/cad-library/` | 独立 CAD 库的便携数据集。配置 LUNA_CAD_ROOT 的部署直接读取外部 CAD/runtime。 |
| `assets/cad-library/cad/` | 以米为单位的派生几何和来源清单。 |
| `assets/cad-library/cad/black_core/` | 黑色工件的几何。 |
| `assets/cad-library/cad/blue_box/` | 蓝色料盒的几何。 |
| `assets/cad-library/cad/pink_wrapped/` | 粉包的离线模型资产，线上无 CAD 目标按当次观测建模。 |
| `assets/cad-library/cad/source/` | 用于核对哈希和重建的原始 CAD。 |
| `assets/cad-library/cad_catalog/` | 供视觉识别使用的 CAD 外观参考图。 |
| `assets/cad-library/registration_meshes/` | FoundationPose 配准用网格与对应散列。 |
| `assets/marvin_urdf/` | Marvin 机器人模型。Base、碰撞球计算与浏览器模型预览读取 URDF。 |
| `assets/marvin_urdf/Marvin M6-S-CCS-696-V4.0_Base_and_Stand_Asm urdf/` | 原厂底座与立柱装配模型，保留模块相对路径。 |
| `assets/marvin_urdf/Marvin M6-S-CCS-696-V4.0_Base_and_Stand_Asm urdf/meshes/` | 原厂底座与立柱的网格文件。 |
| `assets/marvin_urdf/meshes/` | 组合机器人 URDF 使用的网格。 |
| `assets/marvin_urdf/meshes/collision/` | 用于几何核验的碰撞网格。 |
| `assets/marvin_urdf/meshes/visual/` | 用于模型显示的表面网格。 |
| `assets/marvin_urdf/rag100_050/` | RAG100-050 夹爪模型与供应方文件。 |
| `assets/marvin_urdf/rag100_050/meshes/` | 夹爪连杆网格，保留 URDF 所引用的相对名称。 |
| `assets/reachability/` | A、B 臂的离线单臂可达域。加载时验证模型指纹。 |
| `assets/vla/` | 发送给 Base 的拆包程序压缩包。 |
| `config/` | 随源码版本管理的任务配置与标定。 |
| `config/robot/` | 碰撞球配置和由机器人模型校验的观测关节预设。 |
| `config/task-graphs/` | `graphs.json` 保存固化主图与来源实验，`subgraphs.json` 保存两类主图共用的固定子图。 |
| `config/workcell/` | 工位区域、当前观测位、场景假设、CAD 绑定和拆包能力描述。 |

## 技能契约

| 路径 | 职责 |
| --- | --- |
| `skills/` | 每个技能一个目录。运行时读取 contract.json 和 SKILL.md。 |
| `skills/update_scene/` | 从实测实例或回执绑定的头部深度更新碰撞场景，按需绑定抓取目标。 |
| `skills/check_remaining_inputs/` | 根据来源区覆盖、当前观测与交付回执，核对余件和工位占用。 |
| `skills/choose_arm/` | 依据取件位置与释放目标的可达性选择同一执行臂。 |
| `skills/execute_grasp/` | 执行已规划的进抓、闭爪和上提，记录 Base 回执。 |
| `skills/execute_place/` | 执行持物搬运、目标位开爪和撤退，记录运动与夹爪反馈。 |
| `skills/filter_grasp_poses/` | 按所选臂筛查张开夹爪与可见环境的干涉，保留候选索引与拒绝原因。 |
| `skills/ground_task/` | 将已编排的任务角色与当前观测中的实例绑定。 |
| `skills/identify_destination/` | 解析任务所指的目的地，绑定当前支撑面、容器或配置区域。 |
| `skills/identify_target/` | 核对当前工件身份、几何和来源支撑，供规划使用。 |
| `skills/move_to_observe/` | 依据双臂反馈核对或执行回观测位的运动。 |
| `skills/observe_scene/` | 获取任务需要的相机观测，并将视觉证据绑定到对应实例。 |
| `skills/perceive_placement_zone/` | 测量目标放置区的可用空间和支撑几何。 |
| `skills/plan_grasp/` | 调用 cuRoboV2-Fast 规划到预抓位、进抓及上提的轨迹。 |
| `skills/plan_place/` | 按实际挂载和物体候选规划搬运、释放和上撤。桌面 A 点仅供 `task1` 使用。指端 XY 固定，释放高度为该点实测桌高加 105 至 140 mm，步长 5 mm，低位优先。 |
| `skills/prepare_unpack/` | 用当前碰撞场景规划并移动双臂到 VLA 拆包初始位。 |
| `skills/select_target/` | 从当前已观测、尚待处理的实例中选择下一件。 |
| `skills/verify_grasp/` | 按夹爪实测计数核验持物，近闭合时结合执行臂腕图。 |
| `skills/verify_placement/` | 读取交付回执，核对工件和目的地是否与本次任务对应。 |
| `skills/verify_release/` | 用目标到位及执行夹爪全开反馈登记本件释放。 |
| `skills/verify_task_completion/` | 按任务范围核对已交付工件、剩余数量与要求的最终状态。 |
| `skills/verify_unpack/` | 由 Responses 复核拆包后的观测，成功时返回已绑定的黑件 ID。 |
| `skills/vla_unpack/` | 启动对应工件的 VLA，管理计时、停止和下使能回执。 |

## 前端

| 路径 | 职责 |
| --- | --- |
| `web/` | 工作台前端与构建配置。 |
| `web/src/` | 浏览器入口与样式入口。 |
| `web/src/geometry/` | 碰撞球、抓姿、放置与可达域的三维绘制。 |
| `web/src/lab/` | 实验列表、已录证据和执行图页面。 |
| `web/src/lab/graph/` | 绘制运行时执行图和已归档的图证据。 |
| `web/src/lab/library/` | 按目录与中文名列出实验。 |
| `web/src/lab/replay/` | 展示已录视频、物体、轨迹与恢复过程。 |
| `web/src/scene/` | 仿真场景编辑器与 CAD 资产选择。 |
| `web/src/shared/` | 多页面使用的接口、回执、故障与时间线格式。 |
| `web/src/shell/` | 工作台页面布局、导航和生命周期。 |
| `web/src/task/` | 任务提交、运行状态、相机、规划设置及任务账本。 |

## 部署、工具和文档

| 路径 | 职责 |
| --- | --- |
| `deploy/` | Agent 镜像、Compose、服务管理、浏览器连接和源码打包。 |
| `docs/` | 当前手册、专题设计、实测报告与历史记录。 |
| `docs/architecture/` | 组件边界、算法设计、数据来源与物料溯源。 |
| `docs/figures/` | 手册和报告引用的图像。 |
| `docs/figures/meeting-2026-12-04/` | 12 月 4 日演示的配图。 |
| `docs/figures/meeting-2026-12-04/PDF-images/` | 演示 PDF 用的插图。 |
| `docs/figures/meeting-2026-12-04/PDF-images/架构图/` | PDF 中的架构示意图。 |
| `docs/figures/meeting-2026-12-04/PDF-images/相机原图/` | PDF 中的原始相机照片。 |
| `docs/figures/meeting-2026-12-04/PNG/` | 演示位图导出。 |
| `docs/figures/meeting-2026-12-04/SVG/` | 演示矢量图原稿。 |
| `docs/figures/real-memory-bc36cc27/` | 指定真机实验的实例记忆配图。 |
| `docs/figures/real-memory-bc36cc27/sources/` | 本次报告使用的冻结证据索引。 |
| `docs/figures/real-memory-bc36cc27/sources/arrays/` | 冻结的数值数组。 |
| `docs/figures/real-memory-bc36cc27/sources/collision/` | 报告引用的碰撞场景阶段。 |
| `docs/figures/real-memory-bc36cc27/sources/collision/assets/` | 由阶段记录引用的几何文件。 |
| `docs/figures/real-memory-bc36cc27/sources/decisions/` | 已归档的视觉判断。 |
| `docs/figures/real-memory-bc36cc27/sources/decisions/images/` | 判断输入的原图。 |
| `docs/history/` | 旧设计和实施记录。 |
| `docs/history/designs/` | 按日期保存的早期系统方案。 |
| `docs/history/plans/` | 按日期保存的实施计划。 |
| `docs/history/skills/` | 历史技能契约快照。 |
| `docs/history/skills/2026-10-13-observation/` | 10 月 13 日的观测技能版本。 |
| `docs/history/skills/2026-10-13-observation/inspect_scene/` | 历史版本的 `inspect_scene` 观测技能及回归参考。 |
| `docs/history/skills/2026-10-13-observation/inspect_visual_result/` | 历史版本的 `inspect_visual_result` 观测技能及回归参考。 |
| `docs/history/skills/2026-10-13-observation/move_to_observe/` | 历史版本的 `move_to_observe` 观测技能及回归参考。 |
| `docs/history/skills/2026-10-13-observation/observe_geometry/` | 历史版本的 `observe_geometry` 观测技能及回归参考。 |
| `docs/history/skills/2026-10-13-observation/observe_result/` | 历史版本的 `observe_result` 观测技能及回归参考。 |
| `docs/history/skills/2026-10-13-observation/observe_scene/` | 历史版本的 `observe_scene` 观测技能及回归参考。 |
| `docs/operations/` | 当前部署、技能边界、操作和回放说明。 |
| `docs/reports/` | 可追溯的实验及工程验证报告。 |
| `docs/reports/2026-09/` | 2026-09 的实测报告。 |
| `docs/reports/2026-10/` | 2026-10 的实测报告。 |
| `docs/reports/2026-11/` | 2026-11 的实测报告。 |
| `docs/reports/reference/` | 报告引用的版本和来源清单。 |
| `docs/reports/robot-calibration/` | 机器人夹爪与连杆碰撞模型的测量和拟合记录。 |
| `scripts/` | 人工运行的离线工具。 |
| `scripts/cad/` | 构建、渲染、校验与发布 CAD 数据。 |
| `scripts/diagnostics/` | 诊断执行耗时、观测回执与模型输入。 |
| `scripts/geometry/` | 审查机器人碰撞几何、重新拟合或重放历史标定。 |
