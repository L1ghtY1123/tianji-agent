---
name: luna-policy-isolation
description: Use when modifying, debugging, extending, or reviewing tianji-agent task planning, robot skills, visual decisions, objects mapping, placement, or cuRoboV2-Fast integration. Preserves the ownership boundary between Responses, Decisions, and physical skills.
---

Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。每个视角保留 RGB 掩码，独立达到 30 个有效点且深度覆盖至少 50% 的视角提供点云。同一帧同一类别复用框，空框表示这一路没有候选。已在指定盒位实测开爪的物体在数据库登记完成，永久退出实例关联。确认投盒的该件退出后续身份匹配；盒外放置在释放后找回原 ID 并核对编译条件。

每件释放后先用释放帧建立避障局部图，再回观测位。逐个清台在每次交付回位后采集新三图。同一次 Responses 返回各实例的三路框、相关历史 ID、来源覆盖和余件顺序。来源完整可见且没有余件时结束循环。

匿名层只融合头部深度。全局和局部图在合并当前及历史 TSDF 后按实测模型剔除体素，再重算 ESDF。实心 OBB、cuboid 的每面沿自身轴向外扩 0.02 m；实心 CAD 剔除网格实体和真实三角面外 0.02 m 的距离带，敞口盒沿实际盒壁和盒底剔除。敞口盒保留离开盒底和盒壁的独立障碍。

入盒在目标盒的绑定释放位姿实测全开时确认交付并保存原 ID。桌面位置 A 的 XY 固定于基座 Link_Base；释放后视觉找回原 ID，用当前 RGBD 核对桌面承托，同帧关联 Responses 判断原件是否占到投影的 A 区，包括压线。放到其他物体上时核对实际落点和该物体上表面的承托。

普通新任务用一次 Responses 输出 graph、初始三图框、同物分组和角色顺序。有活动历史 ID 时独立比对编号图和历史参考，初始按数量原地结束时独立核验计数。后续有新定位需求的帧在一次请求中输出框和归属。对给定的首帧候选框逐一分组、拒绝或暂缓。后续新帧直接按物理实例返回每路可见框。每组至多包含每路相机的一个框，再匹配一个活动 ID、声明新物体或暂不绑定。一个历史 ID 在一帧内只能使用一次。放后观测可以参考已执行的开爪记录，实际落点由当帧证据确认。必要证据不足时，graph 结束并保留诊断。

真机和仿真均以本次同步采集的双臂实测关节为全局建图参考。各相机曝光和发布时逐关节与采集的偏差最多 1°。初始化建全局图。逐个清台在每次交付回位后采集新三图。同一次 Responses 返回各实例的三路框、相关历史 ID、来源覆盖和余件顺序。来源完整可见且没有余件时结束循环。最后一件回位后结束。局部更新关联同一实验、同一代次的上一版地图，补入当前可见的障碍和空间体素。未见且无移动记录的物体沿用原碰撞层。操作或观测已使位置失效的物体保留旧障碍并等待重测。首次建图必须发布全局底图。超差或缺少关节反馈时报告采样环节、机械臂和关节。

# Agent 任务策略隔离

本 skill 指导 Codex 开发，不是机器人运行时能力。先阅读项目 [AGENTS.md](../../../AGENTS.md) 和 README；AGENTS 是当前要求的唯一合同，本文不累积历史覆盖条款。不使用 JEV runtime 或 sub-agent。

| 层 | 职责 | 边界 |
|---|---|---|
| Responses | 全场景提案、独立任务要求及完整图，可绑定固定子图接口或编写自定义 body，模板与显式路由组由程序展开，每个任务只允许一次 Responses 图编排，校验失败即终止 | 归档原始输出与完整校验结果，通过后执行 |
| Decisions | 抬升后开度小于 300 时判断执行臂是否持物 | 有类型输出，按概率最大项取值，confidence 仅归档；不把动作提议当事实，不替代数值安全检查 |
| Memory | 时间记忆数据库保存实例和历史，空间记忆保存碰撞场景及其版本和有效性 | 原始观测、测量缓存及配置区域归执行层；时间记忆拒绝任务进度和当前碰撞有效性字段 |
| Runtime | 按 edge 执行、永久 ID 与参数绑定、事实版本、账本和已声明路径审计 | 不暗中移动、观测、换臂、建图或重播成功动作 |
| Robot skills | 选中能力内部算法、传感器与机器人接口 | 可固定内部步骤及真实前提，不串接隐藏任务流程 |

## 修改检查

首帧用 Responses 分相机框提示 SAM3。桌面仅在头部相机 3 取框及分割。每个视角保留 RGB 掩码，独立达到 30 个有效点且深度覆盖至少 50% 的视角提供点云。初始 Responses 直接在原始三图中建立同物框组。后续需要比对活动 ID 时使用原 graph 指定的角色和带时间的历史参考。抬升后先读执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。其余技能复用已采帧，身份不明、采集无效或需要新地图而无当前帧时结束待确认。释放帧可同时核验空爪、落点和建图。后续新帧由同一次 Responses 返回当前框和历史归属。SAM3 只在同帧 Responses 框中取掩码。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。任意入盒任务按绑定释放位姿和全开反馈确认交付。投盒后保留交付回执，移除该件具名碰撞层。头部看到的内容物表面进入匿名 TSDF/ESDF，遮挡处保持原有观测状态。盒壁与盒底保留 CAD。其余放置按任务要求以新观测验收落点。已入盒物体保留原 ID、目的盒和到位开爪回执。 多物体和加工任务使用同一组逐相机框和实例绑定。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。不同实例的问题并行，争用同一 ID 的结果保留待确认。桌面、容器和非任务物体同样参与。同一采集的已提交掩码可直接读取。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。多个固定角色的组合能放入单题时，一次选择完整绑定。其余角色按引用依赖绑定，同一轮的独立问题可并行。已有历史身份时，两视角已匹配、第三视角归属待定且没有矛盾证据，可用已匹配的视角核对历史 ID。第三视角继续待确认。

1. 追踪实际入口、contract、handler、模型输入、结果消费方与回放。只描述真实能力和前提，不用命名把旧 steps 包装成 graph。
2. graph 只接受当前 version=2；共享 subgraph 可循环处理运行时选中的输入，物体记录保存身份与历史。独立任务 subgraph 为可选表达。node ID 是控制节点，CAD asset ID 是模型，均不替代永久实例 ID。
3. 修改 questions 时分别核对 CAD 选择、实例身份、可见性、支撑、目标区域与全局完成。没有参考图片就不能声称图片存在；三相机证据可在公共输入或 question.instructions 内，日志需完整计数。
4. 入盒在目标盒的绑定释放位姿实测全开时确认交付并保存原 ID。桌面位置 A 的 XY 固定于基座 Link_Base；释放后视觉找回原 ID，用当前 RGBD 核对桌面承托，同帧关联 Responses 判断原件是否占到投影的 A 区，包括压线。放到其他物体上时核对实际落点和该物体上表面的承托。
5. 批处理每件交付后，复用释放帧更新回位地图，双臂回到配置观测位姿。逐个清台在每次交付回位后采集新三图。同一次 Responses 返回各实例的三路框、相关历史 ID、来源覆盖和余件顺序。来源完整可见且没有余件时结束循环。最后一件回位后结束。all/count 使用共享子图，初始数量不限制运行时成员。all 以最新观测确认来源盒已空结束本批，count 按请求数量验收。最终双臂回位由实际关节反馈验收。VLA 起始姿态仍属于加工技能前提。
6. CAD/OBB/cuboid 绑定永久 ID；Responses 给框并关联实例及目录，SAM3 取框内掩码，FoundationPose 估计位姿。核对当前位姿来源和坐标绑定。敞口 CAD 盒用当帧已关联的各视角深度分别提取盒底和盒沿，按目录中的内高求共同朝向和底面高度。可见轮廓用于校正平面内位置与航向，校正需通过各参与视角的深度复核。无法测定位姿时报告该盒 ID。仿真真值不进入感知或规划。
7. 桌面放置位置A使用基座固定 XY，普通入盒使用已配准盒子的内底面中心，实测支撑几何用于点位准入与碰撞检查，桌面释放时保持闭爪实测朝向。容器释放时夹爪 TCP 的 +Z 从基座 +X 朝 −Z 下倾，控制台可设 0° 到 90°，默认 45°。入盒时左臂 A 的 TCP +X 沿基座 −Y，右臂 B 的 TCP +X 沿基座 +Y。任务启动时冻结设置。夹爪指端 TCP 的释放 Z 等于实测桌面 Z 或盒口最高点 Z，加上抓取前测得的目标物体竖直高度，再加控制台冗余（默认 20 mm）。选臂与放置规划使用同一释放点。规划与执行按实际抓姿检查夹爪、持物和环境碰撞，目标或轨迹碰撞则停止。开爪时核对实测指端 TCP 与绑定的目标 XYZ，三维位置容差为 5 mm。
8. 任务技能首次返回 `failure` 或 `unknown` 即停止后续派发。结果和归档用 `failure_source` 标记来源。抓空、目标不明和规划失败记为 `task`，Base 通信、必需反馈和命令执行故障记为 `tianji_base`。保留原始错误与已执行动作的回执。
9. 删除替代实现时一并清理专属测试、依赖、prompt、前端和部署文件；迁移当前有效回归，不靠兼容分支保留旧框架。第三方 SDK 保持只读。涉及 cuRoboV2-Fast 的技能统一调用 cuRoboV2-Fast v0.9.0 服务及其公开 API。
10. 按 AGENTS 的 CPU 限额完成针对性测试、全量必要检查与真实仿真；报告成功与未覆盖的边界，不以健康接口替代任务验证。

模型 prompt、技能合同和观测边界参见 `docs/native-graph-implementation.md`、`docs/luna-skills-guide.md`。历史报告仅是当时的证据，不作为当前实现要求。

当前视觉调用边界见[技能与模型边界](../../../docs/luna-skills-guide.md)。同步三图的框、实例和区域占用归 Responses；普通抓放仅在抬升后开度小于 300 时使用执行臂腕部 Decisions。

## 2026-11-12 association and planning update


For an unknown object, one generation node combines four native 100-candidate GraspGen batches on the same cloud, sorts all 400 by score, and filters the executing arm’s TCP axes and physical jaw opening before planning. Each cuRoboV2-Fast grasp request contains the configured grasp_goalset_size ranked candidates. Fully rejected candidates are removed, later batches remain available, and the first grasp that passes all numerical checks ends planning. After a confirmed table release, voxel geometry retains its occupied cells with stale provenance until graph-controlled RGBD remapping.

Attachment follows completed Lift, confirmed holding and the target ID bound to this grasp. Planning and executing the entire grasp sequence use the detached robot and the official grasp-planning open-gripper model, with a separate closure check. Both Link3 fingers and both Link4 links of the executing gripper may contact the selected target during grasp, closure and Lift. The palm and the other arm retain their target checks. Other robot/environment and self-collision checks remain active. Successful verification prepares carrying geometry for later transport and placement. The earlier pre-Lift virtual carrying and opening-range path sweep implementation has been removed.

Responses 每个任务只编排一次，解析或图校验失败立即结束编译。固定模板由程序展开，逐物体子图的 completion_pose 在输出 schema 中限定为空，最终回位由根任务声明。执行采用三倍时间伸长和五次 Hermite 插值。轨迹经 Base 执行，关节与夹爪到位以 Base 实测回执为准。

抓取从目标沿末端 −Z 后退 150 mm 处接近，沿末端 +Z 进给，Lift 沿固定世界 +Z 提升 150 mm。放置从释放点正上方 150 mm 沿世界 −Z 下降，开爪后沿世界 +Z 上撤 150 mm。

verify_grasp 在抬升后读取执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。确认持物后，将本次完成抓取的目标永久 ID 绑定到夹爪并建立 attachment。空抓终止任务。缺少设备反馈时报告 Base 来源并保留原始错误。

无 CAD 物体以同一观测同一 ID 下实测掩码点云的可见范围确定 OBB。头腕共同确认的稀疏深度只贡献核实点。OBB 使用融合点云。GraspGen 只使用有效深度像素最多的合格掩码点云，持物和放置沿用实测几何。

未知物体按闭爪时的实测 TCP 变换 OBB 的八个角点，用分块外接球覆盖盒体，沿用本次抓取绑定的永久 ID。

GraspGen 候选按执行臂转换到实际 Tianji 指端 TCP，沿指端局部 +Z 前移配置的距离（默认 10 mm），保持该臂换算后的朝向。GraspGen 候选先对照基座筛选执行臂的指端轴向。默认左臂 TCP +X 距基座 −Y、右臂 +X 距 +Y 均在 60° 内。TCP +Z 距正前到正下这段扇区最多 30°，向本臂外侧偏出基座前后竖直平面最多 20°。合格抓姿保留原朝向和分数顺序。CAD 取执行臂的全部离线抓姿，按实测物体位姿变换到基座后，直接交给规划器。可行性由 cuRoboV2-Fast 的 IK、机器人自身及环境碰撞、实际 FK 与目标位姿误差检查决定。抓取 Lift 仍沿世界 +Z 150 mm，并用公开 FK 检查插值点的横向偏移和提升高度。Lift 完成并通过持物核验后建立 attachment。

Decisions 输入以实际发送图片的顺序编号，每张图标明相机角色、观测 ID、代次、时刻、CURRENT/历史/静态目录角色及归一化框坐标约定。当前图片与请求采集绑定检查通过后才发送。跨时刻身份选项给出当前与历史实例之间的一对一指派，同一帧约束一对一。裁剪和单主体掩码元数据只列出本图主体。支撑或包含证明绑定当帧几何，放置核验读取本次执行绑定的目标和目的地，逐物体完成条件绑定对应目标及子任务。回放同时显示选项代码、完整选项概率分布及单独的 confidence 字段。

固定 single_arm_transfer_v1 在入口显式执行 observe_scene，capture_mode 为 reuse_current，由现有采集版本和关节反馈检查决定复用或新采集，然后进入 identify_target。模板入口要求空手且仍需交付。observed 与 grasp_view_ready 由入口观测建立，全部节点和失败边在展开 graph 中可见。

抬升后先读执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。state 说明接近闭合时仍可持物、背景与遮挡的区别、深色材料及历史图片角色。verify_grasp 仅在开度小于 300 时调用此视觉判断。verify_release 核对本次实测开爪。持物后沿用本次抓取的目标 ID。

GraspGen 使用执行臂的固定指端 TCP 换算，随后进入 IK 和完整碰撞检查。CAD 离线抓姿按库中 A/B 归属读取。

CAD 模型绑定采用 resources/cad_subject_policy.json 中的用户场景声明。已确认身份的 black/object 绑定黑色工件 CAD，blue/bin 绑定蓝盒 CAD，其余身份使用已关联实测点云的 OBB。程序按该声明绑定模型并保留来源，FoundationPose 使用当前 SAM3 掩码和 RGBD 估计位姿。

持物和空爪题使用同次 TCP 与相机标定生成的 11 cm 夹持接触区 RGB，保留原始像素分辨率，不加入历史整幅腕图。当前图保持原始像素、不依赖 SAM3、不带物体标签；投影不可用时退回完整当前腕图。历史参考用于跨时刻实例关联。

夹爪通过 tianji_base 的 gripper-command 发送两个离散目标，闭合到 0，张开到 10050。实测开度来自同一会话、同一动作之后的 Base position_counts。抬升后先读执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。闭爪命令的到位容差仍为 99 计数。设备或任务失败在当前节点停止，保留各自的回执。正常投盒后回观测位属于下一件的工作流程。

首帧用 Responses 分相机框提示 SAM3。桌面仅在头部相机 3 取框及分割。每个视角保留 RGB 掩码，独立达到 30 个有效点且深度覆盖至少 50% 的视角提供点云。初始 Responses 直接在原始三图中建立同物框组。后续需要比对活动 ID 时使用原 graph 指定的角色和带时间的历史参考。抬升后先读执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。其余技能复用已采帧，身份不明、采集无效或需要新地图而无当前帧时结束待确认。释放帧可同时核验空爪、落点和建图。后续新帧由同一次 Responses 返回当前框和历史归属。SAM3 只在同帧 Responses 框中取掩码。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。任意入盒任务按绑定释放位姿和全开反馈确认交付。投盒后保留交付回执，移除该件具名碰撞层。头部看到的内容物表面进入匿名 TSDF/ESDF，遮挡处保持原有观测状态。盒壁与盒底保留 CAD。其余放置按任务要求以新观测验收落点。已入盒物体保留原 ID、目的盒和到位开爪回执。 多物体和加工任务使用同一组逐相机框和实例绑定。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。

需要桌面引用时，support_table_refs 引用 task_selectors 中实际可见且参与支撑测量的 table；配置区域不是桌子实体。程序通过当前或缓存实测桌面多边形，唯一绑定控制台区域及支撑高度。Responses 保留方向、序号和用户原话。物体方向使用头部相机 3：按画面判断左右和上下，前更靠近镜头、后更远。抓取和碰撞规划仍使用标定的基座坐标。初始场景只提供识别范围与起始线索；后续位置、数量、支撑和交付使用当前证据。证据不清时保持未知，特定目标绑定后可跨位置沿用。

当前有限任务边界与证据实现见 [可靠性修正](../../../docs/scoped-reliability-20261115.md)。点云抓姿先将模型接触 TCP 转为执行臂 RAG 指端，再沿局部 +Z 应用 rag_grasp_insertion_m（默认 10 mm，可调 0–20 mm），在 IK 前用实测表面核对开口与指垫。当前只要求同臂覆盖来源与固定目的地、固定 CAD。物理记忆提交使用独立 PhysicalMemoryWriter，历史失败按实现/合同/子图/配置版本筛选，较早身份参考每实体最多 3 次采集。
