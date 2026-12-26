# Plan Grasp Path（`plan_grasp`）

**前置条件**　本件测量、来源、执行臂、筛选结果和碰撞场景一致。

**预期效果**　生成与本次输入绑定的抓取轨迹。

**成功返回**　`phases`、`input_binding`、`scene_token`、`command_checks`。

**触发条件**　已有可用抓姿但还没有当前计划。放置位姿请求可同时运行。

cuRoboV2-Fast 对保留的候选从当前实测关节独立规划预抓、进抓和抬升。预抓目标沿夹爪工具 −Z 距抓取点 150 mm。从当前姿态到预抓点允许绕障。进抓沿工具 +Z 跟踪直线参考，闭爪后沿基座 +Z 跟踪 150 mm 抬升参考。三项上限仅在候选筛选时应用。普通任务默认各 45°，可关闭。task1 始终启用独立设置，默认各 15°。规划时按已绑定的来源测量并记录支撑高度，供抓取后复用。逐点校验 SDK 与 URDF 关节限位和腕部耦合范围，越限时继续尝试剩余候选。规划后按抓取终点 FK 复核 CAD 指垫全宽的闭合伸入量严格大于 15 mm，双侧连续有效覆盖至少 16 mm。核对全宽指尖边界和桌面净距。全部批次完成后，只在通过三段完整检查的候选中选原始分数最高的一项。GraspGen 使用模型返回的 score，CAD 使用离线库的 source_score。同分时保留筛选顺序靠前的一项。


参数、前提、效果、绑定和结果以同目录 contract.json 为准。普通 GraspGen 仅在确认本池无合格 IK 或全部可规划候选均无解时，按 planning 路由空手补采、筛选并重做规划。与筛选共用一次同帧补采。测量失效或让位后重建输入。只有取得有效三段计划才能继续。

仅对要抓取的 CAD 工件核对离线球库绑定和槽位容量。当前仅黑件有抓姿库和挂载球，作为来源或目的地的蓝盒不参与该核对。CAD 和 GraspGen 都按筛选后的顺序分批，每批最多 32 个独立抓姿。每批只调用一次 `BatchMotionPlanner.plan_grasp`，每个抓姿分别返回预抓、进抓和抬升的结果。批容量由 `grasp_goalset_size` 限制。`request_index` 从 1 开始，`batch_slot` 从 0 开始。`solver_success_count` 记录 SDK 三段成功数，`success_count` 记录完整指令检查通过数。固定容量的尾批补位不计入结果。

规划只接收 filter_grasp_poses 按所选执行臂筛过的 CAD 或 GraspGen 指端候选，保留原位姿、索引和分数。cuRobo 负责笛卡尔求解。Lift 沿世界 +Z 设置 150 mm 目标，沿用原生求解状态。Lift 完成并通过持物核验后建立 attachment。

Plan the frozen Tianji TCP poses supplied by filter_grasp_poses. Preserve the applied insertion and orientation. Keep the selected object enabled in the published collision scene. Approach, insertion and lift model both grippers as fully open and omit only the executing gripper Link3/Link4 spheres. All remaining links check the target. The independent environment and inter-arm checks use the measured world.

抓取三段均按双爪全开建模，静止臂七轴取实测值。实际执行臂在进抓到位后闭爪再抬升。

场景过期、校验不完整或异常时中止规划。回放的 `selection.validated_candidates` 记录每个合格解的候选编号、原始分数、批次和批内位置。

**完成判断**　三段轨迹与校验记录均绑定同一物体、执行臂、碰撞图和起始反馈。没有合格解时进入抓取规划失败处理。

同一轮规划按候选范围建立一次非目标障碍索引。每个求解结果都按实际 FK 终点检查指端干涉，预抓、进抓、抬升各自校验轨迹。
