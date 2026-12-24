# Prepare to Unpack（`prepare_unpack`）

**触发条件**　任务要求拆包，当前输入尚未准备或执行。

**前置条件**　已绑定本件粉色包装，双臂未持物，碰撞图已初始化。原地加工须有同一帧的桌面支撑证据、实例测量和全局图。搬运后须有本次上撤后的同件视觉交付、直接桌面支撑和仍有效的同步三图。

**预期效果**　确认同一 ID 的粉件直接在桌面上，保留加工前三图，双臂到达拆包专用起始位。

原地和搬运后拆包都从当前实测关节出发，由 cuRoboV2-Fast 按双爪全开模型联合规划双臂到 VLA 起始位。按同一时间轴检查两臂、环境碰撞和关节限制。Agent 一次提交两组等长点列，Base 按 `position_dispatch=sequential` 先下发 A，A 的提交调用返回后立即下发 B，双臂运动可重叠。每段以 cuRobo 原始 q、v、a 和 dt 做一次五次 Hermite 插值。Agent 和 Base 保留全部点及顺序，核对起点、关节限制和碰撞后原样下发。

空手双臂关节规划耗尽后，服务在同一碰撞图上分别核验实测起点和指定终点。两端都通过硬检查才更换双臂规划器，按原目标和参数独立复核一次。保留首次失败证据。复核仍无解就停止。只下发通过完整轨迹检查的结果。

**成功返回**　`input_evidence`、`goal_joints_deg`、`plan`、`execution`。

**完成判断**　核对双臂实测关节与 `config/workcell/unpack.json` 中的 `preparation_joints_deg`，每轴误差不超过 1°，确认无活动命令且双臂下使能后保存就位回执。联合规划失败或任一臂未到位即停止，不启动 VLA。

Use the shared cuRoboV2-Fast v0.9.0 service for this skill's IK, motion planning and collision operations. Motion planning uses the pinned official solver defaults.

Both modes require positive current visual evidence that this pink package rests on the table. No fixed XY or orientation.

- `observed` reuses the identified input, current Responses on-table relation and matching boxes from the same current frame as the target-inclusive global map. Start planning from the measured arm positions without relocating the item.
- `released` 复用 `verify_placement` 对本件和桌面支撑的同一次回答。核对释放 ID、采集、代次、请求哈希和当前关节，用同帧头部深度更新局部避障图。保留物体框和加工前三图。

本技能不采图、不调用模型、不重新登记交付。回执与当前帧不匹配时停止，不能用历史图证明当前支撑。

Inputs, typed arguments, prerequisites, effects and results are defined in `contract.json` and the registered parameter schema. Responses authors the task graph. Execution follows its declared branches. This skill executes only its selected operation. Current policy: `docs/architecture/cad-runtime-policy-20261102.md`.

已派发或已验收的本件不能重新准备。`vla_unpack` 确认停机即退出 `unpack_v1`，只有调用方的 `verify_unpack` 能验收并登记产物。
