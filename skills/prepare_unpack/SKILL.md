# Prepare to Unpack（`prepare_unpack`）

**触发条件**　任务要求拆包，当前输入尚未准备或执行。

**前置条件**　已绑定本件粉色包装，双臂未持物，本件尚无准备回执。原地加工须有同一帧的桌面支撑证据与实例测量。仅供空手运动的回位观测不能证明原地加工输入。搬运后须有本次上撤且回观测位后的同件视觉交付、直接桌面支撑和仍有效的同步三图。

**预期效果**　确认同一 ID 的粉件直接在桌面上，保留加工前三图，双臂到达拆包专用起始位。将双臂实测关节、静止状态、活动命令和使能反馈记录在 `execution.measured_start`。撤销旧图的运动许可。就位后紧接 `vla_unpack`。

`unpack_v1` 的 `unpack_approach` 先读取实测关节，按需显式调用测量和建图节点。`prepare_unpack` 再核对双臂实测关节。若已达起始位且静止、无活动命令、双臂下使能，返回空 `plan`，`execution.already_at_vla_start` 为真，记录反馈时间。跳过建图、规划和轨迹下发。

需要移动时，先确认空手场景有效。只组装已登记的桌面和料盒，其他可见物体进入头部匿名层。独立核对本件的桌面支撑证据，再从当前实测关节出发，由 cuRoboV2-Fast 按双爪全开模型联合规划双臂到 VLA 起始位。按同一时间轴检查两臂、环境碰撞和关节限制。Agent 一次提交两组等长点列，Base 按 `position_dispatch=sequential` 先下发 A，A 的提交调用返回后立即下发 B，双臂运动可重叠。每段以 cuRobo 原始 q、v、a 和 dt 做一次五次 Hermite 插值。Agent 和 Base 保留全部点及顺序，核对起点、关节限制和碰撞后原样下发。

空手双臂关节规划耗尽后，服务在同一碰撞图上分别核验实测起点和指定终点。两端都通过硬检查才更换双臂规划器，按原目标和参数独立复核一次。保留首次失败证据。复核仍无解就停止。只下发通过完整轨迹检查的结果。

**成功返回**　`input_evidence`、`goal_joints_deg`、`plan`、`execution`。

**完成判断**　核对双臂实测关节与 `config/workcell/unpack.json` 中的 `preparation_joints_deg`，每轴误差不超过 1°，确认无活动命令且双臂下使能后保存就位回执。联合规划失败或任一臂未到位即停止，不启动 VLA。

Use the shared cuRoboV2-Fast v0.9.0 service for this skill's IK, motion planning and collision operations. Motion planning uses the pinned official solver defaults.

Both modes require positive current visual evidence that this pink package rests on the table. No fixed XY or orientation.

- `observed` 复用本帧实例测量、同件框和桌面支撑证据。仅需移动且本帧没有有效空手场景时，由子图调用 `update_scene`。
- `released` 复用 `verify_placement` 对本件和桌面支撑的同一次回答。核对释放 ID、采集、代次、请求哈希和当前关节。需要移动时由子图的 `observe_scene` 复用同帧 Responses 定位并提交测量，再由 `update_scene` 用桌面、料盒与本帧头部深度发布空手运动场景。保留物体框和加工前三图。

本技能不采图、不调用模型、不重新登记交付。回执与当前帧不匹配时停止，不能用历史图证明当前支撑。

Inputs, typed arguments, prerequisites, effects and results are defined in `contract.json` and the registered parameter schema. Responses authors the task graph. Execution follows its declared branches. This skill executes only its selected operation. Current policy: `docs/architecture/cad-runtime-policy-20261102.md`.

已派发或已验收的本件不能重新准备。`vla_unpack` 确认停机即退出 `unpack_v1`，只有调用方的 `verify_unpack` 能验收并登记产物。
