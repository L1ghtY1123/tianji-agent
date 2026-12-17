# Prepare to Unpack（`prepare_unpack`）

**触发条件**　任务要求拆包，当前输入尚未准备或执行。

**前置条件**　已绑定本件粉色包装，双臂未持物。原地加工须有当前桌面支撑证据和同帧全局图。指定搬运后须有本件的释放回执和撤退后图像。

**预期效果**　确认同一 ID 的粉件直接在桌面上，保留加工前三图，双臂到达拆包专用起始位。

**成功返回**　`input_evidence`、`goal_joints_deg`、`plan`、`execution`。

**完成判断**　核对双臂实测关节与 `config/workcell/unpack.json` 中的 `preparation_joints_deg`，确认双臂下使能并保存就位回执。

Use the shared cuRoboV2-Fast v0.9.0 service for this skill's IK, motion planning and collision operations. Motion planning uses the pinned official solver defaults.

Both modes require positive current visual evidence that this pink package rests on the table. No fixed XY or orientation.

- `observed` reuses the identified input, current Responses on-table relation and matching boxes from the same current frame as the target-inclusive global map. Start planning from the measured arm positions without relocating the item.
- `released` requires this input's verified opening. Confirm the requested intermediate placement and current on-table presence together before committing the transfer. Refresh the collision map and ask `verify_unpack_input` on the same post-retreat RGB triplet with the dated target reference. Bind the answer to this frame, target, generation and release. A single wrist view can suffice.

In released mode, a negative bound to this opening enters placement recovery for this same input. Only a newly verified placement can authorize preparation. An uncertain view permits one fresh triplet at the configured observation pose with both grippers open. Stop if still uncertain. Keep only the confirmed triplet for the later before/after comparison.

Plan and execute both arms to the configured vla_unpack starting joints using the current measured collision scene. Both arm goals belong to that capability configuration. This does not process the object, verify a product, choose an arm for other transfers or force an observation return afterward.

Inputs, typed arguments, prerequisites, effects and results are defined in `contract.json` and the registered parameter schema. Responses authors the task graph. Execution follows its declared branches. This skill executes only its selected operation. Current policy: `docs/architecture/cad-runtime-policy-20261102.md`.

本件在桌面上的证据通过后，保存加工前三图并准备双臂。已派发或已验收的本件不能重新准备。后续由 vla_unpack 运行策略，verify_unpack 唯一负责产物登记。
