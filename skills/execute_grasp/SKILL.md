# Grasp & Lift（`execute_grasp`）

每段以 cuRobo 原始 q、v、a 和 dt 做一次五次 Hermite 插值。Agent 和 Base 保留全部点及顺序，核对起点、关节限制和碰撞后原样下发。

下发前核对抓取计划绑定和碰撞场景。抓取无需等待放置位姿。

顺序搬运在下发前核对当前阶段、所选 ID 与目的地。补抓也遵守同一约束，冲突时不下发抓取。

**前置条件**　执行臂未持物，取件对象、来源和抓取轨迹匹配。计划所绑定的碰撞场景仍有效。

**预期效果**　先取得闭爪抬升回执。本臂是否持有该物体由 verify_grasp 核验。

**成功返回**　`arm`、`motion_id`、`stages`。

Enable the selected arm before pre-opening. Check the first sample against live joints within 1°. Check the unmodified path for joint, wrist, velocity, acceleration and collision limits before dispatch. Keep the same Base motion owner through Lift, holding verification, placement planning and placement retreat in a grasp-and-place transfer. Command full close at grasp. All three trajectories model both grippers as fully open without an attachment and omit only the moving gripper Link3 and Link4 spheres. Retain provisional holding evidence after Lift. verify_grasp confirms holding, inherits the target ID from the bound continuous execution, and prepares the attachment with both grippers modeled fully open.

参数、前提、效果、绑定和结果以同目录 contract.json 为准。失败或结果未确认即结束本次任务。

抓姿角度只在候选筛选时限定。闭爪前比较 Base 实测七轴与进抓段最后一帧，每轴误差须 ≤ 1°。闭爪后以实测关节核对原生 Lift 的起点和碰撞，抬升完成后交给 verify_grasp 验握。

闭爪反馈用于确认本次动作已停稳。Lift 完成后由 verify_grasp 使用新的执行臂反馈验握，抬升途中不监测开度。

Agent 只发开合终点。仿真和真机普通抓放时，Base 从执行爪的实测开度平滑过渡到全闭 0 或全开 10050。开合速度在 Base 的「夹爪 → 实时目标 → 高级设置 · 开合速度」中设置。Base 和 Agent 的手动闭合按钮共用 0.5× 至 4.0× 设置，普通任务闭合固定 2.0×。张开仍共用 0.5× 至 2.0× 设置。默认设置均为 1.0×。4.0× 全程闭合的标称指令时长约 0.45 秒，实际到位取决于反馈。VLA 沿用独立控制。保存只影响下一次开合，不下发指令。最后一条指令发出后才开始计算到位超时。普通抓放的闭爪终点由 Base 连续实测确认。普通抓放的开合曲线不改设备速度和力矩设置，不用于回放或 VLA。

执行使原抓取视图失效。通过验握后沿用本次场景及挂载规划放置。

## Close Grip（grasp_close）

这是 Grasp & Lift 里的执行阶段，沿用当前运动控制权，不能被任务图单独调用。

- **触发条件**　进抓已结束，本件尚未闭爪，下一步需要带物抬升。
- **前置条件**　取件 ID、执行臂、会话和起点一致。七轴到位且碰撞检查通过。
- **预期效果**　下发闭合到 0 后，实测开度停稳。此时尚未确认持物。
- **完成判断**　同一会话和最终指令之后连续 5 个不同时间戳的反馈，后 4 个在首个读数 ±50 以内。超出就从新值重计。只用数值确认停稳，低于 300 也要抬升。上传前复查，指令变更、反馈无效或超时均不能作为成功。
