# Grasp & Lift（`execute_grasp`）

顺序搬运在下发前核对当前阶段、所选 ID 与目的地。补抓也遵守同一约束，冲突时不下发抓取。

**前置条件**　执行臂未持物，取件对象、来源和抓取轨迹匹配。

**预期效果**　先取得闭爪抬升回执。本臂是否持有该物体由 verify_grasp 核验。

**成功返回**　`arm`、`motion_id`、`stages`。

Enable the selected arm before pre-opening. Join in-tolerance measured starts to stationary planned starts with a rest-to-rest quintic. Check the resulting command for joint, wrist, velocity, acceleration and collision limits before dispatch. Keep the same Base motion owner through Lift, holding verification, placement planning and placement retreat in a grasp-and-place transfer. Execute with the detached grasp-planning robot and open-gripper model. Command full close at grasp. All three trajectories use the fully open model and omit only the moving gripper Link3 and Link4 spheres. Retain provisional holding evidence after Lift. verify_grasp confirms holding, inherits the target ID from the bound continuous execution, and prepares the attachment with the executing gripper modeled fully open. GraspGen 候选先转换到实际 Tianji TCP。CAD 和 GraspGen 共用三项 30° 抓姿限制，并验证可达、接触和碰撞。CAD 使用离线抓姿。可行性由 cuRoboV2-Fast 的 IK、机器人自身及环境碰撞、实际 FK 与目标位姿误差检查决定。抓取 Lift 仍沿世界 +Z 100 mm，并用公开 FK 检查插值点的横向偏移和提升高度。Lift 完成并通过持物核验后建立 attachment。 During closing, prepare the planned Lift without commanding arm motion. Confirm the actual start, collision and session before upload once grip feedback settles. 规划时用 FK 复核抓姿候选。闭爪前比较 Base 实测七轴关节角与最后进抓段终点，每轴误差须 ≤ 1°。

参数、前提、效果、绑定和结果以同目录 contract.json 为准。失败或结果未确认即结束本次任务。

GraspGen 候选先转换到实际 Tianji TCP。抓取独立核对指端姿态、接触、可达性和碰撞条件。CAD 使用离线抓姿。可行性由 cuRoboV2-Fast 的 IK、机器人自身及环境碰撞、实际 FK 与目标位姿误差检查决定。抓取 Lift 仍沿世界 +Z 100 mm，并用公开 FK 检查插值点的横向偏移和提升高度。Lift 完成并通过持物核验后建立 attachment。

During closing, prepare the planned Lift without commanding arm motion. Confirm the actual start, collision and session before upload once grip feedback settles.

规划时用 FK 复核抓姿候选。闭爪前比较 Base 实测七轴关节角与最后进抓段终点，每轴误差须 ≤ 1°。

闭爪反馈用于确认本次动作已停稳。Lift 完成后由 verify_grasp 使用新的执行臂反馈验握，抬升途中不监测开度。

Agent 只发开合终点。仿真和真机普通抓放时，Base 从执行爪的实测开度平滑过渡到全闭 0 或全开 10050。开合速度在 Base 的「夹爪 → 实时目标 → 高级设置 · 开合速度」中设置。闭合和张开各可选 0.5× 至 2.0×，左右爪共用。默认 1.0×，全行程约 1.8 秒，实际耗时取决于通信。保存只影响下一次开合，不下发指令。最后一条指令发出后才开始计算到位超时。普通抓放的闭爪终点由 Base 连续实测确认。普通抓放的开合曲线不改设备速度和力矩设置，不用于回放或 VLA。

执行使原抓取视图失效。通过验握后沿用本次场景及挂载规划放置。

## Close Grip（grasp_close）

这是 Grasp & Lift 里的执行阶段，沿用当前运动控制权，不能被任务图单独调用。

- **触发条件**　进抓已结束，本件尚未闭爪，下一步需要带物抬升。
- **前置条件**　取件 ID、执行臂、会话和起点一致。七轴到位、实测姿态与碰撞检查均通过。
- **预期效果**　下发闭合到 0 后，实测开度停稳。此时尚未确认持物。
- **完成判断**　同一会话和最终指令之后连续 5 个不同时间戳的反馈，后 4 个在首个读数 ±50 以内。超出就从新值重计。只用数值确认停稳，低于 300 也要抬升。上传前复查，指令变更、反馈无效或超时均不能作为成功。
