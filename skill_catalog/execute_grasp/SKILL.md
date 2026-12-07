# execute_grasp

Enable the selected arm before pre-opening. Keep the same Base motion owner through Lift, holding verification, placement planning and placement retreat in a grasp-and-place transfer. Execute with the detached grasp-planning robot and open-gripper model. Command full close at grasp. Check all three arm trajectories with the executing gripper fixed open, including selected-target contact links, environment, peer arm and self-collision. Retain provisional holding evidence after Lift. verify_grasp confirms holding, inherits the target ID from the bound continuous execution, and uses current measured gripper joint positions to prepare attachment for transport and placement.

参数、前提、效果、绑定和结果以同目录 contract.json 为准。失败或结果未确认即结束本次任务。

GraspGen 候选先转换到实际 Tianji TCP。保留末端 +Z 朝机器人前方或下方的姿态，排除向后、向上和以横向为主的姿态。夹爪绕自身 +Z 的半转不改变接近方向。CAD 使用离线抓姿。可行性由 cuRoboV2-Fast 的 IK、机器人自身及环境碰撞、实际 FK 与目标位姿误差检查决定。抓取 Lift 仍沿世界 +Z 150 mm，并用公开 FK 检查插值点的横向偏移和提升高度。Lift 完成并通过持物核验后建立 attachment。

During closing, prepare the planned Lift without commanding arm motion. Confirm the actual start, collision and session before upload once grip feedback settles.

下发前复核计划末端。到位后复核 Base 实测反馈。无 CAD 或缺少相应离线证明时，按实测桌面检查夹爪开合余量。
