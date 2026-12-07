# plan_grasp

抓取从目标沿末端 −Z 后退 150 mm 处接近，沿末端 +Z 进给，Lift 沿固定世界 +Z 提升 150 mm。

Use official cuRoboV2-Fast plan_grasp with at most the configured grasp_goalset_size ranked candidates per request. Pregrasp, approach and lift use the detached robot with the executing gripper fixed open. Base commands full open or full close and returns actual grip feedback. Validate the robot, selected-target contact links, environment, peer arm and self-collision. Remove numerically rejected candidates and continue within the frozen pool. Stop at the first fully validated grasp. After lift and holding confirmation, verify_grasp prepares attachment using the current measured gripper joint positions. Command checking stops at a proven invalid chunk and requires complete checking for success.

参数、前提、效果、绑定和结果以同目录 contract.json 为准。失败或结果未确认即结束本次任务。

Report success_count only after command validation. Record solver_success_count separately. request_index counts requests and candidate_group_index preserves the original configured candidate grouping across rejection retries.

规划只接收 filter_grasp_poses 按所选执行臂筛过的 CAD 或 GraspGen 指端候选，保留原位姿和分数顺序。可行性由 cuRoboV2-Fast 的 IK、机器人自身及环境碰撞、实际 FK 与目标位姿误差检查决定。抓取 Lift 仍沿世界 +Z 150 mm，并用公开 FK 检查插值点的横向偏移和提升高度。Lift 完成并通过持物核验后建立 attachment。

Plan the frozen Tianji TCP poses supplied by filter_grasp_poses. Preserve the applied insertion and orientation. Keep the selected object enabled in the published collision scene. Both grippers use the Link3/Link4 finger exemption. All remaining links check the target. The independent environment and inter-arm checks use the measured world.

已认证 CAD 抓姿使用离线指尖全闭合行程与工件承托面的净距，按本次配准姿态核对适用的承托面。三段手臂轨迹使用张开夹爪。无 CAD 或缺少相应离线证明时，按实测桌面检查夹爪开合余量。
