# generate_grasps

For CAD use the execution-arm offline library with current FoundationPose and zero additional insertion by default. For unknown objects feed only the current target mask point cloud from the eligible camera with the most valid depth pixels to GraspGen and request one native 100-candidate pool per round. GraspGen model contact TCP is converted to the actual executing-arm finger-front TCP, then advanced along its local +Z by the configured Tianji insertion (default 10 mm, range 0–20 mm). Check the measured target against the physical RAG opening at the candidate pose. Require measured points in the finger-pad strip and reject any candidate whose sampled closing-axis extent exceeds either open pad edge. Preserve GraspGen score order, including for targets in containers. Left arm A and right arm B have explicit distinct orientation transforms; the service model frame and 195 mm base-to-contact offset are checked. Robot mount-to-front remains 185 mm. Each graph generation node requests one pool. plan_grasp only evaluates its supplied pool. Remain bound to the same qualified execution arm, target, capture and scene.

参数、前提、效果、绑定和结果以同目录 contract.json 为准。失败或结果未确认即结束本次任务。

GraspGen 候选按执行臂转换到实际 Tianji 指端 TCP，沿指端局部 +Z 前移配置的距离（默认 10 mm），保持该臂换算后的朝向。各个接近方向按模型分数进入天机夹爪开口检查和轨迹规划。CAD 使用离线抓姿。可行性由 cuRoboV2-Fast 的 IK、机器人自身及环境碰撞、实际 FK 与目标位姿误差检查决定。抓取 Lift 仍沿世界 +Z 150 mm，并用公开 FK 检查插值点的横向偏移和提升高度。Lift 完成并通过持物核验后建立 attachment。

GraspGen 使用执行臂的固定指端 TCP 换算，随后进入 IK 和完整碰撞检查。CAD 离线抓姿按库中 A/B 归属读取。
