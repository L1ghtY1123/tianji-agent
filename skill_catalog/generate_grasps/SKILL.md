# generate_grasps

For CAD use the execution-arm offline library transformed by the current FoundationPose estimate, retaining all library poses and their order. For unknown objects feed only the current target mask point cloud from the eligible camera with the most valid depth pixels to GraspGen and combine four native batches of 100 into one score-ranked pool of 400. GraspGen model contact TCP is converted to the actual executing-arm finger-front TCP, then advanced along its local +Z by the configured Tianji insertion (default 10 mm, range 0–20 mm). Check the measured target against the physical RAG opening at the candidate pose. Require measured points in the finger-pad strip and reject any candidate whose sampled closing-axis extent exceeds either open pad edge. Preserve GraspGen score order, including for targets in containers. Left arm A and right arm B have explicit distinct orientation transforms; the service model frame and 195 mm base-to-contact offset are checked. Robot mount-to-front remains 185 mm. Each graph generation node requests one pool. plan_grasp only evaluates its supplied pool. Remain bound to the same qualified execution arm, target, capture and scene.

参数、前提、效果、绑定和结果以同目录 contract.json 为准。失败或结果未确认即结束本次任务。

GraspGen 候选按执行臂转换到实际 Tianji 指端 TCP，沿指端局部 +Z 前移配置的距离（默认 10 mm），保持该臂换算后的朝向。GraspGen 候选先对照基座筛选执行臂的指端轴向。默认左臂 TCP +X 距基座 −Y、右臂 +X 距 +Y 均在 60° 内。TCP +Z 距正前到正下这段扇区最多 30°，向本臂外侧偏出基座前后竖直平面最多 20°。合格抓姿保留原朝向和分数顺序。CAD 取执行臂的全部离线抓姿，按实测物体位姿变换到基座后，直接交给规划器。可行性由 cuRoboV2-Fast 的 IK、机器人自身及环境碰撞、实际 FK 与目标位姿误差检查决定。抓取 Lift 仍沿世界 +Z 150 mm，并用公开 FK 检查插值点的横向偏移和提升高度。Lift 完成并通过持物核验后建立 attachment。

GraspGen 使用执行臂的固定指端 TCP 换算，随后进入 IK 和完整碰撞检查。CAD 离线抓姿按库中 A/B 归属读取。
