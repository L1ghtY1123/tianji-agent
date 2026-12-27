# Place & Retract（`execute_place`）

每段以 cuRobo 原始 q、v、a 和 dt 做一次五次 Hermite 插值。Agent 和 Base 保留全部点及顺序，核对起点和设备关节限制后原样下发。

顺序搬运在下发前核对当前阶段、所选 ID 与目的地。冲突时不下发放置。

**前置条件**　执行臂已确认持有本件，放置轨迹与本次目的地、attachment 和有效碰撞场景一致。

**预期效果**　确认到达释放点、全开并完成上撤。物体是否放妥由上撤后的 `verify_placement` 判断，task1 同样适用。

**成功返回**　`arm`、`motion_id`、`stages`、`release_commanded`、`completed_feedback`。

Reuse the Base position-mode owner bound to this grasp, arm and target. Check the first sample against live joints within 1°. Keep the controller joint, wrist, velocity and acceleration limits. Use the native attached plan without a second collision pass over its trajectories. Disable after release and retreat have completed. Keep the closed command through transport. At the release waypoint check each measured arm joint against the final place sample within 1° before opening. Check the native retreat start against fresh feedback after opening. Wait for measured gripper completion. The optional post_gripper_hold_s waits before measuring the next start and defaults to zero. Check the measured states before and after opening with the same attachment. Record encoder feedback, the TCP calculated by FK and the opening receipt. Detach carrying geometry after confirmed retreat and invalidate the affected spatial layer. Record the bound physical opening. verify_release checks the opening. Delivery requires the post-retreat visual review.

Use the shared cuRoboV2-Fast v0.9.0 service and its official solver defaults. Inputs, prerequisites, effects, capture permissions and outcomes are defined in `contract.json`.

A failed start is eligible for the explicit held-placement repair only when every actuator attempt was rejected before dispatch and the original position-mode owner is still valid. A completed transport prefix, an uncertain open/retreat command and unresolved disable feedback preserve the execution fence. Reuse the task's fixed pitch and independently validate the new plan.

开爪前只按当前七轴与放置段最后一帧的偏差判断到位，每轴容差 1°。再以实测关节和当前挂载检查实测开度、全开两个端点。

cuRobo 三段均按双爪全开、带挂载规划并检查碰撞。实际执行爪在下降到位后张开。Agent 只对开爪前后的实测关节检查碰撞。执行下降到位后，若实测指端 Z 与轨迹末点 Z 相差不超过 15 mm，仅允许执行臂挂载球与任意环境物体接触。两处高度分别由实测关节和最后一帧指令关节做正运动学计算。15 mm 仅用于判断接触许可，到位仍按关节误差判定。Base 回执提供下降末点反馈，无法据此推断途中首次接触的时刻。开爪端点与上撤起点的实测检查只允许原有挂载球延续接触。上撤沿用同一行的原生 Lift，完成后才解除挂载。夹爪和机器人本体的环境碰撞、自碰撞、双臂碰撞和关节越界均拒绝。

开爪事件用同一采样的实测七轴重新确认到位，同时核对全开计数。记录到位状态、对应的目的地实例和开爪端点检查结果。

派发前核对验握与挂载记录。搬运途中不监测开度。普通任务由后续视觉核验。

放置下发前关节偏差超过 1° 时停止派发并记录起点偏差。

持物和开爪端点允许挂载物与执行爪的底座及两侧 Link1 至 Link4 的全部碰撞球相交。仿真和真机都按 Base 保存的速度平滑张开到 10050。最终指令后连续 5 个独立读数均在 10000 至 10050 内才允许上撤。Base 在上撤轨迹上传前复核同一开爪指令和执行爪的实测状态。

执行使抓取视图和运动地图授权失效。由 `verify_release` 核对本次回执，调用方先回观测位，再用新三图验放。需要运动时在上撤后获取定位三图，提交测量，按永久 ID 组装最近有效实体与本帧头部深度。
