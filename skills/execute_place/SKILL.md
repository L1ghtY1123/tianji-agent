# Place & Retract（`execute_place`）

顺序搬运在下发前核对当前阶段、所选 ID 与目的地。冲突时不下发放置。

**前置条件**　执行臂已确认持有本件，放置轨迹与本次目的地一致。

**预期效果**　先核实到位全开和上撤。普通放置由 verify_placement 核验，拆包交接交给 prepare_unpack。仅粉色物体到 A 点演示以 verify_release 的到位全开回执完成。

**成功返回**　`arm`、`motion_id`、`stages`、`release_commanded`、`completed_feedback`。

Reuse the Base position-mode owner bound to this grasp, arm and target. Join in-tolerance measured starts to stationary planned starts with a rest-to-rest quintic. Check the resulting command for joint, wrist, velocity, acceleration and collision limits before dispatch. Disable after release and retreat have completed. Keep the closed command through transport. At the release waypoint check each measured arm joint against the final place sample within 1° and validate the retreat connector before opening. Wait for measured gripper completion. The optional post_gripper_hold_s defaults to zero. Validate approach, descent, opening and open-finger retreat with the same collision attachment. Record encoder feedback, the TCP calculated by FK and the opening receipt. Detach carrying geometry after confirmed retreat and invalidate the affected spatial layer. Record the bound physical opening. verify_release checks the opening. Only the pink-to-A demo completes delivery on that receipt.

Use the shared cuRoboV2-Fast v0.9.0 service and its official solver defaults. Inputs, prerequisites, effects, capture permissions and outcomes are defined in `contract.json`.

A failed start is eligible for the explicit held-placement repair only when every actuator attempt was rejected before dispatch and the original position-mode owner is still valid. A completed transport prefix, an uncertain open/retreat command and unresolved disable feedback preserve the execution fence. Reuse the task's fixed pitch and independently validate the new plan.

开爪前核对当前七轴与放置段最后一帧，每轴容差 1°，并用同次关节反馈的指端 FK 核对本臂的三个姿态限制。开爪时单独校验实测开度和全开两个端点，保留挂载几何。

开爪事件用同一采样的实测七轴重新确认到位，同时核对全开计数。记录到位状态、对应的目的地实例和开爪端点检查结果。

派发前核对验握与挂载记录。搬运途中不监测开度。普通任务由后续视觉核验。

放置下发前关节偏差超过 1° 时停止派发并记录起点偏差。

持物和开爪端点允许挂载物与执行爪的底座及两侧 Link1 至 Link4 的全部碰撞球相交。仿真和真机都按 Base 保存的速度平滑张开到 10050。最终指令后连续 5 个独立读数均在 10000 至 10050 内才允许上撤。Base 在上撤轨迹上传前复核同一开爪指令和执行爪的实测状态。

执行使抓取视图和运动地图授权失效。需要回位时，验放后单独更新回位图。
