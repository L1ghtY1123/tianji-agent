# execute_place

Reuse the Base position-mode owner bound to this grasp, arm and target. Disable after release and retreat have completed. Keep the closed command through transport. At the release waypoint validate the measured TCP and the retreat connector before opening. Wait for measured gripper completion. The optional post_gripper_hold_s defaults to zero. Validate carried motion, opening and detached retreat before execution. Record actual release TCP and action receipt, detach carrying geometry, and invalidate the affected spatial layer. Graph calls verify_release to judge the final destination from current RGBD.

Use the shared cuRoboV2-Fast v0.9.0 service and its official solver defaults. Inputs, prerequisites, effects, capture permissions and outcomes are defined in `contract.json`.

A failed start is eligible for the explicit held-placement repair only when every actuator attempt was rejected before dispatch and the original position-mode owner is still valid. A completed transport prefix, an uncertain open/retreat command and unresolved disable feedback preserve the execution fence. Reuse the task's fixed pitch and independently validate the new plan.

开爪前核对实测 TCP 和目标释放位姿。按目的地的当前观测核对整爪张开行程与环境的净距。

已认证 CAD 工件在实测释放 TCP 下再次投影离线指尖包络，核对当前目标桌面或目标盒网格的净距。记录到位状态、对应的目的地实例和开爪行程检查结果。
