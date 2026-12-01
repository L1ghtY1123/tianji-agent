# execute_place

Reuse the Base position-mode owner bound to this grasp, arm and target. Disable after release and retreat have completed. Keep the closed command through transport. At the release waypoint validate measured TCP, the opening sweep and the retreat connector before sending the open command. Wait for measured gripper completion. The optional post_gripper_hold_s defaults to zero. Validate carried motion, opening and detached retreat before execution. Record actual release TCP and action receipt, detach carrying geometry, and invalidate the affected spatial layer. Graph calls verify_release to judge the final destination from current RGBD.

Use the shared cuRoboV2-Fast v0.9.0 service and its official solver defaults. Inputs, prerequisites, effects, capture permissions and outcomes are defined in `contract.json`.

A failed start is eligible for the explicit held-placement repair only when every actuator attempt was rejected before dispatch and the original position-mode owner is still valid. A completed transport prefix, an uncertain open/retreat command and unresolved disable feedback preserve the execution fence. Reuse the task's fixed pitch and independently validate the new plan.
