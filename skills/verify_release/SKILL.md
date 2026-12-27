# Check Gripper Open（`verify_release`）

**前置条件**　已经测到本次全开和随后的上撤。

**预期效果**　执行臂、目标、目的地、控制代次与开爪事件一致。仅建立 `release_verified`，所有搬运均保留待验放状态。

**成功返回**　`feedback_id`、`verification_basis`、`execution_key`。`feedback_id` 来自实测开爪，交付记录中以 `release_feedback_id` 引用它。

放置并撤退完成后，核对同一目标、目的地、执行臂、控制代次和开爪动作。到位以本次放置段末点的七轴关节为准。反馈 TCP 用于记录挂载几何和回放。实测七轴偏差逐轴不超过 1°，该臂开度稳定在 10000 至 10050。此处只证明开爪，不采图。

上撤完成且机械回执有效，才允许从本次头部深度更新碰撞场景。普通搬运和 task1 在内部执行 `return_observe_v1`，回位后再由调用方的 `verify_placement` 采图验收。
