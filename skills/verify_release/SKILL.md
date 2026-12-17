# Check Gripper Open（`verify_release`）

**前置条件**　已经测到本次全开和随后的上撤。

**预期效果**　执行臂、目标、目的地与开爪事件一致，普通任务仍待视觉确认。仅 demo 复核 A 点到位全开时已登记的演示交付，落点保持未观测。

**成功返回**　`feedback_id`、`verification_basis`、`execution_key`。`feedback_id` 来自实测开爪，交付记录中以 `release_feedback_id` 引用它。

放置并撤退完成后，核对同一目标、目的地、执行臂、控制代次和开爪动作。指定放置位姿以本次放置段终点为准。实测七轴偏差逐轴不超过 1°，该臂开度稳定在 10000 至 10050。此处只证明开爪，不采图。

保留原件 ID。普通搬运仍需核验效果。回位避障可使用撤退后深度。常规搬运随后直接调用 verify_placement。搬运后立即拆包由 prepare_unpack 合并核验。
