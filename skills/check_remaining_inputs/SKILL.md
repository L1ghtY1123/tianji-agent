# Check Remaining Items（`check_remaining_inputs`）

**触发条件**　批次内本件的全部操作已验收。含拆包和产物入盒时，必须先完成该产物的交付。

**前置条件**　双臂空手，无待验收的释放或加工。本轮回执、验收帧、会话和控制代次一致。

**预期效果**　按原输入 ID 核对 `completed_ids`，判定是否仍需处理下一件。仅 `success` 提供 `more_inputs`。`empty` 交给主图核验任务及最终姿态。

- `ids` 对照指定 ID，`count` 对照要求数量。两者查已核验的回执。
- `all` 优先复用 `verify_placement` 或 `verify_unpack` 同帧 Responses 的来源清点。校验采集、代次、请求和已知待处理 ID。无指定顺序时，有可定位的匹配就能证明非空。判空要求来源完整可见、计数为零、无待处理实例遗漏。
- 证据不足时，按 Graph 授权在观测位补看一次。回位与补拍保留已完成的交付，不重放动作。

**成功返回**　`completed_ids`，搬运另带 `release_id`，加工另带 `process_id`。

清点保留 `capture_ready`。有余件时由 `observe_scene(analysis_scope=next_input)` 取得取件测量。清点与选件均不要求碰撞场景。A 位仅供 `task1` 使用，已交付件可留在原处。清点不要求分割或点云，不领取下一件。
