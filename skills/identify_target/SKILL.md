# Confirm Target ID（`identify_target`）

按本次实验的事件顺序和指定观测核对 ID，取件仍要求本帧支撑和几何。演示取件及空抓后的补抓均须核对粉件身份、本帧左盒归属和左腕相机 2 的取件几何。

顺序搬运还要核对当前阶段绑定的目标和本阶段处理责任。匹配的历史事件只提供 ID，仍须取得当前测量。

**前置条件**　当前取件观测已提交，上次释放已结清。

**预期效果**　永久 ID 和取件来源通过同帧测量与任务要求的核对。

无 CAD 取件要求当前目标的实测深度满足覆盖率要求，允许画面裁剪和斜视。原地拆包的输入仍按桌面支撑条件确认。

核对支撑只记录本件的关系证据，不拟合或重提测量。补抓需要更新支撑时，直接采用观测步骤在本帧头部测得的有效桌面，不比较前后桌高或可见边缘。当前支撑范围仍用于放置和碰撞检查。CAD 工件沿用 `observe_scene` 绑定的原生配准位姿。抓取和放置使用当前 CAD 位姿或实测 OBB。指尖净距、轨迹和碰撞检查由规划层执行。指尖净距检查缺少当前支撑测量时，按观测恢复处理 source_support_measurement_stale。

无 CAD 取件深度覆盖率不足时报告 grasp_view_has_insufficient_mask_points，按图中 observation 授权补看一次。已在观测位就原地取得新三图，否则须空手、上一步动作已核实、避障图和规划均通过才回位。仍不合格就停止。

**成功返回**　`target_id`。图变量 `$current` 取自 `target_id`。

Bind the selected ID to a registered group in the current observation. Resolve in/on solely from the current Responses assignment and compare it with the requested source. Unknown required evidence uses bounded observation recovery. A conflict prevents pickup. Check explicit XY regions locally. Height measurements belong to planning and cannot override in/on. For an in-place unpack input require current direct table support for this ID. A missing view uses observation recovery. A confirmed different support stops. This applies to the input only. Other unconstrained pickups need no extra support identity. Preserve the first pickup receipt on later transfers. Recovery confirms the original item and its current visual support. Then identify_destination uses the original arguments to rebuild the destination from this observation.

The executable parameters and effects are defined in the registered contract.

交付后须有释放回执和肯定的视觉验放结果。按任务要求清点，再核对交接帧、代次和已提交的取件测量。目标和来源核对完成后结束上件的临时交接，永久回执保留。此步无需碰撞场景。回位观测只授权空手运动，不能选件或绑定目标。

批次输入引用 $selected，产物引用 $product。只有成功才把目标永久 ID 绑定为 $current。原输入的指定来源留在原任务回执中，产物和补抓都要核对本帧的同一实体与当前支撑。

上一件放置后，须有该次放置的肯定视觉回执才可领取下一件。仅实测开爪时保留待核验 ID。
