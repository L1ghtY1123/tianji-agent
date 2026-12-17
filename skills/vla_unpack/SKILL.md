# Run VLA Unpacking（`vla_unpack`）

**触发条件**　任务要求拆包，本件已准备且尚未派发。

**前置条件**　粉件 ID、桌面支撑证据和加工前三图一致，双臂下使能且实测仍在 `unpack.json` 指定的起始关节。所选 Base 的独立 VLA Client 空闲。

**预期效果**　拆开本件粉色包装，露出黑色 CAD 工件。

**成功返回**　`receipt`。`receipt` 记录执行过程，产物由 `verify_unpack` 验收。

**完成判断**　Agent 从首次读到有效推理进度起计时 60 秒。确认已接收动作帧、工作线程已退出、本次接管已释放且无待清理命令后，建立 `unpack_pending`。此时可以保留位置使能，只有 `verify_unpack` 能验收拆包效果。

核对本件 ID、代次、加工前帧和桌面支撑证据。经过搬运时还须匹配开爪回执。准备轨迹由 cuRobo 规划并检查碰撞。VLA 不限定桌面 XY。

Agent 调用所选 Base 上的 `jodell.vla-client`，启动只提交 `config/workcell/unpack.json` 中的临时 `prompt`。连接地址、控制模式、关节和夹爪策略由 VLA 自行管理。Agent 读取运行进度，不写共享配置，不筛选策略动作。

到时或取消时核对本次接管的 `stop_epoch`，再请求 Client 停止。Base 故障停机时会先推进停止计数，再发布原始错误。Agent 只读等待本次错误并保留详情。发现新接管时终止等待，不停止后续接管。会话变化、提前停止或通信中断均不能建立本次正常结束记录。取消和故障时由 Agent 单独处理设备交接。
