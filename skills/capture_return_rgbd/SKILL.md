# 回位采集（`capture_return_rgbd`）

**前置条件**　仅限授权补观测。已绑定本件与动作，双臂空手，无挂载，实测尚未回到观测位。搬运须核实开爪、上撤和解绑。拆包须核实本次 VLA 停机和控制权交接。抓取后的持物抬升不触发回位。

**采集**　调用 Base 同步采集相机 1、2、3 的 RGBD。三路曝光均晚于本次上撤或停机反馈，检查控制代次、会话、标定、静止反馈和头部有效深度。保留三图，只用相机 3 建匿名层。此步不调用 Responses、Decisions、SAM3 或 FoundationPose，不写入实例测量。

**预期效果**　`return_rgbd` 绑定本次动作、采集帧、相机列表和头部深度摘要。只允许紧接 `update_scene(bind_target=false)`。已移动物体没有可信占据时禁止用纯深度绕过覆盖检查。失败时停止，不改用旧图。回位后须另采三图验收。

**成功返回**　`observation_id`、`camera_ids`、`depth_camera_id`、`capture_hash`。
