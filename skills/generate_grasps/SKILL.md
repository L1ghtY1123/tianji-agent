# Generate Grasps（`generate_grasps`）

**前置条件**　目标有当前测量，碰撞场景已发布。

**预期效果**　生成与本件、本帧对应的抓姿候选池。

**成功返回**　`target_id`、`observation_id`、`raw_candidate_count`、`candidate_count`、`tcp_frame`。

从当前目标的抓前观测生成抓姿。未知物体按 GraspGen 分数排序，转换为天机指端，保留原方向和绕局部 Z 轴旋转 180° 的方向，分别沿局部 +Z 前移一次。已登记 CAD 使用配准后的离线抓姿。

GraspGen 复用观测时拟合 OBB 的单路掩码点云（合格视角中有效深度像素最多，截断不降权），合并四批各 100 个结果。按分数降序保留原始编号 i 和批内来源，天机候选 2i 和 2i+1 分别对应 0° 和 180°。旋转同时反向局部 X、Y，保持局部 Z 和指端中心不变。模型安装端至接触点为 195 mm，天机安装端至指端为 185 mm。默认总前移 20 mm，其中 10 mm 补偿长度差，指端比模型接触点深入 10 mm。CAD 沿用库中的指端深度和登记顺序。两种来源的输出均为 gripper_front，由 filter_grasp_poses 筛选。
